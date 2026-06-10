from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import Trainer


class GroupBalancedBatchSampler(torch.utils.data.Sampler[List[int]]):
    def __init__(self, group_ids: List[int], batch_size: int, n_groups: int, seed: int = 42):
        self.group_ids = np.array(group_ids, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.n_groups = int(n_groups)
        self.seed = int(seed)
        if self.batch_size < self.n_groups:
            raise ValueError(f"batch_size must be >= n_groups, got {self.batch_size} < {self.n_groups}")

        self.indices_by_group = [np.where(self.group_ids == g)[0].tolist() for g in range(self.n_groups)]
        for g, idxs in enumerate(self.indices_by_group):
            if not idxs:
                raise ValueError(f"Group {g} has 0 samples.")
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return math.ceil(len(self.group_ids) / self.batch_size)

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        pools, ptrs = [], []
        for g in range(self.n_groups):
            idxs = self.indices_by_group[g].copy()
            rng.shuffle(idxs)
            pools.append(idxs)
            ptrs.append(0)

        def draw(g: int) -> int:
            if ptrs[g] >= len(pools[g]):
                rng.shuffle(pools[g])
                ptrs[g] = 0
            idx = pools[g][ptrs[g]]
            ptrs[g] += 1
            return idx

        for _ in range(len(self)):
            batch = [draw(g) for g in range(self.n_groups)]
            while len(batch) < self.batch_size:
                batch.append(draw(rng.randint(0, self.n_groups)))
            yield batch


class BalancedTrainer(Trainer):
    def __init__(self, *args, use_weighted_sampler: bool = False, use_group_balanced_batches: bool = False, seed: int = 42, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_weighted_sampler = use_weighted_sampler
        self.use_group_balanced_batches = use_group_balanced_batches
        self.seed = int(seed)

    def get_train_dataloader(self):
        from torch.utils.data import DataLoader, WeightedRandomSampler

        train_dataset = self.train_dataset
        if train_dataset is None:
            raise ValueError("Trainer requires a train_dataset.")

        if self.use_group_balanced_batches:
            group_ids = train_dataset["group_id"]
            n_groups = int(max(group_ids) + 1)
            batch_sampler = GroupBalancedBatchSampler(
                group_ids=group_ids,
                batch_size=self.args.per_device_train_batch_size,
                n_groups=n_groups,
                seed=self.seed,
            )
            return DataLoader(
                train_dataset,
                batch_sampler=batch_sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=True,
            )

        if self.use_weighted_sampler:
            weights = torch.tensor(train_dataset["sample_weight"], dtype=torch.double)
            sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
            return DataLoader(
                train_dataset,
                batch_size=self.args.per_device_train_batch_size,
                sampler=sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=True,
            )

        return super().get_train_dataloader()


class ERMGapRegTrainer(BalancedTrainer):
    def __init__(
        self,
        *args,
        group_names: List[str],
        group_mode: str,
        lambda_init: float = 0.0,
        lambda_auto: bool = True,
        lambda_lr: float = 0.5,
        lambda_max: float = 10.0,
        gap_epsilon: float = 0.02,
        gap_agg: str = "max",
        softmax_tau: float = 0.05,
        gap_power: int = 2,
        lambda_warmup_evals: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.group_names = list(group_names)
        self.group_mode = str(group_mode)
        self.n_groups = len(self.group_names)
        self.lmbda = float(lambda_init)
        self.lambda_auto = bool(lambda_auto)
        self.lambda_lr = float(lambda_lr)
        self.lambda_max = float(lambda_max)
        self.gap_epsilon = float(gap_epsilon)
        self.gap_agg = str(gap_agg)
        self.softmax_tau = float(softmax_tau)
        self.gap_power = int(gap_power)
        self.lambda_warmup_evals = int(lambda_warmup_evals)
        self._n_evals = 0
        self.model_accepts_loss_kwargs = False

        self.lang_to_pair: Dict[str, Tuple[int, int]] = {}
        if self.group_mode == "lang_gender":
            tmp: Dict[str, Dict[str, int]] = {}
            for i, name in enumerate(self.group_names):
                lang, gender = name.split("_", 1)
                tmp.setdefault(lang, {})[gender] = i
            for lang, d in tmp.items():
                if "female" in d and "male" in d:
                    self.lang_to_pair[lang] = (d["female"], d["male"])

    @staticmethod
    def _per_example_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bsz, _, vocab = logits.shape
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
        token_loss = loss_fct(shift_logits.view(-1, vocab), shift_labels.view(-1)).view(bsz, -1)
        valid = (shift_labels != -100).float()
        return (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def _aggregate_gaps(self, gaps: torch.Tensor) -> torch.Tensor:
        if gaps.numel() == 0:
            return gaps.new_tensor(0.0)
        if self.gap_agg == "mean":
            return gaps.mean()
        if self.gap_agg == "softmaxmax":
            tau = max(self.softmax_tau, 1e-6)
            return tau * torch.logsumexp(gaps / tau, dim=0)
        return gaps.max()

    def _gap_from_group_losses(self, group_losses: torch.Tensor, group_present: torch.Tensor) -> torch.Tensor:
        if self.group_mode == "gender":
            i_f = self.group_names.index("female")
            i_m = self.group_names.index("male")
            if group_present[i_f] > 0.5 and group_present[i_m] > 0.5:
                return torch.abs(group_losses[i_f] - group_losses[i_m])
            return torch.zeros((), device=group_losses.device)

        gaps = []
        for _, (i_f, i_m) in self.lang_to_pair.items():
            if group_present[i_f] > 0.5 and group_present[i_m] > 0.5:
                gaps.append(torch.abs(group_losses[i_f] - group_losses[i_m]))
        return self._aggregate_gaps(torch.stack(gaps, dim=0)) if gaps else torch.zeros((), device=group_losses.device)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        group_id = inputs.pop("group_id")
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        per_ex_loss = self._per_example_ce_loss(logits, labels)
        erm_loss = per_ex_loss.mean()

        group_losses = torch.zeros(self.n_groups, device=per_ex_loss.device)
        group_present = torch.zeros(self.n_groups, device=per_ex_loss.device)
        for g in range(self.n_groups):
            mask = group_id == g
            if mask.any():
                group_losses[g] = per_ex_loss[mask].mean()
                group_present[g] = 1.0

        gap = self._gap_from_group_losses(group_losses, group_present)
        gap_reg = gap if self.gap_power == 1 else gap ** float(self.gap_power)
        total = erm_loss + float(self.lmbda) * gap_reg
        return (total, outputs) if return_outputs else total

    @torch.no_grad()
    def _eval_group_losses_and_gap(self):
        if self.eval_dataset is None:
            return {}, 0.0, {}
        model = self.model
        model.eval()
        device = model.device
        dl = self.get_eval_dataloader(self.eval_dataset)

        sums = torch.zeros(self.n_groups, device=device)
        counts = torch.zeros(self.n_groups, device=device)
        for batch in dl:
            gid = batch["group_id"].to(device)
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items() if k not in {"group_id", "labels"}}
            outputs = model(**inputs)
            per_ex = self._per_example_ce_loss(outputs.logits, labels)
            for g in range(self.n_groups):
                mask = gid == g
                if mask.any():
                    sums[g] += per_ex[mask].sum()
                    counts[g] += mask.sum()

        means = (sums / counts.clamp(min=1)).detach().cpu().numpy().tolist()
        group_loss = {self.group_names[i]: float(means[i]) for i in range(self.n_groups)}

        if self.group_mode == "gender":
            gap = abs(group_loss["female"] - group_loss["male"])
            return group_loss, float(gap), {}

        gaps_by_lang = {}
        gaps = []
        for lang, (i_f, i_m) in self.lang_to_pair.items():
            g = abs(group_loss[self.group_names[i_f]] - group_loss[self.group_names[i_m]])
            gaps_by_lang[lang] = float(g)
            gaps.append(g)
        if self.gap_agg == "mean":
            agg = float(np.mean(gaps)) if gaps else 0.0
        elif self.gap_agg == "softmaxmax":
            tau = max(self.softmax_tau, 1e-6)
            agg = float(tau * np.log(np.sum(np.exp(np.array(gaps) / tau)))) if gaps else 0.0
        else:
            agg = float(np.max(gaps)) if gaps else 0.0
        return group_loss, agg, {"gender_loss_gap_by_lang": gaps_by_lang}

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        metrics = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
        group_loss, gap, extra = self._eval_group_losses_and_gap()
        metrics[f"{metric_key_prefix}_gapreg_gap"] = float(gap)
        metrics[f"{metric_key_prefix}_gapreg_lambda"] = float(self.lmbda)
        for k, v in group_loss.items():
            metrics[f"{metric_key_prefix}_group_loss_{k}"] = float(v)
        for lang, val in extra.get("gender_loss_gap_by_lang", {}).items():
            metrics[f"{metric_key_prefix}_gender_loss_gap_{lang}"] = float(val)

        self._n_evals += 1
        if self.lambda_auto and self._n_evals > self.lambda_warmup_evals:
            new_lambda = self.lmbda + self.lambda_lr * (float(gap) - self.gap_epsilon)
            self.lmbda = float(max(0.0, min(self.lambda_max, new_lambda)))
            metrics[f"{metric_key_prefix}_gapreg_lambda_updated"] = float(self.lmbda)
        return metrics
