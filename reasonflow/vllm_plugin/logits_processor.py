"""vLLM V2 model-runner LogitsProcessor for ReasonFlow.

Registered via `[project.entry-points."vllm.logits_processors"]` so vLLM 0.33+
auto-discovers it. Supports two composable GPU-native operations via
`SamplingParams.extra_args`:

1. **Cross-fork presence & frequency penalties** (zero ZMQ dict overhead, no
   1,024-token `logit_bias` cap, no double-counting):
       extra_args = {
           "reasonflow_orig_prompt_len": 512,
           "reasonflow_presence_penalty": 1.2,
           "reasonflow_frequency_penalty": 0.0,
       }
   Reads `req_states.all_token_ids.gpu[slot, orig_prompt_len:seq_len]` directly
   on GPU and applies exact presence (once per unique generated token) and
   frequency (per occurrence) penalties before sampling.

2. **Step-0 thinker perturbation** (strictly at `ctx.pos + 1 == prompt_len`):
       extra_args = {
           "reasonflow_thinker_id": 1,            # rank r >= 1 (0 is unperturbed)
           "reasonflow_acceptance_threshold": 0.5,
           "reasonflow_temperatures": [0.7, 1.3],
       }

Both are zero-cost no-ops for regular non-ReasonFlow requests.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from vllm.exceptions import VLLMValidationError
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

EXTRA_ARG_THINKER_ID = "reasonflow_thinker_id"
EXTRA_ARG_ACCEPTANCE_THRESHOLD = "reasonflow_acceptance_threshold"
EXTRA_ARG_TEMPERATURES = "reasonflow_temperatures"
EXTRA_ARG_ORIG_PROMPT_LEN = "reasonflow_orig_prompt_len"
EXTRA_ARG_PRESENCE_PENALTY = "reasonflow_presence_penalty"
EXTRA_ARG_FREQUENCY_PENALTY = "reasonflow_frequency_penalty"

_DEFAULT_ACCEPTANCE_THRESHOLD = 0.5
_DEFAULT_TEMPERATURES = (0.7, 1.3)


def apply_step0_perturbation_to_logits(
    logits: "torch.Tensor",
    row_indices: "torch.Tensor",
    ranks: "torch.Tensor",
    thresholds: "torch.Tensor",
    log_t0s: "torch.Tensor",
    log_t1s: "torch.Tensor",
    max_k: int,
) -> "torch.Tensor":
    """Apply vectorized ReasonFlow step-0 top-k swap / logit-shift in-place."""
    import torch

    vocab_size = logits.shape[-1]
    if row_indices.numel() == 0 or vocab_size < 2:
        return logits

    k = min(max_k, vocab_size)
    if k < 2:
        return logits

    sub = logits.index_select(0, row_indices).float()  # [M, V]
    topk_vals, topk_idx = torch.topk(sub, k=k, dim=-1, largest=True, sorted=True)

    clamped_ranks = ranks.clamp(min=1, max=k - 1).unsqueeze(1)  # [M, 1]
    l0 = topk_vals[:, 0]
    idx0 = topk_idx[:, 0]
    lr = topk_vals.gather(1, clamped_ranks).squeeze(1)
    idxr = topk_idx.gather(1, clamped_ranks).squeeze(1)

    # Exact probability ratio p(idxr) / p(idx0) = exp(lr - l0) in logit space
    prob_ratio = torch.exp((lr - l0).clamp(min=-80.0, max=80.0))
    swap_mask = prob_ratio > thresholds

    new_l0 = torch.where(swap_mask, lr, l0 + log_t0s)
    new_lr = torch.where(swap_mask, l0, lr + log_t1s)

    logits[row_indices, idx0] = new_l0.to(dtype=logits.dtype)
    logits[row_indices, idxr] = new_lr.to(dtype=logits.dtype)
    return logits


def _apply_cross_fork_penalties_to_row(
    row_logits: "torch.Tensor",
    gen_tokens: "torch.Tensor",
    presence_penalty: float,
    frequency_penalty: float,
) -> None:
    """Apply exact presence & frequency penalties on GPU with zero CPU sync.

    For presence_penalty, reading pre-penalty values with `index_select` before
    `index_put_(..., accumulate=False)` guarantees duplicate token IDs all write
    the exact same `orig_logit - presence_penalty` without needing `torch.unique`.
    """
    import torch

    if gen_tokens.numel() == 0:
        return

    vocab_size = row_logits.shape[-1]
    toks = gen_tokens.to(dtype=torch.long).clamp(0, vocab_size - 1)

    if presence_penalty != 0.0:
        orig_vals = row_logits.index_select(0, toks)
        row_logits.index_put_(
            (toks,),
            orig_vals - presence_penalty,
            accumulate=False,
        )

    if frequency_penalty != 0.0:
        deltas = torch.full(
            (toks.numel(),),
            -frequency_penalty,
            device=row_logits.device,
            dtype=row_logits.dtype,
        )
        row_logits.index_add_(0, toks, deltas)


class ReasonFlowLogitsProcessor(LogitsProcessor):
    """vLLM V2 model-runner LogitsProcessor for ReasonFlow penalties & step-0 perturbation."""

    @classmethod
    def validate_params(cls, sampling_params: "SamplingParams") -> None:
        extra = sampling_params.extra_args
        if not extra:
            return None

        if EXTRA_ARG_THINKER_ID in extra:
            thinker_id = extra[EXTRA_ARG_THINKER_ID]
            if (
                not isinstance(thinker_id, int)
                or isinstance(thinker_id, bool)
                or thinker_id < 0
            ):
                raise VLLMValidationError(
                    f"{EXTRA_ARG_THINKER_ID} must be a non-negative integer, got {thinker_id!r}",
                    parameter=EXTRA_ARG_THINKER_ID,
                    value=thinker_id,
                )

            threshold = extra.get(
                EXTRA_ARG_ACCEPTANCE_THRESHOLD, _DEFAULT_ACCEPTANCE_THRESHOLD
            )
            if (
                not isinstance(threshold, (int, float))
                or isinstance(threshold, bool)
                or threshold < 0
            ):
                raise VLLMValidationError(
                    f"{EXTRA_ARG_ACCEPTANCE_THRESHOLD} must be a non-negative number, got {threshold!r}",
                    parameter=EXTRA_ARG_ACCEPTANCE_THRESHOLD,
                    value=threshold,
                )

            temps = extra.get(EXTRA_ARG_TEMPERATURES, _DEFAULT_TEMPERATURES)
            if (
                not isinstance(temps, (list, tuple))
                or len(temps) != 2
                or any(
                    not isinstance(t, (int, float)) or isinstance(t, bool) or t <= 0
                    for t in temps
                )
            ):
                raise VLLMValidationError(
                    f"{EXTRA_ARG_TEMPERATURES} must be a 2-element sequence of positive numbers, got {temps!r}",
                    parameter=EXTRA_ARG_TEMPERATURES,
                    value=temps,
                )

        if EXTRA_ARG_ORIG_PROMPT_LEN in extra:
            orig_len = extra[EXTRA_ARG_ORIG_PROMPT_LEN]
            if (
                not isinstance(orig_len, int)
                or isinstance(orig_len, bool)
                or orig_len < 0
            ):
                raise VLLMValidationError(
                    f"{EXTRA_ARG_ORIG_PROMPT_LEN} must be a non-negative integer, got {orig_len!r}",
                    parameter=EXTRA_ARG_ORIG_PROMPT_LEN,
                    value=orig_len,
                )

        for key in (EXTRA_ARG_PRESENCE_PENALTY, EXTRA_ARG_FREQUENCY_PENALTY):
            if key in extra:
                val = extra[key]
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    raise VLLMValidationError(
                        f"{key} must be a number, got {val!r}",
                        parameter=key,
                        value=val,
                    )

        return None

    def __init__(
        self,
        vllm_config: "VllmConfig",
        req_states: LogitsProcRequestState,
    ) -> None:
        del vllm_config
        import torch

        self.device = req_states.device
        self.max_num_reqs = req_states.max_num_reqs
        self.req_states = req_states

        self._prompt_len_gpu = getattr(
            req_states.prompt_len, "gpu", req_states.prompt_len
        )
        self._prompt_len_np = getattr(req_states.prompt_len, "np", None)
        self._all_token_ids_gpu = (
            getattr(req_states.all_token_ids, "gpu", req_states.all_token_ids)
            if req_states.all_token_ids is not None
            else None
        )

        # Host-staged per-slot buffers for step-0 perturbation
        self._ranks_cpu = torch.zeros(self.max_num_reqs, dtype=torch.long)
        self._thresholds_cpu = torch.full(
            (self.max_num_reqs,), _DEFAULT_ACCEPTANCE_THRESHOLD, dtype=torch.float32
        )
        self._log_t0s_cpu = torch.full(
            (self.max_num_reqs,),
            math.log(_DEFAULT_TEMPERATURES[0]),
            dtype=torch.float32,
        )
        self._log_t1s_cpu = torch.full(
            (self.max_num_reqs,),
            math.log(_DEFAULT_TEMPERATURES[1]),
            dtype=torch.float32,
        )
        self._ranks_np = self._ranks_cpu.numpy()

        # Host per-slot metadata for GPU-native cross-fork presence/frequency penalties
        self._orig_prompt_len_np = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._pres_pen_np = np.zeros(self.max_num_reqs, dtype=np.float32)
        self._freq_pen_np = np.zeros(self.max_num_reqs, dtype=np.float32)
        self._use_rf_penalty_np = np.zeros(self.max_num_reqs, dtype=bool)

        # Device mirrors (aliased to CPU tensors when running on CPU)
        self._use_separate_device = torch.device(self.device).type != "cpu"
        if self._use_separate_device:
            self._ranks_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.long, device=self.device
            )
            self._thresholds_gpu = torch.empty(
                self.max_num_reqs, dtype=torch.float32, device=self.device
            )
            self._log_t0s_gpu = torch.empty(
                self.max_num_reqs, dtype=torch.float32, device=self.device
            )
            self._log_t1s_gpu = torch.empty(
                self.max_num_reqs, dtype=torch.float32, device=self.device
            )
        else:
            self._ranks_gpu = self._ranks_cpu
            self._thresholds_gpu = self._thresholds_cpu
            self._log_t0s_gpu = self._log_t0s_cpu
            self._log_t1s_gpu = self._log_t1s_cpu

        self._dirty = False

    def add_request(self, req_idx: int, sampling_params: "SamplingParams") -> bool:
        extra = sampling_params.extra_args or {}

        # 1. Cross-fork GPU presence / frequency penalties
        pres_pen = float(extra.get(EXTRA_ARG_PRESENCE_PENALTY, 0.0))
        freq_pen = float(extra.get(EXTRA_ARG_FREQUENCY_PENALTY, 0.0))
        has_orig_len = EXTRA_ARG_ORIG_PROMPT_LEN in extra
        use_rf_pen = has_orig_len and (pres_pen != 0.0 or freq_pen != 0.0)

        self._use_rf_penalty_np[req_idx] = use_rf_pen
        if use_rf_pen:
            self._orig_prompt_len_np[req_idx] = int(extra[EXTRA_ARG_ORIG_PROMPT_LEN])
            self._pres_pen_np[req_idx] = pres_pen
            self._freq_pen_np[req_idx] = freq_pen
        else:
            self._orig_prompt_len_np[req_idx] = 0
            self._pres_pen_np[req_idx] = 0.0
            self._freq_pen_np[req_idx] = 0.0

        # 2. Step-0 thinker perturbation
        thinker_id = int(extra.get(EXTRA_ARG_THINKER_ID, 0))
        if thinker_id <= 0:
            if self._ranks_np[req_idx] != 0:
                self._ranks_np[req_idx] = 0
                self._dirty = True
            return use_rf_pen

        threshold = float(
            extra.get(EXTRA_ARG_ACCEPTANCE_THRESHOLD, _DEFAULT_ACCEPTANCE_THRESHOLD)
        )
        temps = extra.get(EXTRA_ARG_TEMPERATURES, _DEFAULT_TEMPERATURES)
        t0 = max(float(temps[0]), 1e-6)
        t1 = max(float(temps[1]), 1e-6)

        self._ranks_np[req_idx] = thinker_id
        self._thresholds_cpu[req_idx] = threshold
        self._log_t0s_cpu[req_idx] = math.log(t0)
        self._log_t1s_cpu[req_idx] = math.log(t1)
        self._dirty = True
        return True

    def apply_staged_writes(self) -> None:
        if not self._dirty:
            return
        if self._use_separate_device:
            self._ranks_gpu.copy_(self._ranks_cpu, non_blocking=True)
            self._thresholds_gpu.copy_(self._thresholds_cpu, non_blocking=True)
            self._log_t0s_gpu.copy_(self._log_t0s_cpu, non_blocking=True)
            self._log_t1s_gpu.copy_(self._log_t1s_cpu, non_blocking=True)
        self._dirty = False

    def apply(
        self, logits: "torch.Tensor", ctx: LogitsContext
    ) -> "torch.Tensor":
        import torch

        slots_np = ctx.idx_mapping_np
        num_reqs = len(slots_np)
        if num_reqs == 0:
            return logits

        active_ranks_np = self._ranks_np[slots_np]
        has_thinkers = bool(np.any(active_ranks_np > 0))
        active_pen_np = self._use_rf_penalty_np[slots_np]
        has_penalties = bool(np.any(active_pen_np))

        if not has_thinkers and not has_penalties:
            return logits

        # Under CUDA graphs, seq_lens_upper_bound_np may be padded past num_reqs.
        seq_lens_np = (
            ctx.seq_lens_upper_bound_np[:num_reqs]
            if len(ctx.seq_lens_upper_bound_np) >= num_reqs
            else None
        )

        # --- Stage 1: GPU-native cross-fork presence & frequency penalties ---
        if has_penalties and self._all_token_ids_gpu is not None and seq_lens_np is not None:
            max_model_len = self._all_token_ids_gpu.shape[1]
            # Fast 1-to-1 row layout (non-speculative decoding, standard serving)
            if logits.shape[0] >= num_reqs and ctx.expanded_idx_mapping.shape[0] == num_reqs:
                for req_i in range(num_reqs):
                    if not active_pen_np[req_i]:
                        continue
                    slot = int(slots_np[req_i])
                    orig_p = int(self._orig_prompt_len_np[slot])
                    seq_len = min(int(seq_lens_np[req_i]), max_model_len)
                    if seq_len <= orig_p:
                        continue
                    gen_toks = self._all_token_ids_gpu[slot, orig_p:seq_len]
                    _apply_cross_fork_penalties_to_row(
                        logits[req_i],
                        gen_toks,
                        float(self._pres_pen_np[slot]),
                        float(self._freq_pen_np[slot]),
                    )
            else:
                # General row mapping (e.g. speculative decoding)
                exp_slots_np = ctx.expanded_idx_mapping.cpu().numpy()
                pos_np = ctx.pos.cpu().numpy()
                num_rows = min(logits.shape[0], len(exp_slots_np), len(pos_np))
                for row_i in range(num_rows):
                    slot = int(exp_slots_np[row_i])
                    if slot < 0 or slot >= self.max_num_reqs or not self._use_rf_penalty_np[slot]:
                        continue
                    orig_p = int(self._orig_prompt_len_np[slot])
                    seq_len = min(int(pos_np[row_i]) + 1, max_model_len)
                    if seq_len <= orig_p:
                        continue
                    gen_toks = self._all_token_ids_gpu[slot, orig_p:seq_len]
                    _apply_cross_fork_penalties_to_row(
                        logits[row_i],
                        gen_toks,
                        float(self._pres_pen_np[slot]),
                        float(self._freq_pen_np[slot]),
                    )

        # --- Stage 2: Step-0 thinker top-k perturbation ---
        if not has_thinkers:
            return logits

        if self._prompt_len_np is not None and seq_lens_np is not None:
            prompt_lens_np = self._prompt_len_np[slots_np]
            # Step j == 0 occurs when seq_len == prompt_len; once seq_len > prompt_len
            # for every active thinker in the batch, skip step-0 GPU work completely.
            if not np.any((active_ranks_np > 0) & (seq_lens_np <= prompt_lens_np)):
                return logits

        max_k = int(active_ranks_np.max()) + 1
        num_rows = min(
            logits.shape[0],
            ctx.expanded_idx_mapping.shape[0],
            ctx.pos.shape[0],
        )
        req_slots = ctx.expanded_idx_mapping[:num_rows].to(dtype=torch.long)
        valid_slots = (req_slots >= 0) & (req_slots < self.max_num_reqs)
        safe_slots = req_slots.clamp(min=0, max=self.max_num_reqs - 1)
        row_ranks = self._ranks_gpu.index_select(0, safe_slots)
        row_prompt_len = self._prompt_len_gpu.index_select(0, safe_slots)

        # Exact step j == 0 condition: last prompt position is prompt_len - 1 -> pos + 1 == prompt_len
        active_mask = (
            valid_slots
            & (row_ranks > 0)
            & ((ctx.pos[:num_rows] + 1) == row_prompt_len)
        )
        row_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if row_indices.numel() == 0:
            return logits

        active_slots = safe_slots.index_select(0, row_indices)
        return apply_step0_perturbation_to_logits(
            logits=logits,
            row_indices=row_indices,
            ranks=self._ranks_gpu.index_select(0, active_slots),
            thresholds=self._thresholds_gpu.index_select(0, active_slots),
            log_t0s=self._log_t0s_gpu.index_select(0, active_slots),
            log_t1s=self._log_t1s_gpu.index_select(0, active_slots),
            max_k=max_k,
        )
