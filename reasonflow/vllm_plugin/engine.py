"""vLLM execution strategies for ReasonFlow backed by Automatic Prefix Caching (APC).

Provides:
  * `ReasonFlowVLLM`: synchronous strategy wrapping `vllm.LLM`.
  * `AsyncReasonFlowVLLM`: async/streaming strategy wrapping any vLLM `EngineClient`
    (used by `AsyncLLM` and `ReasonFlowEndpointPlugin` in `vllm serve`).

Each outer token step submits `num_of_thinkers` branches sharing the identical
token prefix (zero-copy PagedAttention APC hit) with `max_tokens=num_of_thoughts`
and `ReasonFlowLogitsProcessor` perturbing step `j == 0` on GPU. Speculative
lookahead blocks (`j > 0`) are automatically freed when the single winning token
is committed to the shared prefix.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import math
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import torch
from vllm import SamplingParams, TokensPrompt
from vllm.sampling_params import RequestOutputKind

from ..generation.config import ReasonFlowConfig
from ..generation.selection import select_best_thinkers
from ..generation.temperature import dynamic_temperature_scheduling
from ..generation.thoughts import determine_thought_length
from ..generation.uncertainty import adapt_acceptance_threshold
from .logits_processor import (
    EXTRA_ARG_ACCEPTANCE_THRESHOLD,
    EXTRA_ARG_FREQUENCY_PENALTY,
    EXTRA_ARG_ORIG_PROMPT_LEN,
    EXTRA_ARG_PRESENCE_PENALTY,
    EXTRA_ARG_TEMPERATURES,
    EXTRA_ARG_THINKER_ID,
)


@dataclass
class ReasonFlowSamplingOptions:
    """Standard OpenAI / vLLM sampling parameters honored across fast streams and forks."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    logit_bias: Optional[dict[int, float]] = None
    bad_words: Optional[list[str]] = None
    min_tokens: int = 0
    ignore_eos: bool = False


@dataclass
class ThinkerRollout:
    """Normalized output of one thinker's K-step lookahead rollout."""

    token_ids: list[int]
    step_logprobs: list[dict[int, float]]


@dataclass
class ReasonFlowStepChunk:
    """Single accepted token yielded during async streaming generation."""

    token_id: int
    delta_text: str
    best_thinkers: list[int]
    step_index: int
    finish_reason: Optional[str] = None


@dataclass
class ReasonFlowGenerationResult:
    """Complete result returned by `ReasonFlowVLLM` / `AsyncReasonFlowVLLM`."""

    token_ids: list[int]
    text: str
    best_thinkers_summary: list[list[int]] = field(default_factory=list)
    finish_reason: str = "length"
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _extract_rollout(completion_output: Any) -> ThinkerRollout:
    """Convert a vLLM `CompletionOutput` into a lightweight `ThinkerRollout`."""
    token_ids = [int(t) for t in completion_output.token_ids]
    step_logprobs: list[dict[int, float]] = []
    raw_lps = getattr(completion_output, "logprobs", None) or []
    for step_dict in raw_lps:
        if not step_dict:
            step_logprobs.append({})
            continue
        parsed: dict[int, float] = {}
        for tok_id, entry in step_dict.items():
            val = entry.logprob if hasattr(entry, "logprob") else float(entry)
            if math.isfinite(val):
                parsed[int(tok_id)] = float(val)
        step_logprobs.append(parsed)
    return ThinkerRollout(token_ids=token_ids, step_logprobs=step_logprobs)


def _measure_uncertainty_from_logprobs(step0_lp: dict[int, float]) -> float:
    """Exact logit-space uncertainty from step-0 top-2 log-probabilities."""
    if len(step0_lp) < 2:
        return 0.0
    top2 = sorted(step0_lp.values(), reverse=True)[:2]
    diff = min(top2[0] - top2[1], 20.0)
    prob_ratio = math.exp(diff)
    certainty = min(max(prob_ratio / 3.0, 0.0), 1.0)
    return 1.0 - certainty


def _top2_prob_ratio_from_logprobs(step0_lp: dict[int, float]) -> float:
    """Return exact `p_1 / p_0 = exp(lp_1 - lp_0)` from top-2 logprobs (0.0 if < 2 entries)."""
    if len(step0_lp) < 2:
        return 0.0
    top2 = sorted(step0_lp.values(), reverse=True)[:2]
    return math.exp(max(-80.0, min(0.0, top2[1] - top2[0])))


class _IncrementalDecoder:
    """O(1)-per-token sliding-window decoder (avoids O(T^2) full-sequence re-decoding)."""

    def __init__(self, tokenizer: Any, skip_special_tokens: bool, window: int = 16) -> None:
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.window = max(4, window)
        self.display_ids: list[int] = []
        self.committed_idx: int = 0
        self.full_text: str = ""

    def append_and_decode_delta(self, token_id: int) -> str:
        self.display_ids.append(token_id)
        n = len(self.display_ids)
        ctx_start = max(0, self.committed_idx - self.window)

        prefix_ids = self.display_ids[ctx_start : self.committed_idx]
        curr_ids = self.display_ids[ctx_start:n]

        prev_str = (
            self.tokenizer.decode(prefix_ids, skip_special_tokens=self.skip_special_tokens)
            if prefix_ids
            else ""
        )
        curr_str = self.tokenizer.decode(
            curr_ids, skip_special_tokens=self.skip_special_tokens
        )

        # Hold back incomplete multi-byte UTF-8 sequences until the next token completes them
        if curr_str.endswith("\ufffd"):
            return ""

        if curr_str.startswith(prev_str):
            delta = curr_str[len(prev_str) :]
        else:
            # Rare fallback when tokenizer merges across window boundary
            full = self.tokenizer.decode(
                self.display_ids, skip_special_tokens=self.skip_special_tokens
            )
            delta = full[len(self.full_text) :]
            self.full_text = full
            self.committed_idx = n
            return delta

        self.full_text += delta
        self.committed_idx = n
        return delta


def _apply_step0_perturbation_to_logprobs(
    step0_lp: dict[int, float],
    thinker_id: int,
    acceptance_threshold: float,
    temperatures: Sequence[float],
) -> dict[int, float]:
    """Mirror `ReasonFlowLogitsProcessor`'s step-0 perturbation on a sparse logprob dict."""
    if thinker_id <= 0 or len(step0_lp) < 2:
        return dict(step0_lp)

    ranked = sorted(step0_lp.items(), key=lambda kv: kv[1], reverse=True)
    rank = min(thinker_id, len(ranked) - 1)
    idx0, l0 = ranked[0]
    idxr, lr = ranked[rank]

    perturbed = dict(step0_lp)
    prob_ratio = math.exp(max(-80.0, min(80.0, lr - l0)))
    if prob_ratio > acceptance_threshold:
        perturbed[idx0] = lr
        perturbed[idxr] = l0
    else:
        t0 = max(float(temperatures[0]), 1e-6)
        t1 = max(float(temperatures[1]), 1e-6)
        perturbed[idx0] = l0 + math.log(t0)
        perturbed[idxr] = lr + math.log(t1)
    return perturbed


def _normalize_logit_bias(
    logit_bias: Optional[Mapping[Union[int, str], float]],
) -> Optional[dict[int, float]]:
    """Normalize OpenAI string-keyed or int-keyed logit_bias into `dict[int, float]`."""
    if not logit_bias:
        return None
    return {int(k): float(v) for k, v in logit_bias.items()}


def _build_effective_logit_bias(
    user_logit_bias: Optional[dict[int, float]],
    generated_counts: Mapping[int, int],
    presence_penalty: float,
    frequency_penalty: float,
) -> Optional[dict[int, float]]:
    """Merge user logit_bias with accumulated cross-fork presence/frequency penalties."""
    need_penalties = bool(generated_counts) and (
        presence_penalty != 0.0 or frequency_penalty != 0.0
    )
    if not user_logit_bias and not need_penalties:
        return None

    merged: dict[int, float] = dict(user_logit_bias) if user_logit_bias else {}
    if need_penalties:
        for tok_id, count in generated_counts.items():
            if count > 0:
                delta = -(frequency_penalty * count + presence_penalty)
                if delta != 0.0:
                    merged[tok_id] = merged.get(tok_id, 0.0) + delta
    return merged or None


def _apply_penalties_to_logprobs(
    step_lp: Mapping[int, float],
    prompt_token_set: set[int],
    generated_counts: Mapping[int, int],
    sampling: ReasonFlowSamplingOptions,
    stops: set[int],
    iteration: int,
) -> dict[int, float]:
    """Apply logit_bias, repetition/frequency/presence penalties, and min_tokens to candidate logprobs."""
    if not step_lp:
        return {}

    has_bias = bool(sampling.logit_bias)
    has_rep = sampling.repetition_penalty != 1.0
    has_freq = sampling.frequency_penalty != 0.0
    has_pres = sampling.presence_penalty != 0.0
    enforce_min_toks = (
        sampling.min_tokens > 0 and iteration < sampling.min_tokens and bool(stops)
    )

    if not (has_bias or has_rep or has_freq or has_pres or enforce_min_toks):
        return dict(step_lp)

    adjusted: dict[int, float] = {}
    user_bias = sampling.logit_bias or {}
    rep_pen = sampling.repetition_penalty
    freq_pen = sampling.frequency_penalty
    pres_pen = sampling.presence_penalty

    for tok_id, score in step_lp.items():
        val = float(score)
        if has_bias and tok_id in user_bias:
            val += user_bias[tok_id]

        gen_count = generated_counts.get(tok_id, 0)
        if has_rep and (gen_count > 0 or tok_id in prompt_token_set):
            if val > 0.0:
                val /= rep_pen
            else:
                val *= rep_pen

        if gen_count > 0:
            if has_freq:
                val -= freq_pen * gen_count
            if has_pres:
                val -= pres_pen

        adjusted[tok_id] = val

    if enforce_min_toks:
        non_stop_exists = any(t not in stops for t in adjusted)
        if non_stop_exists:
            for t in list(adjusted.keys()):
                if t in stops:
                    adjusted[t] = -1e9

    return adjusted


def _sample_from_candidate_scores(
    candidate_ids: list[int],
    scores: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Select a token ID from candidate logits using greedy or min_p/top-k/top-p sampling."""
    if len(candidate_ids) == 1 or temperature <= 0.0:
        return candidate_ids[int(torch.argmax(scores).item())]

    scaled = scores.float() / max(float(temperature), 1e-6)

    # Apply min_p before top_k / top_p (matches vLLM sampler pipeline order)
    if min_p is not None and 0.0 < min_p <= 1.0:
        probs_pre = torch.softmax(scaled, dim=-1)
        max_prob = probs_pre.max()
        keep_mask = probs_pre >= (min_p * max_prob)
        if keep_mask.any():
            scaled = scaled.masked_fill(~keep_mask, -float("inf"))

    if top_k is not None and 0 < top_k < scaled.numel():
        kth = torch.topk(scaled, k=top_k).values[-1]
        scaled = scaled.masked_fill(scaled < kth, -float("inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        scaled = torch.full_like(scaled, -float("inf"))
        scaled.scatter_(0, sorted_idx, sorted_logits)

    probs = torch.softmax(scaled, dim=-1)
    choice = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return candidate_ids[choice]


def _build_cross_fork_penalty_args(
    sampling: ReasonFlowSamplingOptions,
    orig_prompt_len: int,
    cur_prompt_len: int,
) -> tuple[float, float, dict[str, Any]]:
    """Split presence/frequency penalties between native vLLM and GPU ReasonFlowLogitsProcessor.

    On the initial request (`cur_prompt_len == orig_prompt_len`), vLLM's own
    Triton penalties kernel handles them natively with zero extra_args.
    On reopened / forked requests (`cur_prompt_len > orig_prompt_len`), passes
    3 scalar `extra_args` so `ReasonFlowLogitsProcessor` applies exact penalties
    over `all_token_ids[slot, orig_prompt_len:seq_len]` directly on GPU — avoiding
    1,024-token `logit_bias` caps, ZMQ dict bloat, and double-counting.
    """
    has_pf = sampling.presence_penalty != 0.0 or sampling.frequency_penalty != 0.0
    if not has_pf:
        return 0.0, 0.0, {}
    if cur_prompt_len <= orig_prompt_len:
        return sampling.presence_penalty, sampling.frequency_penalty, {}
    return (
        0.0,
        0.0,
        {
            EXTRA_ARG_ORIG_PROMPT_LEN: int(orig_prompt_len),
            EXTRA_ARG_PRESENCE_PENALTY: float(sampling.presence_penalty),
            EXTRA_ARG_FREQUENCY_PENALTY: float(sampling.frequency_penalty),
        },
    )


def build_thinker_sampling_params(
    num_of_thinkers: int,
    num_of_thoughts: int,
    acceptance_threshold: float,
    temperatures: Sequence[float],
    logprobs_k: int = 10,
    stop_token_ids: Optional[Sequence[int]] = None,
    sampling: Optional[ReasonFlowSamplingOptions] = None,
    orig_prompt_len: Optional[int] = None,
    cur_prompt_len: Optional[int] = None,
    remaining_min_tokens: int = 0,
) -> list[SamplingParams]:
    """Build per-thinker `SamplingParams` for one outer ReasonFlow step."""
    opts = sampling or ReasonFlowSamplingOptions()
    stop_list = list(stop_token_ids) if stop_token_ids else None
    params_list: list[SamplingParams] = []
    temps_list = [float(temperatures[0]), float(temperatures[1])]

    # Only pass min_tokens up to max_tokens so vLLM validates cleanly
    thought_steps = max(1, int(num_of_thoughts))
    step_min_tokens = min(max(0, int(remaining_min_tokens)), thought_steps)

    if orig_prompt_len is not None and cur_prompt_len is not None:
        vllm_pres, vllm_freq, pen_extra = _build_cross_fork_penalty_args(
            opts, orig_prompt_len, cur_prompt_len
        )
    else:
        vllm_pres, vllm_freq, pen_extra = opts.presence_penalty, opts.frequency_penalty, {}

    for r in range(num_of_thinkers):
        extra_args: dict[str, Any] = dict(pen_extra)
        if r > 0:
            extra_args[EXTRA_ARG_THINKER_ID] = r
            extra_args[EXTRA_ARG_ACCEPTANCE_THRESHOLD] = float(acceptance_threshold)
            extra_args[EXTRA_ARG_TEMPERATURES] = temps_list

        params_list.append(
            SamplingParams(
                max_tokens=thought_steps,
                temperature=0.0,
                presence_penalty=vllm_pres,
                frequency_penalty=vllm_freq,
                repetition_penalty=opts.repetition_penalty,
                logit_bias=opts.logit_bias,
                bad_words=opts.bad_words,
                min_tokens=step_min_tokens,
                ignore_eos=opts.ignore_eos,
                logprobs=logprobs_k,
                stop_token_ids=stop_list,
                skip_special_tokens=False,
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
                extra_args=extra_args or None,
            )
        )
    return params_list


def score_and_select_next_token(
    rollouts: Sequence[ThinkerRollout],
    config: ReasonFlowConfig,
    acceptance_threshold: float,
    temperatures: Sequence[float],
    sampling_temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    sampling: Optional[ReasonFlowSamplingOptions] = None,
    prompt_token_set: Optional[set[int]] = None,
    generated_counts: Optional[Mapping[int, int]] = None,
    stops: Optional[set[int]] = None,
    iteration: int = 0,
    generator: Optional[torch.Generator] = None,
) -> tuple[int, list[int], float, float]:
    """Score thinker rollouts and select the next accepted token ID.

    Returns:
        ``(next_token_id, best_thinker_indices, uncertainty, acceptance_rate)``
    """
    num_thinkers = len(rollouts)
    if num_thinkers == 0:
        raise ValueError("rollouts must be non-empty")

    opts = sampling or ReasonFlowSamplingOptions(
        temperature=sampling_temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
    )
    eff_temp = opts.temperature if sampling is not None else sampling_temperature
    eff_top_p = opts.top_p if sampling is not None else top_p
    eff_top_k = opts.top_k if sampling is not None else top_k
    eff_min_p = opts.min_p if sampling is not None else min_p
    p_set = prompt_token_set or set()
    g_counts = generated_counts or {}
    stop_set = stops or set()

    def _adjust_step0(raw_lp: Mapping[int, float]) -> dict[int, float]:
        return _apply_penalties_to_logprobs(
            raw_lp, p_set, g_counts, opts, stop_set, iteration
        )

    # Uncertainty from primary thinker's step-0 distribution (post-penalty)
    raw_step0_primary = rollouts[0].step_logprobs[0] if rollouts[0].step_logprobs else {}
    step0_primary = _adjust_step0(raw_step0_primary)
    uncertainty = _measure_uncertainty_from_logprobs(step0_primary)

    # Single-thinker fast path: bit-for-bit greedy parity with vanilla vLLM
    if num_thinkers == 1:
        r0 = rollouts[0]
        if eff_temp <= 0.0 or not step0_primary:
            return r0.token_ids[0], [0], uncertainty, 1.0
        cand_ids = list(step0_primary.keys())
        cand_scores = torch.tensor(
            [step0_primary[t] for t in cand_ids], dtype=torch.float32
        )
        tok = _sample_from_candidate_scores(
            cand_ids,
            cand_scores,
            eff_temp,
            eff_top_p,
            eff_top_k,
            eff_min_p,
            generator,
        )
        return tok, [0], uncertainty, 1.0

    # 1. Per-thinker rollout quality: mean negative log-likelihood across lookahead steps
    losses = torch.empty(num_thinkers, dtype=torch.float32)
    for r, ro in enumerate(rollouts):
        step_nlls: list[float] = []
        for j, tok_id in enumerate(ro.token_ids):
            if j < len(ro.step_logprobs) and tok_id in ro.step_logprobs[j]:
                step_nlls.append(-ro.step_logprobs[j][tok_id])
            elif j < len(ro.step_logprobs) and ro.step_logprobs[j]:
                step_nlls.append(-min(ro.step_logprobs[j].values()))
        losses[r] = sum(step_nlls) / len(step_nlls) if step_nlls else 20.0

    # 2. Compact sparse-to-dense rollout distribution embeddings for diversity scoring
    feature_index: dict[tuple[int, int], int] = {}
    for ro in rollouts:
        for j, lp_dict in enumerate(ro.step_logprobs):
            for tok_id in lp_dict:
                key = (j, tok_id)
                if key not in feature_index:
                    feature_index[key] = len(feature_index)

    if feature_index:
        dist_embeds = torch.zeros(
            (num_thinkers, len(feature_index)), dtype=torch.float32
        )
        for r, ro in enumerate(rollouts):
            for j, lp_dict in enumerate(ro.step_logprobs):
                for tok_id, lp in lp_dict.items():
                    dist_embeds[r, feature_index[(j, tok_id)]] = math.exp(
                        max(-40.0, lp)
                    )
    else:
        dist_embeds = torch.eye(num_thinkers, dtype=torch.float32)

    best_thinkers, best_scores = select_best_thinkers(
        config, dist_embeds, -losses, dist_embeds
    )
    best_indices = [int(i) for i in best_thinkers.tolist()]
    acceptance_rate = float(
        (best_scores > config.acceptance_threshold).float().mean().item()
    )

    # 3. Single winning thinker: honor its exact step-0 token / perturbed distribution
    if len(best_indices) == 1:
        b = best_indices[0]
        ro = rollouts[b]
        if eff_temp <= 0.0 or not ro.step_logprobs or not ro.step_logprobs[0]:
            return ro.token_ids[0], best_indices, uncertainty, acceptance_rate
        adjusted = _adjust_step0(ro.step_logprobs[0])
        perturbed = _apply_step0_perturbation_to_logprobs(
            adjusted, b, acceptance_threshold, temperatures
        )
        cand_ids = list(perturbed.keys())
        cand_scores = torch.tensor(
            [perturbed[t] for t in cand_ids], dtype=torch.float32
        )
        tok = _sample_from_candidate_scores(
            cand_ids,
            cand_scores,
            eff_temp,
            eff_top_p,
            eff_top_k,
            eff_min_p,
            generator,
        )
        return tok, best_indices, uncertainty, acceptance_rate

    # 4. Multi-thinker fusion: weighted sum of selected thinkers' post-penalty step-0 distributions
    weights = torch.softmax(best_scores.float(), dim=0)
    perturbed_dicts: list[dict[int, float]] = []
    candidate_set: set[int] = set()
    global_min_lp = 0.0

    for b in best_indices:
        ro = rollouts[b]
        raw_step0 = ro.step_logprobs[0] if ro.step_logprobs else {}
        if not raw_step0 and ro.token_ids:
            raw_step0 = {ro.token_ids[0]: 0.0}
        adjusted = _adjust_step0(raw_step0)
        pert = _apply_step0_perturbation_to_logprobs(
            adjusted, b, acceptance_threshold, temperatures
        )
        if pert:
            global_min_lp = min(global_min_lp, min(pert.values()))
        perturbed_dicts.append(pert)
        candidate_set.update(pert.keys())

    candidate_ids = sorted(candidate_set)
    floor_lp = global_min_lp - 10.0
    fused_scores = torch.zeros(len(candidate_ids), dtype=torch.float32)

    for w, pert in zip(weights.tolist(), perturbed_dicts):
        for i, tok_id in enumerate(candidate_ids):
            fused_scores[i] += w * pert.get(tok_id, floor_lp)

    next_token_id = _sample_from_candidate_scores(
        candidate_ids,
        fused_scores,
        eff_temp,
        eff_top_p,
        eff_top_k,
        eff_min_p,
        generator,
    )
    return next_token_id, best_indices, uncertainty, acceptance_rate


def _encode_prompt(
    prompt: Union[str, Sequence[int], list[dict[str, Any]]],
    tokenizer: Any,
    apply_chat_template: bool,
) -> list[int]:
    """Normalize string, chat messages, or token-id prompt into `list[int]`."""
    if isinstance(prompt, (list, tuple)) and (len(prompt) == 0 or isinstance(prompt[0], int)):
        return [int(t) for t in prompt]

    if apply_chat_template:
        messages = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        )
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return [int(t) for t in tokenizer.encode(rendered)]

    if isinstance(prompt, str):
        return [int(t) for t in tokenizer.encode(prompt)]

    raise TypeError(
        "prompt must be a str, list[int] token IDs, or chat messages (with apply_chat_template=True)"
    )


def _resolve_stop_token_ids(
    tokenizer: Any,
    stop_token_ids: Optional[Sequence[int]] = None,
    fallback_eos_id: Optional[int] = None,
    model_config: Any = None,
) -> set[int]:
    stops: set[int] = set()

    def _add(val: Any) -> None:
        if isinstance(val, int) and not isinstance(val, bool):
            stops.add(val)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, int) and not isinstance(item, bool):
                    stops.add(item)

    if stop_token_ids is not None:
        _add(stop_token_ids)
    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_id", None))
    if fallback_eos_id is not None:
        _add(fallback_eos_id)
    if model_config is not None:
        hf_cfg = getattr(model_config, "hf_config", None)
        if hf_cfg is not None:
            _add(getattr(hf_cfg, "eos_token_id", None))
        if hasattr(model_config, "get_diff_sampling_param"):
            try:
                diff = model_config.get_diff_sampling_param()
                _add(diff.get("stop_token_ids"))
            except Exception:
                pass
    return stops


class ReasonFlowVLLM:
    """Synchronous offline vLLM strategy running ReasonFlow with Automatic Prefix Caching."""

    def __init__(
        self,
        config: ReasonFlowConfig,
        llm: Any = None,
        model: Optional[str] = None,
        max_logprobs: int = 20,
        **llm_kwargs,
    ) -> None:
        self.config = config
        self.num_of_thinkers = max(1, int(config.num_of_thinkers))
        self.num_of_thoughts = 1 if self.num_of_thinkers == 1 else max(1, int(config.num_of_thoughts))

        if llm is None:
            if not model:
                raise ValueError("Provide either an existing `llm` instance or a `model` name/path.")
            from vllm import LLM

            llm_kwargs.setdefault("enable_prefix_caching", True)
            llm_kwargs.setdefault("max_logprobs", max(max_logprobs, self.num_of_thinkers + 2))
            self.llm = LLM(model=model, **llm_kwargs)
        else:
            self.llm = llm

        self.tokenizer = self.llm.get_tokenizer()
        engine_max_lp = getattr(
            getattr(self.llm, "llm_engine", None), "model_config", None
        )
        configured_max_lp = getattr(engine_max_lp, "max_logprobs", max_logprobs)
        self.logprobs_k = min(max(self.num_of_thinkers + 2, 8), int(configured_max_lp))

    def generate_thoughts(
        self,
        prompt: Union[str, Sequence[int], list[dict[str, Any]]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        logit_bias: Optional[Mapping[Union[int, str], float]] = None,
        bad_words: Optional[list[str]] = None,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        sampling: Optional[ReasonFlowSamplingOptions] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        apply_chat_template: bool = False,
        stream: bool = False,
        seed: Optional[int] = None,
    ) -> ReasonFlowGenerationResult:
        """Generate tokens using ReasonFlow multi-path search over `vllm.LLM`."""
        opts = sampling or ReasonFlowSamplingOptions(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty,
            logit_bias=_normalize_logit_bias(logit_bias),
            bad_words=bad_words,
            min_tokens=min_tokens,
            ignore_eos=ignore_eos,
        )
        if opts.logit_bias is not None:
            opts = ReasonFlowSamplingOptions(
                temperature=opts.temperature,
                top_p=opts.top_p,
                top_k=opts.top_k,
                min_p=opts.min_p,
                presence_penalty=opts.presence_penalty,
                frequency_penalty=opts.frequency_penalty,
                repetition_penalty=opts.repetition_penalty,
                logit_bias=_normalize_logit_bias(opts.logit_bias),
                bad_words=opts.bad_words,
                min_tokens=opts.min_tokens,
                ignore_eos=opts.ignore_eos,
            )

        prompt_token_ids = _encode_prompt(prompt, self.tokenizer, apply_chat_template)
        stops = (
            {int(t) for t in (stop_token_ids or ())}
            if opts.ignore_eos
            else _resolve_stop_token_ids(self.tokenizer, stop_token_ids)
        )

        if max_new_tokens <= 0:
            return ReasonFlowGenerationResult(
                token_ids=[],
                text="",
                best_thinkers_summary=[],
                finish_reason="length",
                prompt_tokens=len(prompt_token_ids),
                completion_tokens=0,
            )

        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))

        cur_token_ids = list(prompt_token_ids)
        prompt_token_set = set(prompt_token_ids)
        generated_counts: Counter[int] = Counter()
        generated_ids: list[int] = []
        best_thinkers_summary: list[list[int]] = []
        finish_reason = "length"
        prev_text = ""

        current_uncertainty = 0.5
        prev_acceptance_rate: Optional[float] = None

        for iteration in range(max_new_tokens):
            current_temperatures = dynamic_temperature_scheduling(
                iteration,
                self.config,
                (
                    torch.tensor([prev_acceptance_rate], dtype=torch.float32)
                    if prev_acceptance_rate is not None
                    else None
                ),
            )
            current_threshold = (
                self.config.acceptance_threshold
                if iteration == 0
                else adapt_acceptance_threshold(
                    self.config, iteration, current_uncertainty, prev_acceptance_rate
                )
            )
            num_thoughts = (
                1
                if self.num_of_thinkers == 1
                else max(
                    1,
                    determine_thought_length(
                        self.config, len(cur_token_ids), iteration, current_uncertainty
                    ),
                )
            )

            prompts = [
                TokensPrompt(prompt_token_ids=list(cur_token_ids))
                for _ in range(self.num_of_thinkers)
            ]
            sp_list = build_thinker_sampling_params(
                num_of_thinkers=self.num_of_thinkers,
                num_of_thoughts=num_thoughts,
                acceptance_threshold=current_threshold,
                temperatures=current_temperatures,
                logprobs_k=self.logprobs_k,
                stop_token_ids=list(stops) if stops else None,
                sampling=opts,
                orig_prompt_len=len(prompt_token_ids),
                cur_prompt_len=len(cur_token_ids),
                remaining_min_tokens=max(0, opts.min_tokens - iteration),
            )

            request_outputs = self.llm.generate(prompts, sp_list, use_tqdm=False)
            rollouts = [_extract_rollout(ro.outputs[0]) for ro in request_outputs]

            if not rollouts[0].token_ids:
                finish_reason = "stop"
                break

            next_token_id, best_indices, current_uncertainty, prev_acceptance_rate = (
                score_and_select_next_token(
                    rollouts=rollouts,
                    config=self.config,
                    acceptance_threshold=current_threshold,
                    temperatures=current_temperatures,
                    sampling=opts,
                    prompt_token_set=prompt_token_set,
                    generated_counts=generated_counts,
                    stops=stops,
                    iteration=iteration,
                    generator=gen,
                )
            )

            cur_token_ids.append(next_token_id)
            generated_ids.append(next_token_id)
            generated_counts[next_token_id] += 1
            best_thinkers_summary.append(best_indices)

            if stream:
                decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                delta = decoded[len(prev_text) :]
                prev_text = decoded
                if delta:
                    print(delta, end="", flush=True)

            if next_token_id in stops and iteration >= opts.min_tokens:
                finish_reason = "stop"
                break

        final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return ReasonFlowGenerationResult(
            token_ids=generated_ids,
            text=final_text,
            best_thinkers_summary=best_thinkers_summary,
            finish_reason=finish_reason,
            prompt_tokens=len(prompt_token_ids),
            completion_tokens=len(generated_ids),
        )


class AsyncReasonFlowVLLM:
    """Async / streaming ReasonFlow strategy over vLLM's `EngineClient` (e.g. `AsyncLLM`, `vllm serve`).

    By default (`branch_on_fork=True`), runs a single continuous vLLM stream at
    full native throughput on high-confidence tokens where no thinker can diverge
    (`p_1 / p_0 <= min(acceptance_threshold, t0 / t1)`), and only forks `N`
    thinkers × `K` thoughts at genuine decision forks. This is mathematically
    lossless for greedy step-0 perturbation while cutting ZMQ round-trips and
    hybrid/KV prefix-tail recomputation by 4-10x.
    """

    def __init__(
        self,
        config: ReasonFlowConfig,
        engine_client: Any,
        tokenizer: Any = None,
        max_logprobs: int = 20,
        branch_on_fork: bool = True,
        branch_threshold: Optional[float] = None,
    ) -> None:
        self.config = config
        self.engine_client = engine_client
        self.num_of_thinkers = max(1, int(config.num_of_thinkers))
        self.num_of_thoughts = (
            1 if self.num_of_thinkers == 1 else max(1, int(config.num_of_thoughts))
        )
        self.branch_on_fork = bool(branch_on_fork)
        self.branch_threshold = (
            float(branch_threshold) if branch_threshold is not None else None
        )

        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif getattr(engine_client, "renderer", None) is not None:
            self.tokenizer = engine_client.renderer.get_tokenizer()
        else:
            raise ValueError("tokenizer could not be resolved from engine_client")

        model_cfg = getattr(engine_client, "model_config", None)
        configured_max_lp = getattr(model_cfg, "max_logprobs", max_logprobs)
        self.logprobs_k = min(max(self.num_of_thinkers + 1, 6), int(configured_max_lp))

    async def _abort_quietly(self, request_id: str) -> None:
        abort_fn = getattr(self.engine_client, "abort", None)
        if abort_fn is None:
            return
        try:
            await abort_fn(request_id)
        except Exception:
            pass

    async def _run_thinker(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
        request_id: str,
    ) -> ThinkerRollout:
        final_output = None
        async for req_out in self.engine_client.generate(
            TokensPrompt(prompt_token_ids=prompt_token_ids),
            sampling_params,
            request_id,
        ):
            final_output = req_out
        if final_output is None or not final_output.outputs:
            return ThinkerRollout(token_ids=[], step_logprobs=[])
        return _extract_rollout(final_output.outputs[0])

    async def _branch_one_step(
        self,
        cur_token_ids: list[int],
        orig_prompt_len: int,
        prompt_token_set: set[int],
        generated_counts: Mapping[int, int],
        iteration: int,
        current_uncertainty: float,
        current_threshold: float,
        current_temperatures: Sequence[float],
        stops: set[int],
        sampling: ReasonFlowSamplingOptions,
        gen: torch.Generator,
        prefix: str,
    ) -> Optional[tuple[int, list[int], float, float]]:
        num_thoughts = (
            1
            if self.num_of_thinkers == 1
            else max(
                1,
                determine_thought_length(
                    self.config, len(cur_token_ids), iteration, current_uncertainty
                ),
            )
        )
        sp_list = build_thinker_sampling_params(
            num_of_thinkers=self.num_of_thinkers,
            num_of_thoughts=num_thoughts,
            acceptance_threshold=current_threshold,
            temperatures=current_temperatures,
            logprobs_k=self.logprobs_k,
            stop_token_ids=list(stops) if stops else None,
            sampling=sampling,
            orig_prompt_len=orig_prompt_len,
            cur_prompt_len=len(cur_token_ids),
            remaining_min_tokens=max(0, sampling.min_tokens - iteration),
        )
        rollouts = await asyncio.gather(
            *(
                self._run_thinker(
                    list(cur_token_ids), sp, f"{prefix}-s{iteration}-t{r}"
                )
                for r, sp in enumerate(sp_list)
            )
        )
        if not rollouts[0].token_ids:
            return None
        return score_and_select_next_token(
            rollouts=rollouts,
            config=self.config,
            acceptance_threshold=current_threshold,
            temperatures=current_temperatures,
            sampling=sampling,
            prompt_token_set=prompt_token_set,
            generated_counts=generated_counts,
            stops=stops,
            iteration=iteration,
            generator=gen,
        )

    async def generate_stream(
        self,
        prompt: Union[str, Sequence[int], list[dict[str, Any]]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        logit_bias: Optional[Mapping[Union[int, str], float]] = None,
        bad_words: Optional[list[str]] = None,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        sampling: Optional[ReasonFlowSamplingOptions] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        stop_strings: Optional[Sequence[str]] = None,
        skip_special_tokens: bool = True,
        apply_chat_template: bool = False,
        seed: Optional[int] = None,
        request_id_prefix: Optional[str] = None,
    ) -> AsyncIterator[ReasonFlowStepChunk]:
        """Yield accepted tokens incrementally as ReasonFlow advances."""
        opts = sampling or ReasonFlowSamplingOptions(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty,
            logit_bias=_normalize_logit_bias(logit_bias),
            bad_words=bad_words,
            min_tokens=min_tokens,
            ignore_eos=ignore_eos,
        )
        if opts.logit_bias is not None:
            opts = ReasonFlowSamplingOptions(
                temperature=opts.temperature,
                top_p=opts.top_p,
                top_k=opts.top_k,
                min_p=opts.min_p,
                presence_penalty=opts.presence_penalty,
                frequency_penalty=opts.frequency_penalty,
                repetition_penalty=opts.repetition_penalty,
                logit_bias=_normalize_logit_bias(opts.logit_bias),
                bad_words=opts.bad_words,
                min_tokens=opts.min_tokens,
                ignore_eos=opts.ignore_eos,
            )

        prompt_token_ids = _encode_prompt(prompt, self.tokenizer, apply_chat_template)
        fallback_eos = None
        renderer = getattr(self.engine_client, "renderer", None)
        if renderer is not None and hasattr(renderer, "get_eos_token_id"):
            fallback_eos = renderer.get_eos_token_id()
        model_cfg = getattr(self.engine_client, "model_config", None)
        stops = (
            {int(t) for t in (stop_token_ids or ())}
            if opts.ignore_eos
            else _resolve_stop_token_ids(
                self.tokenizer, stop_token_ids, fallback_eos, model_config=model_cfg
            )
        )
        stop_str_list = [s for s in (stop_strings or ()) if s]

        if max_new_tokens <= 0:
            return

        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))

        prefix = request_id_prefix or f"rf-{uuid.uuid4().hex[:8]}"
        cur_token_ids = list(prompt_token_ids)
        prompt_token_set = set(prompt_token_ids)
        generated_counts: Counter[int] = Counter()
        decoder = _IncrementalDecoder(
            self.tokenizer, skip_special_tokens=skip_special_tokens
        )

        def _commit_and_build_chunk(
            tok_id: int, best_indices: list[int], step_idx: int
        ) -> tuple[ReasonFlowStepChunk, bool]:
            cur_token_ids.append(tok_id)
            generated_counts[tok_id] += 1
            hit_stop = tok_id in stops and step_idx >= opts.min_tokens
            delta = ""
            if not hit_stop:
                prev_len = len(decoder.full_text)
                delta = decoder.append_and_decode_delta(tok_id)
                if stop_str_list and decoder.full_text and step_idx >= opts.min_tokens:
                    # Check tail window covering any stop string spanning the new delta
                    max_stop_len = max(len(s) for s in stop_str_list)
                    search_start = max(0, prev_len - max_stop_len)
                    tail = decoder.full_text[search_start:]
                    for stop_s in stop_str_list:
                        rel_idx = tail.find(stop_s)
                        if rel_idx != -1:
                            cut_pos = search_start + rel_idx
                            delta = decoder.full_text[prev_len:cut_pos]
                            decoder.full_text = decoder.full_text[:cut_pos]
                            hit_stop = True
                            break

            is_last = step_idx == max_new_tokens - 1
            finish_reason = "stop" if hit_stop else ("length" if is_last else None)
            chunk = ReasonFlowStepChunk(
                token_id=tok_id,
                delta_text=delta,
                best_thinkers=best_indices,
                step_index=step_idx,
                finish_reason=finish_reason,
            )
            return chunk, hit_stop

        current_uncertainty = 0.5
        prev_acceptance_rate: Optional[float] = None
        iteration = 0

        # --- Fast path: Adaptive Branch-on-Fork (also single-stream for num_of_thinkers == 1) ---
        orig_prompt_len = len(prompt_token_ids)
        if self.branch_on_fork or self.num_of_thinkers == 1:
            stream_epoch = 0
            while iteration < max_new_tokens:
                remaining = max_new_tokens - iteration
                fast_req_id = f"{prefix}-fast-{stream_epoch}"
                stream_epoch += 1

                vllm_pres, vllm_freq, pen_extra = _build_cross_fork_penalty_args(
                    opts, orig_prompt_len, len(cur_token_ids)
                )
                rem_min_tokens = min(max(0, opts.min_tokens - iteration), remaining)

                # Run the fast stream with the user's ACTUAL sampling parameters
                # (temperature, top_p, top_k, min_p, penalties, logit_bias, bad_words)
                # directly on GPU so non-fork tokens NEVER require Python re-sampling
                # or stream aborts/reopens.
                fast_sp = SamplingParams(
                    max_tokens=remaining,
                    temperature=opts.temperature,
                    top_p=opts.top_p,
                    top_k=opts.top_k,
                    min_p=opts.min_p,
                    presence_penalty=vllm_pres,
                    frequency_penalty=vllm_freq,
                    repetition_penalty=opts.repetition_penalty,
                    logit_bias=opts.logit_bias,
                    bad_words=opts.bad_words,
                    min_tokens=rem_min_tokens,
                    ignore_eos=opts.ignore_eos,
                    logprobs=2 if self.num_of_thinkers > 1 else None,
                    stop_token_ids=list(stops) if stops else None,
                    skip_special_tokens=False,
                    detokenize=False,
                    output_kind=RequestOutputKind.DELTA,
                    extra_args=pen_extra or None,
                )

                fast_gen = self.engine_client.generate(
                    TokensPrompt(prompt_token_ids=list(cur_token_ids)),
                    fast_sp,
                    fast_req_id,
                )
                need_fork = False
                fork_temperatures: Sequence[float] = self.config.temperatures
                fork_threshold: float = self.config.acceptance_threshold
                stream_produced_any = False

                try:
                    async for req_out in fast_gen:
                        if not req_out.outputs:
                            continue
                        ro = _extract_rollout(req_out.outputs[0])
                        if not ro.token_ids:
                            continue
                        stream_produced_any = True

                        for tok_idx, tok_id in enumerate(ro.token_ids):
                            if iteration >= max_new_tokens:
                                break

                            if self.num_of_thinkers == 1:
                                chunk, hit_stop = _commit_and_build_chunk(
                                    tok_id, [0], iteration
                                )
                                iteration += 1
                                yield chunk
                                if hit_stop or iteration >= max_new_tokens:
                                    if stop_str_list and hit_stop and tok_id not in stops:
                                        await self._abort_quietly(fast_req_id)
                                    return
                                continue

                            raw_step_lp = (
                                ro.step_logprobs[tok_idx]
                                if tok_idx < len(ro.step_logprobs)
                                else {}
                            )

                            current_temperatures = dynamic_temperature_scheduling(
                                iteration,
                                self.config,
                                (
                                    torch.tensor(
                                        [prev_acceptance_rate], dtype=torch.float32
                                    )
                                    if prev_acceptance_rate is not None
                                    else None
                                ),
                            )
                            current_threshold = (
                                self.config.acceptance_threshold
                                if iteration == 0
                                else adapt_acceptance_threshold(
                                    self.config,
                                    iteration,
                                    current_uncertainty,
                                    prev_acceptance_rate,
                                )
                            )

                            t0 = max(float(current_temperatures[0]), 1e-6)
                            t1 = max(float(current_temperatures[1]), 1e-6)
                            effective_fork_thr = (
                                self.branch_threshold
                                if self.branch_threshold is not None
                                else min(current_threshold, t0 / t1)
                            )
                            # Fork detection uses raw model uncertainty (p_1 / p_0) so
                            # presence_penalty doesn't artificially turn common words into forks.
                            prob_ratio = _top2_prob_ratio_from_logprobs(raw_step_lp)

                            if (
                                (tok_id not in stops or iteration < opts.min_tokens)
                                and prob_ratio > effective_fork_thr
                            ):
                                need_fork = True
                                fork_temperatures = current_temperatures
                                fork_threshold = current_threshold
                                break

                            # Non-fork token: already sampled on GPU with exact user
                            # temperature/top_p/top_k/min_p/penalties -> zero CPU work!
                            current_uncertainty = _measure_uncertainty_from_logprobs(
                                raw_step_lp
                            )
                            prev_acceptance_rate = 1.0
                            chunk, hit_stop = _commit_and_build_chunk(
                                tok_id, [0], iteration
                            )
                            iteration += 1
                            yield chunk

                            if hit_stop or iteration >= max_new_tokens:
                                if stop_str_list and hit_stop and tok_id not in stops:
                                    await self._abort_quietly(fast_req_id)
                                return

                        if need_fork:
                            break
                finally:
                    await fast_gen.aclose()
                    if need_fork:
                        await self._abort_quietly(fast_req_id)

                if need_fork:
                    branch_res = await self._branch_one_step(
                        cur_token_ids=cur_token_ids,
                        orig_prompt_len=orig_prompt_len,
                        prompt_token_set=prompt_token_set,
                        generated_counts=generated_counts,
                        iteration=iteration,
                        current_uncertainty=current_uncertainty,
                        current_threshold=fork_threshold,
                        current_temperatures=fork_temperatures,
                        stops=stops,
                        sampling=opts,
                        gen=gen,
                        prefix=prefix,
                    )
                    if branch_res is None:
                        return
                    (
                        next_token_id,
                        best_indices,
                        current_uncertainty,
                        prev_acceptance_rate,
                    ) = branch_res
                    chunk, hit_stop = _commit_and_build_chunk(
                        next_token_id, best_indices, iteration
                    )
                    iteration += 1
                    yield chunk
                    if hit_stop:
                        return
                    continue

                # If the stream produced nothing (empty finish) or reached max_new_tokens, stop.
                if not stream_produced_any or iteration >= max_new_tokens:
                    return
                # Otherwise continue from updated cur_token_ids (e.g. engine ended early without EOS).
                continue

        # --- Always-branch mode (`branch_on_fork=False`) ---
        while iteration < max_new_tokens:
            current_temperatures = dynamic_temperature_scheduling(
                iteration,
                self.config,
                (
                    torch.tensor([prev_acceptance_rate], dtype=torch.float32)
                    if prev_acceptance_rate is not None
                    else None
                ),
            )
            current_threshold = (
                self.config.acceptance_threshold
                if iteration == 0
                else adapt_acceptance_threshold(
                    self.config, iteration, current_uncertainty, prev_acceptance_rate
                )
            )
            branch_res = await self._branch_one_step(
                cur_token_ids=cur_token_ids,
                orig_prompt_len=orig_prompt_len,
                prompt_token_set=prompt_token_set,
                generated_counts=generated_counts,
                iteration=iteration,
                current_uncertainty=current_uncertainty,
                current_threshold=current_threshold,
                current_temperatures=current_temperatures,
                stops=stops,
                sampling=opts,
                gen=gen,
                prefix=prefix,
            )
            if branch_res is None:
                break

            (
                next_token_id,
                best_indices,
                current_uncertainty,
                prev_acceptance_rate,
            ) = branch_res
            chunk, hit_stop = _commit_and_build_chunk(
                next_token_id, best_indices, iteration
            )
            iteration += 1
            yield chunk
            if hit_stop:
                break

    async def generate_thoughts(
        self,
        prompt: Union[str, Sequence[int], list[dict[str, Any]]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        logit_bias: Optional[Mapping[Union[int, str], float]] = None,
        bad_words: Optional[list[str]] = None,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        sampling: Optional[ReasonFlowSamplingOptions] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        stop_strings: Optional[Sequence[str]] = None,
        skip_special_tokens: bool = True,
        apply_chat_template: bool = False,
        seed: Optional[int] = None,
        request_id_prefix: Optional[str] = None,
    ) -> ReasonFlowGenerationResult:
        """Collect all streamed chunks into a `ReasonFlowGenerationResult`."""
        prompt_token_ids = _encode_prompt(prompt, self.tokenizer, apply_chat_template)
        token_ids: list[int] = []
        best_thinkers_summary: list[list[int]] = []
        text_parts: list[str] = []
        finish_reason = "length"

        async for chunk in self.generate_stream(
            prompt=prompt_token_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty,
            logit_bias=logit_bias,
            bad_words=bad_words,
            min_tokens=min_tokens,
            ignore_eos=ignore_eos,
            sampling=sampling,
            stop_token_ids=stop_token_ids,
            stop_strings=stop_strings,
            skip_special_tokens=skip_special_tokens,
            apply_chat_template=False,
            seed=seed,
            request_id_prefix=request_id_prefix,
        ):
            token_ids.append(chunk.token_id)
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)
            best_thinkers_summary.append(chunk.best_thinkers)
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason

        text = "".join(text_parts)
        return ReasonFlowGenerationResult(
            token_ids=token_ids,
            text=text,
            best_thinkers_summary=best_thinkers_summary,
            finish_reason=finish_reason,
            prompt_tokens=len(prompt_token_ids),
            completion_tokens=len(token_ids),
        )
