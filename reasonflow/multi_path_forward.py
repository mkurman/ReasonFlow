import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .generation.cache import crop_cache, get_cache_seq_length

warnings.filterwarnings("ignore")


@dataclass
class ReasonFlowOutput(CausalLMOutputWithPast):
    """CausalLMOutputWithPast extended with actual last-layer hidden states and optional debug metadata."""

    last_hidden_state: Optional[torch.FloatTensor] = None
    metadata: Optional[Dict[str, Any]] = None


def _get_noise_generator(
    model: torch.nn.Module,
    device: torch.device,
    random_seed_base: int,
) -> torch.Generator:
    """Return a persistent per-(device, seed) generator to avoid per-token generator construction."""
    gen_cache = getattr(model, "_reasonflow_noise_generators", None)
    if gen_cache is None:
        gen_cache = {}
        model._reasonflow_noise_generators = gen_cache

    key = (device, int(random_seed_base))
    gen = gen_cache.get(key)
    if gen is None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(random_seed_base))
        gen_cache[key] = gen
    return gen


def multiple_path_with_noise_inference(
    self,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    thinker_ids: Union[Sequence[int], torch.Tensor] = (0,),
    num_of_thoughts: int = 3,
    acceptance_threshold: float = 0.5,
    temperatures: Optional[Union[Sequence[float], torch.Tensor]] = None,
    use_tokens: bool = True,
    noise_scale: float = 1.0,
    random_seed_base: int = 3407,
    use_early_stopping: bool = False,
    early_stopping_threshold: float = 0.1,
    diversity_penalty: float = 0.0,
    debug: bool = False,
) -> Union[Tuple, ReasonFlowOutput]:
    """Perform multi-path speculative thought inference in raw logit space.

    Key invariants:
      * Only the last hidden position ``[:, -1:, :]`` is projected through ``lm_head``.
      * Returned ``logits`` are raw logits (never pre-softmaxed) of exact shape
        ``[batch_size, actual_thoughts, vocab_size]``, so ``logits[:, 0:1, :]`` is
        always the next-token distribution even when ``num_of_thoughts == 1`` or
        early stopping triggers.
      * ``past_key_values`` is cropped back to the accepted ``j == 0`` sequence
        length so speculative thought steps ``j > 0`` never pollute a mutable
        ``DynamicCache``.
      * ``last_hidden_state`` carries the actual last-layer hidden representation
        ``[batch_size, hidden_dim]`` for downstream diversity scoring.
    """
    output_attentions = (
        output_attentions
        if output_attentions is not None
        else self.config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else self.config.output_hidden_states
    )
    return_dict = (
        return_dict if return_dict is not None else self.config.use_return_dict
    )
    if use_cache is None:
        use_cache = getattr(self.config, "use_cache", True)

    num_of_thoughts = max(1, int(num_of_thoughts))
    if temperatures is None:
        temperatures = (0.7, 1.3)

    batch_size = input_ids.shape[0]
    device = input_ids.device

    with torch.no_grad():
        # Compute embeddings once and apply vectorized noise with a single persistent generator
        if batch_size == 1:
            input_embs = self.model.embed_tokens(input_ids)
        else:
            base_embeds = self.model.embed_tokens(input_ids[:1])  # [1, S, D]
            seq_len, embed_dim = base_embeds.shape[1], base_embeds.shape[2]
            if noise_scale == 0.0:
                input_embs = base_embeds.expand(batch_size, seq_len, embed_dim).contiguous()
            else:
                gen = _get_noise_generator(self, device, random_seed_base)
                input_embs = torch.empty(
                    (batch_size, seq_len, embed_dim),
                    device=device,
                    dtype=base_embeds.dtype,
                )
                input_embs[0] = base_embeds[0]
                torch.rand(
                    (batch_size - 1, seq_len, embed_dim),
                    device=device,
                    dtype=base_embeds.dtype,
                    generator=gen,
                    out=input_embs[1:],
                )
                input_embs[1:].mul_(noise_scale).add_(1.0).mul_(base_embeds)

        # Pre-extend attention mask once for all thought steps (zero per-thought torch.cat)
        if attention_mask is not None:
            base_mask_len = attention_mask.shape[1]
            if num_of_thoughts > 1:
                thought_ones = torch.ones(
                    (batch_size, num_of_thoughts - 1),
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                )
                extended_attention_mask = torch.cat([attention_mask, thought_ones], dim=1)
            else:
                extended_attention_mask = attention_mask
        else:
            base_mask_len = 0
            extended_attention_mask = None

        cur_cache_position = cache_position
        cur_position_ids = position_ids

        thought_logits: Optional[torch.Tensor] = None
        actual_thoughts = 0
        accepted_cache_len: Optional[int] = None
        next_embeds: Optional[torch.Tensor] = None
        last_hidden: Optional[torch.Tensor] = None
        step_logits: Optional[torch.Tensor] = None
        outputs = None

        for j in range(num_of_thoughts):
            step_attention_mask = (
                extended_attention_mask[:, : base_mask_len + j]
                if extended_attention_mask is not None
                else None
            )

            outputs = self.model(
                input_ids=None,
                attention_mask=step_attention_mask,
                position_ids=cur_position_ids,
                past_key_values=past_key_values,
                inputs_embeds=input_embs if j == 0 else next_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
                cache_position=cur_cache_position,
            )

            # Slice ONLY the final sequence position before lm_head ([B, 1, D])
            last_hidden = outputs["last_hidden_state"][:, -1:, :]

            if use_cache:
                past_key_values = outputs["past_key_values"]
                if j == 0 and past_key_values is not None:
                    accepted_cache_len = get_cache_seq_length(past_key_values)
            else:
                past_key_values = None

            # Project only the last position to raw logits in float32 ([B, 1, V])
            step_logits = self.lm_head(last_hidden).float()

            # Vectorized top-k perturbation at j == 0 in raw logit space (zero GPU-CPU syncs)
            if j == 0 and batch_size > 1:
                vocab_size = step_logits.shape[-1]
                if isinstance(thinker_ids, torch.Tensor):
                    thinker_ranks = thinker_ids.to(device=device, dtype=torch.long)
                    max_k = min(batch_size, vocab_size)
                else:
                    thinker_list = list(thinker_ids)
                    thinker_ranks = torch.tensor(thinker_list, device=device, dtype=torch.long)
                    max_rank = max(thinker_list) if thinker_list else 0
                    max_k = min(max(batch_size, max_rank + 1), vocab_size)

                if max_k >= 2:
                    thinker_ranks = thinker_ranks.clamp(min=0, max=max_k - 1)
                    logits_2d = step_logits[:, 0, :]  # [B, V]

                    topk_vals, topk_idx = torch.topk(
                        logits_2d, k=max_k, dim=-1, largest=True, sorted=True
                    )
                    rank_col = thinker_ranks.unsqueeze(1)  # [B, 1]

                    l0 = topk_vals[:, 0]
                    idx0 = topk_idx[:, 0]
                    lr = topk_vals.gather(1, rank_col).squeeze(1)
                    idxr = topk_idx.gather(1, rank_col).squeeze(1)

                    is_non_primary = thinker_ranks > 0
                    # Exact probability ratio p(idxr) / p(idx0) = exp(lr - l0)
                    prob_ratio = torch.exp((lr - l0).clamp(min=-80.0, max=80.0))
                    swap_mask = is_non_primary & (prob_ratio > acceptance_threshold)
                    scale_mask = is_non_primary & (~swap_mask)

                    t0 = max(float(temperatures[0]), 1e-6)
                    t1 = max(float(temperatures[1]), 1e-6)
                    log_t0 = math.log(t0)
                    log_t1 = math.log(t1)

                    new_l0 = torch.where(
                        swap_mask, lr, torch.where(scale_mask, l0 + log_t0, l0)
                    )
                    new_lr = torch.where(
                        swap_mask, l0, torch.where(scale_mask, lr + log_t1, lr)
                    )

                    logits_2d = logits_2d.scatter(1, idx0.unsqueeze(1), new_l0.unsqueeze(1))
                    logits_2d = logits_2d.scatter(1, idxr.unsqueeze(1), new_lr.unsqueeze(1))
                    step_logits = logits_2d.unsqueeze(1)

            # Preallocate thought-step logits buffer on first iteration
            if thought_logits is None:
                thought_logits = torch.empty(
                    (batch_size, num_of_thoughts, step_logits.shape[-1]),
                    device=step_logits.device,
                    dtype=torch.float32,
                )
            thought_logits[:, j, :] = step_logits[:, 0, :]
            actual_thoughts = j + 1

            # Optional early stopping when thinker hidden states have converged
            if (
                use_early_stopping
                and j >= 1
                and j < num_of_thoughts - 1
                and batch_size > 1
            ):
                path_variance = torch.var(last_hidden.float(), dim=0, unbiased=False).mean()
                if path_variance < early_stopping_threshold:
                    break

            # Prepare next thought token/hidden-state input only if another step remains
            if j < num_of_thoughts - 1:
                if use_tokens:
                    token_indices = step_logits[:, 0, :].argmax(dim=-1, keepdim=True)
                    next_embeds = self.model.embed_tokens(token_indices)
                else:
                    probs = torch.softmax(step_logits, dim=-1).to(self.lm_head.weight.dtype)
                    next_embeds = torch.matmul(probs, self.lm_head.weight.data)
                    if (
                        hasattr(self, "non_normalized_hidden_states")
                        and self.non_normalized_hidden_states["tensor"].size(0) > 0
                    ):
                        try:
                            non_norm_hs = self.non_normalized_hidden_states["tensor"][:, -1:, :]
                            non_norm_hs = non_norm_hs.to(
                                device=next_embeds.device,
                                dtype=next_embeds.dtype,
                                non_blocking=True,
                            )
                            epsilon = self.model.norm.variance_epsilon
                            norm_weight = self.model.norm.weight
                            variance = (
                                torch.var(non_norm_hs, dim=-1, keepdim=True, unbiased=False)
                                + epsilon
                            )
                            scale = norm_weight * torch.rsqrt(variance)
                            next_embeds = non_norm_hs * scale
                        except Exception:
                            pass

                if cur_cache_position is not None:
                    cur_cache_position = cur_cache_position[..., -1:] + 1
                if cur_position_ids is not None:
                    cur_position_ids = cur_position_ids[..., -1:] + 1

        # Trim thought_logits view if early stopping triggered
        thought_logits = thought_logits[:, :actual_thoughts, :]

        # Crop mutable KV cache back to accepted j == 0 length so speculative thoughts never pollute it
        if (
            use_cache
            and past_key_values is not None
            and accepted_cache_len is not None
            and actual_thoughts > 1
        ):
            past_key_values = crop_cache(past_key_values, accepted_cache_len)

        final_hidden_state = last_hidden[:, -1, :]  # [B, D]

        if diversity_penalty > 0.0 and batch_size > 1:
            hs_2d = final_hidden_state.float()
            similarity_matrix = torch.matmul(hs_2d, hs_2d.transpose(-1, -2))
            diversity_loss = similarity_matrix.mean() * diversity_penalty
            thought_logits = thought_logits - diversity_loss

        path_stats = None
        if debug:
            top_tokens = step_logits[:, 0, :].argmax(dim=-1).float()
            probs = torch.softmax(step_logits[:, 0, :], dim=-1)
            path_stats = {
                "token_diversity": (
                    torch.var(top_tokens, dim=0, unbiased=False).mean().item()
                    if batch_size > 1
                    else 0.0
                ),
                "probability_confidence": probs.max(dim=-1).values.mean().item(),
                "actual_thoughts": actual_thoughts,
            }

        if not return_dict:
            return (
                thought_logits,
                past_key_values,
                outputs.hidden_states,
                outputs.attentions,
            )

        return ReasonFlowOutput(
            loss=None,
            logits=thought_logits,
            past_key_values=past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            last_hidden_state=final_hidden_state,
            metadata=path_stats,
        )
