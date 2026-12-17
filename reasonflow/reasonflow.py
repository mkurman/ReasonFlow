from contextlib import nullcontext
from logging import getLogger
from typing import List, Optional, Tuple, Union

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.generation.utils import (
    GenerationConfig,
    GenerationMixin,
    LogitsProcessorList,
)

from .generation.cache import select_and_broadcast_cache
from .generation.config import ReasonFlowConfig
from .generation.selection import select_best_thinkers
from .generation.temperature import dynamic_temperature_scheduling
from .generation.thoughts import determine_thought_length
from .generation.uncertainty import adapt_acceptance_threshold, measure_uncertainty
from .generation.utils import calculate_loss
from .hooks.last_hs_hook import register_non_norm_hook
from .multi_path_forward import multiple_path_with_noise_inference

logger = getLogger(__name__)


class ReasonFlow(GenerationMixin):
    """
    ReasonFlow implements multi-path reasoning capabilities in language models.

    This class extends the HuggingFace GenerationMixin to provide multi-path
    generation with noise, allowing models to explore multiple reasoning paths
    and fuse the best results.
    """

    def __init__(
        self,
        config: ReasonFlowConfig,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
    ):
        """
        Initialize ReasonFlow.

        Args:
            config: Configuration object for ReasonFlow
            model: The pretrained language model
            tokenizer: The tokenizer for the model
        """
        self.config = config
        self.model = model

        # Register the hook to get the non-normalized hidden states
        register_non_norm_hook(self.model)

        self.tokenizer = tokenizer
        self.generation_config = model.generation_config

        # GenerationMixin backward compatibility across transformers 4.x and 5.x
        self.config.is_encoder_decoder = getattr(
            model.config, "is_encoder_decoder", False
        )
        if hasattr(model.config, "_get_non_default_generation_parameters"):
            self.config._get_non_default_generation_parameters = (
                model.config._get_non_default_generation_parameters
            )
        if hasattr(model.config, "_get_generation_parameters"):
            self.config._get_generation_parameters = (
                model.config._get_generation_parameters
            )

        self.initialize_parameters()
        self.model.forward = multiple_path_with_noise_inference.__get__(self.model)

    def initialize_parameters(self) -> None:
        """Initialize parameters based on the config."""
        self.num_of_thinkers = max(1, self.config.num_of_thinkers)
        self.num_of_thoughts = max(1, self.config.num_of_thoughts)

        if self.num_of_thinkers == 1:
            self.num_of_thoughts = 1

        if isinstance(self.model.config.eos_token_id, int):
            self.model.config.eos_token_id = [self.model.config.eos_token_id]
        elif (
            self.model.config.eos_token_id is None
            and getattr(self.tokenizer, "eos_token_id", None) is not None
        ):
            eos_id = self.tokenizer.eos_token_id
            self.model.config.eos_token_id = (
                [eos_id] if isinstance(eos_id, int) else list(eos_id)
            )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate_thoughts(
        self,
        text: Union[str, List[str]],
        max_new_tokens: int = 4096,
        stream: bool = True,
        apply_chat_template: bool = True,
        device: str = "cuda",
        logits_processor: Optional[LogitsProcessorList] = None,
        torch_dtype: str = "float32",
        generation_config: Optional[GenerationConfig] = None,
        use_tokens: bool = True,
        **kwargs,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Generate multiple thoughts with dynamic adaptation.

        Args:
            text: Input text or list of texts
            max_new_tokens: Maximum number of tokens to generate
            stream: Whether to stream output
            apply_chat_template: Whether to apply chat template
            device: Device to use
            logits_processor: Logits processor
            torch_dtype: Torch data type name (e.g. ``"float32"``, ``"bfloat16"``)
            generation_config: Generation config
            use_tokens: Whether to use tokens directly or hidden states
            **kwargs: Additional arguments for generation / multi-path forward

        Returns:
            Tuple of ``(output_tokens, best_thinkers_summary)``
        """
        self.model.eval()
        self.model.to(device)

        # Initialize input processing
        if isinstance(text, str):
            text = [text]

        if not apply_chat_template:
            encoded = self.tokenizer(
                text, return_tensors="pt", padding=True, truncation=True
            )
        else:
            encoded = self.tokenizer(
                self.tokenizer.apply_chat_template(
                    text, tokenize=False, add_generation_prompt=True
                ),
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

        encoded = encoded.to(self.model.device)
        input_ids_tensor: torch.Tensor = encoded["input_ids"]
        attention_mask_tensor: Optional[torch.Tensor] = encoded.get("attention_mask")

        model_device = self.model.device
        batch_size, prompt_len = input_ids_tensor.shape

        if stream:
            print(self.tokenizer.decode(input_ids_tensor[0]), end="")

        if max_new_tokens <= 0:
            return (
                torch.empty(
                    (batch_size, 0), dtype=input_ids_tensor.dtype, device=model_device
                ),
                [],
            )

        logits_processor = (
            logits_processor if logits_processor is not None else LogitsProcessorList()
        )

        # Delegate GenerationMixin preparation to self.model so transformers 4.x & 5.x both work
        generation_config, model_kwargs = self.model._prepare_generation_config(
            generation_config, **kwargs
        )
        self.model._prepare_special_tokens(
            generation_config, attention_mask_tensor is not None, device=model_device
        )
        generation_config.min_tokens_to_keep = self.num_of_thoughts

        has_default_max_length = (
            kwargs.get("max_length") is None
            and generation_config.max_length is not None
        )
        has_default_min_length = (
            kwargs.get("min_length") is None
            and generation_config.min_length is not None
        )

        generation_config = self.model._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            has_default_min_length=has_default_min_length,
            model_input_name="input_ids",
            inputs_tensor=input_ids_tensor,
            input_ids_length=prompt_len,
        )

        prepared_logits_processor = self.model._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=prompt_len,
            encoder_input_ids=input_ids_tensor,
            prefix_allowed_tokens_fn=None,
            logits_processor=logits_processor,
            device=model_device,
            model_kwargs=model_kwargs,
            negative_prompt_ids=None,
            negative_prompt_attention_mask=None,
        )

        # Preallocate token, mask, position, thinker, and EOS buffers once (zero per-token torch.cat)
        max_total_len = prompt_len + max_new_tokens
        full_input_ids = torch.empty(
            (batch_size, max_total_len),
            dtype=input_ids_tensor.dtype,
            device=model_device,
        )
        full_input_ids[:, :prompt_len] = input_ids_tensor

        if attention_mask_tensor is not None:
            full_attention_mask = torch.ones(
                (batch_size, max_total_len),
                dtype=attention_mask_tensor.dtype,
                device=model_device,
            )
            full_attention_mask[:, :prompt_len] = attention_mask_tensor
            if self.num_of_thinkers == 1:
                full_batch_attention_mask = full_attention_mask
            else:
                full_batch_attention_mask = full_attention_mask.repeat_interleave(
                    self.num_of_thinkers, dim=0
                )
        else:
            full_batch_attention_mask = None

        # 0-indexed position buffer: [0, 1, ..., max_total_len - 1]
        pos_buffer = torch.arange(max_total_len, dtype=torch.long, device=model_device)
        thinker_ids = torch.arange(
            self.num_of_thinkers, dtype=torch.long, device=model_device
        ).repeat(batch_size)

        eos_ids = self.model.config.eos_token_id
        if eos_ids is None:
            eos_tensor = None
        elif isinstance(eos_ids, int):
            eos_tensor = torch.tensor(
                [eos_ids], dtype=full_input_ids.dtype, device=model_device
            )
        else:
            eos_tensor = (
                torch.tensor(
                    list(eos_ids), dtype=full_input_ids.dtype, device=model_device
                )
                if len(eos_ids) > 0
                else None
            )

        autocast_dtype = getattr(torch, torch_dtype)
        use_autocast = autocast_dtype != torch.float32
        single_thinker_idx = torch.zeros(1, dtype=torch.long, device=model_device)

        num_of_generated_tokens = 0
        iteration = 0
        prev_acceptance_rate: Optional[torch.Tensor] = None
        current_uncertainty = 0.5
        past_key_values = None
        best_thinkers_summary: List[torch.Tensor] = []

        while num_of_generated_tokens < max_new_tokens:
            cur_len = prompt_len + num_of_generated_tokens
            cur_input_ids = full_input_ids[:, :cur_len]

            autocast_ctx = (
                torch.autocast(dtype=autocast_dtype, device_type=model_device.type)
                if use_autocast
                else nullcontext()
            )

            with autocast_ctx, torch.inference_mode():
                # Update temperatures dynamically
                current_temperatures = dynamic_temperature_scheduling(
                    iteration,
                    self.config,
                    (
                        prev_acceptance_rate.unsqueeze(0)
                        if prev_acceptance_rate is not None
                        else None
                    ),
                )

                # Adapt acceptance threshold based on current uncertainty
                current_acceptance_threshold = (
                    self.config.acceptance_threshold
                    if iteration == 0
                    else adapt_acceptance_threshold(
                        self.config,
                        iteration,
                        current_uncertainty,
                        prev_acceptance_rate,
                    )
                )

                # Build batch inputs with 0-indexed positions and full attention mask
                if num_of_generated_tokens == 0:
                    batch_input_ids = (
                        cur_input_ids
                        if self.num_of_thinkers == 1
                        else cur_input_ids.repeat_interleave(
                            self.num_of_thinkers, dim=0
                        )
                    )
                    cache_position = pos_buffer[:prompt_len]
                    position_ids = cache_position.unsqueeze(0)
                else:
                    last_token = full_input_ids[:, cur_len - 1 : cur_len]
                    batch_input_ids = (
                        last_token
                        if self.num_of_thinkers == 1
                        else last_token.repeat_interleave(self.num_of_thinkers, dim=0)
                    )
                    cache_position = pos_buffer[cur_len - 1 : cur_len]
                    position_ids = cache_position.unsqueeze(0)

                batch_attention_mask = (
                    full_batch_attention_mask[:, :cur_len]
                    if full_batch_attention_mask is not None
                    else None
                )

                # Respect num_of_thoughts == 1 when num_of_thinkers == 1
                num_thoughts = (
                    1
                    if self.num_of_thinkers == 1
                    else max(
                        1,
                        determine_thought_length(
                            self.config, cur_len, iteration, current_uncertainty
                        ),
                    )
                )

                # Single forward pass across all thinkers
                results = self.model(
                    input_ids=batch_input_ids,
                    attention_mask=batch_attention_mask,
                    use_cache=True,
                    output_attentions=False,
                    thinker_ids=thinker_ids,
                    acceptance_threshold=current_acceptance_threshold,
                    temperatures=current_temperatures,
                    past_key_values=past_key_values,
                    num_of_thoughts=num_thoughts,
                    cache_position=cache_position,
                    position_ids=position_ids,
                    return_dict=True,
                    use_tokens=use_tokens,
                    **model_kwargs,
                )

                # Thought-step logits have exact shape [B, actual_thoughts, V];
                # index 0 is always the next-token raw logits regardless of early stopping.
                final_logits = results.logits[:, 0:1, :]

                if self.num_of_thinkers == 1:
                    best_thinkers = single_thinker_idx
                    result = final_logits[:, 0, :]
                else:
                    current_uncertainty = measure_uncertainty(final_logits)

                    loss = calculate_loss(
                        results.logits[:, :-1, :],
                        results.logits,
                        self.model.config.vocab_size,
                        self.num_of_thinkers,
                    )

                    # Use actual last-layer hidden states [B, D] for diversity scoring
                    diversity_states = getattr(results, "last_hidden_state", None)
                    best_thinkers, best_scores = select_best_thinkers(
                        self.config,
                        results.logits,
                        -loss,
                        diversity_states,
                    )

                    prev_acceptance_rate = (
                        (best_scores > self.config.acceptance_threshold).float().mean()
                    )

                    best_logits = final_logits.index_select(0, best_thinkers)
                    if best_thinkers.numel() > 1 and best_scores is not None:
                        weights = torch.softmax(best_scores, dim=0).view(-1, 1, 1)
                        result = (best_logits * weights).sum(dim=0)
                    else:
                        result = best_logits.squeeze(0)

                best_thinkers_summary.append(best_thinkers)

                # Apply logits processors in raw logit space
                result = prepared_logits_processor(cur_input_ids, result)

                # Final token selection (single softmax only when sampling)
                if generation_config.do_sample:
                    temp = (
                        generation_config.temperature
                        if generation_config.temperature is not None
                        else 1.0
                    )
                    probs = torch.nn.functional.softmax(
                        result / max(float(temp), 1e-6), dim=-1
                    )
                    next_token = torch.multinomial(probs, num_samples=1).view(-1, 1)
                else:
                    next_token = result.argmax(dim=-1, keepdim=True).view(-1, 1)

                # Cache-agnostic KV-cache selection & broadcast (supports DynamicCache & legacy tuples)
                past_key_values = select_and_broadcast_cache(
                    results.past_key_values,
                    best_thinkers,
                    self.num_of_thinkers,
                )

            # Write into preallocated buffer (zero torch.cat reallocation)
            full_input_ids[:, cur_len : cur_len + 1] = next_token
            num_of_generated_tokens += 1
            iteration += 1

            # On-device EOS check (avoid per-token .cpu().numpy() transfers)
            hit_eos = eos_tensor is not None and bool(
                torch.isin(next_token, eos_tensor).any().item()
            )

            if stream:
                print(self.tokenizer.decode(next_token[0].tolist()), end="")

            if hit_eos:
                break

        output = full_input_ids[
            :, prompt_len : prompt_len + num_of_generated_tokens
        ].clone()
        return output, best_thinkers_summary
