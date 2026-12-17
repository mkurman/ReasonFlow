from typing import Any, Optional
import torch


def _gather_and_broadcast(
    tensor: torch.Tensor,
    best_thinkers: torch.Tensor,
    num_of_thinkers: int,
) -> torch.Tensor:
    """Gather selected thinker KV states, average if multiple, and broadcast across thinkers."""
    idx = best_thinkers
    if idx.device != tensor.device or idx.dtype != torch.long:
        idx = idx.to(device=tensor.device, dtype=torch.long)

    selected = tensor.index_select(0, idx)
    if idx.numel() > 1:
        selected = selected.float().mean(dim=0, keepdim=True).to(dtype=tensor.dtype)

    if num_of_thinkers == 1:
        return selected
    return selected.repeat_interleave(num_of_thinkers, dim=0)


def get_cache_seq_length(past_key_values: Optional[Any]) -> int:
    """Return the cached sequence length for HF Cache objects or legacy tuple/list caches."""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
        first_layer = past_key_values[0]
        if isinstance(first_layer, (tuple, list)) and len(first_layer) > 0:
            return int(first_layer[0].shape[-2])
    return 0


def crop_cache(past_key_values: Optional[Any], max_length: int) -> Optional[Any]:
    """Crop a KV cache back to `max_length` tokens without losing accepted prefix states.

    Passes a negative delta ``-(cur_len - max_length)`` to ``cache.crop(...)``
    which is supported across transformers 4.x, 5.12.x, and 5.20+.
    """
    if past_key_values is None:
        return None

    cur_len = get_cache_seq_length(past_key_values)
    if cur_len <= max_length:
        return past_key_values

    if hasattr(past_key_values, "crop"):
        past_key_values.crop(-(cur_len - max_length))
        return past_key_values

    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for i in range(len(past_key_values.key_cache)):
            past_key_values.key_cache[i] = past_key_values.key_cache[i][..., :max_length, :]
            past_key_values.value_cache[i] = past_key_values.value_cache[i][..., :max_length, :]
        return past_key_values

    if isinstance(past_key_values, (tuple, list)):
        return tuple(
            (layer[0][..., :max_length, :], layer[1][..., :max_length, :])
            for layer in past_key_values
        )

    return past_key_values


def select_and_broadcast_cache(
    past_key_values: Optional[Any],
    best_thinkers: torch.Tensor,
    num_of_thinkers: int,
) -> Optional[Any]:
    """Select/average best thinkers' KV cache states and broadcast to `num_of_thinkers`.

    Supports transformers 5.x `DynamicCache` (`layers` with `.keys`/`.values`),
    transformers 4.x `DynamicCache` (`key_cache`/`value_cache`), and legacy
    nested tuple/list caches.
    """
    if past_key_values is None or num_of_thinkers <= 1:
        return past_key_values

    # Transformers 5.x Cache (layers with .keys / .values)
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = _gather_and_broadcast(layer.keys, best_thinkers, num_of_thinkers)
            if getattr(layer, "values", None) is not None:
                layer.values = _gather_and_broadcast(layer.values, best_thinkers, num_of_thinkers)
        return past_key_values

    # Transformers 4.x DynamicCache (key_cache / value_cache lists)
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for i in range(len(past_key_values.key_cache)):
            past_key_values.key_cache[i] = _gather_and_broadcast(
                past_key_values.key_cache[i], best_thinkers, num_of_thinkers
            )
            past_key_values.value_cache[i] = _gather_and_broadcast(
                past_key_values.value_cache[i], best_thinkers, num_of_thinkers
            )
        return past_key_values

    # Legacy tuple/list of (k, v) per layer
    if isinstance(past_key_values, (tuple, list)):
        return tuple(
            (
                _gather_and_broadcast(layer[0], best_thinkers, num_of_thinkers),
                _gather_and_broadcast(layer[1], best_thinkers, num_of_thinkers),
            )
            for layer in past_key_values
        )

    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values).__name__}")
