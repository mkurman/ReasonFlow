import torch
from typing import Optional, Union


def measure_uncertainty(logits: torch.Tensor, top_k: int = 5) -> float:
    """Measure model uncertainty based on raw logits distribution.

    Uses the exact identity ``p_0 / p_1 = exp(l_0 - l_1)`` in logit space,
    avoiding a full-vocabulary softmax.

    Args:
        logits: Raw logits tensor from the model of shape ``[..., vocab_size]``
        top_k: Kept for API compatibility

    Returns:
        Uncertainty score in ``[0.0, 1.0]``; higher means more uncertain
    """
    vocab_size = logits.size(-1)
    if vocab_size < 2:
        return 0.0

    top_logits = torch.topk(logits.float(), k=2, dim=-1, largest=True, sorted=True).values
    logit_diff = (top_logits[..., 0] - top_logits[..., 1]).clamp(max=20.0)
    prob_ratio = torch.exp(logit_diff)

    certainty = torch.clamp(prob_ratio / 3.0, 0.0, 1.0).mean().item()
    return 1.0 - certainty


def adapt_acceptance_threshold(
    config,
    iteration: int,
    uncertainty: float,
    prev_acceptance_rate: Optional[Union[float, torch.Tensor]] = None,
) -> float:
    """Adapt the acceptance threshold based on context.

    Args:
        config: The ReasonFlowConfig object
        iteration: Current iteration number
        uncertainty: Uncertainty score (0.0-1.0)
        prev_acceptance_rate: Previous acceptance rate, if available

    Returns:
        Adjusted acceptance threshold
    """
    base_threshold = config.acceptance_threshold

    # Early iterations: be more lenient
    if iteration < 3:
        return max(
            config.min_acceptance_threshold,
            base_threshold * 0.8,
        )

    # High uncertainty: lower threshold
    if uncertainty > config.uncertainty_threshold:
        return max(
            config.min_acceptance_threshold,
            base_threshold * 0.85,
        )

    # Low uncertainty: can be more selective
    if uncertainty < 0.3:
        return min(
            config.max_acceptance_threshold,
            base_threshold * 1.2,
        )

    # If previous acceptance rate is very low, reduce threshold
    if prev_acceptance_rate is not None:
        rate_val = (
            prev_acceptance_rate.item()
            if isinstance(prev_acceptance_rate, torch.Tensor)
            else float(prev_acceptance_rate)
        )
        if rate_val < 0.2:
            return max(
                config.min_acceptance_threshold,
                base_threshold * 0.9,
            )

    return base_threshold
