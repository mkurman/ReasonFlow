import torch
import torch.nn.functional as F
from typing import Tuple, Optional


def select_best_thinkers(
    config,
    outputs: torch.Tensor,
    scores: torch.Tensor,
    hidden_states: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select best thinkers using both quality and diversity metrics.

    Args:
        config: The ReasonFlowConfig object
        outputs: Output tensors from all thinkers (fallback when hidden_states is None)
        scores: Quality scores for each thinker of shape ``[num_thinkers]``
        hidden_states: Last-layer hidden states of shape ``[num_thinkers, hidden_dim]``
            (preferred over vocab-sized logits for diversity calculation)

    Returns:
        Tuple of ``(best_thinker_indices, best_scores)``
    """
    num_thinkers = outputs.shape[0]

    # Fast path for single thinker (common case optimization)
    if num_thinkers == 1:
        return torch.zeros(1, device=scores.device, dtype=torch.long), scores

    # Quality component (normalized scores)
    score_min = scores.min()
    score_max = scores.max()
    quality_scores = (scores - score_min) / (score_max - score_min + 1e-6)

    # Only calculate diversity if weight > 0
    if config.diversity_weight > 0.001:
        output_embeds = hidden_states if hidden_states is not None else outputs

        # Flatten per-thinker representation first so cosine similarity is
        # properly normalized in [-1, 1] for both 2D [B, D] and 3D [B, T, D] inputs.
        flat_embeds = output_embeds.reshape(num_thinkers, -1).float()
        normalized_embeds = F.normalize(flat_embeds, p=2, dim=-1, eps=1e-6)

        similarity_matrix = torch.mm(normalized_embeds, normalized_embeds.t())
        similarity_matrix.fill_diagonal_(0.0)

        mean_similarities = similarity_matrix.sum(dim=1) / (num_thinkers - 1)
        diversity_scores = (1.0 - mean_similarities).to(dtype=quality_scores.dtype)

        combined_scores = (
            (1.0 - config.diversity_weight) * quality_scores
            + config.diversity_weight * diversity_scores
        )
    else:
        combined_scores = quality_scores

    topk = min(config.topk_thinkers, num_thinkers)
    if topk == 1:
        best_idx = torch.argmax(combined_scores).unsqueeze(0)
        return best_idx, combined_scores[best_idx]

    best_indices = combined_scores.topk(topk, sorted=True).indices
    return best_indices, combined_scores[best_indices]
