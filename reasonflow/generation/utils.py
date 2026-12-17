import torch
import torch.nn as nn
from typing import List, Sequence, Union


def calculate_loss(
    hidden_states: torch.Tensor,
    logits: torch.Tensor,
    vocab_size: int,
    num_thinkers: int,
) -> torch.Tensor:
    """Calculate per-thinker self-consistency loss from raw thought-step logits.

    When multiple thought steps are present (`logits.shape[1] >= 2`), computes
    the cross-entropy between step ``t`` logits (`hidden_states`, i.e.,
    ``logits[:, :-1, :]``) and the predicted next-step tokens
    ``logits[:, 1:, :].argmax(dim=-1)``.

    When only a single thought step is present (`logits.shape[1] == 1`),
    computes each thinker's negative log-probability on its own top token.

    Args:
        hidden_states: Predictor raw logits ``logits[:, :-1, :]``
        logits: Full thought-step raw logits ``[num_thinkers, actual_thoughts, vocab_size]``
        vocab_size: Size of vocabulary
        num_thinkers: Number of thinkers

    Returns:
        Loss tensor of shape ``[num_thinkers]``
    """
    loss_fct = nn.CrossEntropyLoss(reduction="none")
    if logits.shape[1] <= 1 or hidden_states.shape[1] == 0:
        step_logits = logits[:, 0, :].reshape(-1, vocab_size)
        targets = step_logits.argmax(dim=-1)
        return loss_fct(step_logits, targets).view(num_thinkers)

    pred_logits = hidden_states.reshape(-1, vocab_size)
    targets = logits[:, 1:, :].argmax(dim=-1).reshape(-1)
    return loss_fct(pred_logits, targets).view(num_thinkers, -1).sum(dim=-1)


def truncate_output_to_eos(output, eos_token_ids: Union[int, Sequence[int]]):
    """Truncate output at the first EOS token (inclusive)."""
    eos_list = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
    if not eos_list:
        return output

    if isinstance(output, torch.Tensor):
        eos_tensor = torch.tensor(eos_list, device=output.device, dtype=output.dtype)
        matches = torch.isin(output, eos_tensor)
        if matches.any():
            first_idx = int(matches.reshape(-1).nonzero(as_tuple=False)[0].item())
            return output[:, : first_idx + 1]
        return output

    eos_set = set(eos_list)
    for i, output_token in enumerate(output.flatten()):
        if int(output_token) in eos_set:
            return output[:, : i + 1]
    return output


def has_eos(output, eos_token_ids: Union[int, Sequence[int]]) -> bool:
    """Check if output contains an EOS token."""
    eos_list = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
    if not eos_list:
        return False

    if isinstance(output, torch.Tensor):
        eos_tensor = torch.tensor(eos_list, device=output.device, dtype=output.dtype)
        return bool(torch.isin(output, eos_tensor).any().item())

    flat_output = output.flatten()
    for token_id in eos_list:
        if token_id in flat_output:
            return True
    return False
