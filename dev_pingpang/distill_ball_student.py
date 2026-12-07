"""NA34: Multi-teacher heatmap knowledge distillation -> single 768x432 fast student."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def distill_heatmap_loss(
    student_logits: torch.Tensor,
    teacher_soft_probs: torch.Tensor,
    gt_heatmaps: torch.Tensor | None = None,
    alpha_soft: float = 0.7,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Combine multi-teacher soft heatmap MSE/KL distillation with optional GT hard loss."""
    s_prob = torch.sigmoid(student_logits / temperature)
    t_prob = torch.clamp(teacher_soft_probs, 1e-6, 1.0 - 1e-6)
    # Spatial MSE weighted more heavily on peak regions
    peak_weight = 1.0 + 10.0 * t_prob
    soft_loss = (peak_weight * (s_prob - t_prob) ** 2).mean() * (temperature ** 2)

    if gt_heatmaps is None:
        return soft_loss

    pos_w = torch.tensor([12.0], device=student_logits.device)
    hard_loss = F.binary_cross_entropy_with_logits(student_logits, gt_heatmaps, pos_weight=pos_w)
    return alpha_soft * soft_loss + (1.0 - alpha_soft) * hard_loss


def blend_teacher_probs(
    teacher_probs_list: list[torch.Tensor],
    weights: list[float] | None = None,
) -> torch.Tensor:
    """Resize and blend heterogeneous teacher probability heatmaps to target student resolution."""
    assert teacher_probs_list, "At least one teacher probability map is required"
    if weights is None:
        weights = [1.0] * len(teacher_probs_list)
    target_hw = max((t.shape[-2:] for t in teacher_probs_list), key=lambda s: s[0] * s[1])
    total_w = float(sum(weights))
    out = torch.zeros(
        (teacher_probs_list[0].shape[0], teacher_probs_list[0].shape[1], target_hw[0], target_hw[1]),
        dtype=teacher_probs_list[0].dtype,
        device=teacher_probs_list[0].device,
    )
    for prob, w in zip(teacher_probs_list, weights):
        if prob.shape[-2:] != target_hw:
            prob = F.interpolate(prob, size=target_hw, mode="bilinear", align_corners=False)
        out = out + (float(w) / max(1e-9, total_w)) * prob
    return out
