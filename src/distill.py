"""Knowledge distillation losses.

The classic Hinton distillation objective combines two terms:

1. A soft target term: KL divergence between the temperature softened
   probability distributions of the student and the teacher. The logits of
   both networks are divided by a temperature ``T`` before the softmax, which
   smooths the distributions and exposes the "dark knowledge" carried by the
   relative magnitudes of the wrong class logits.

2. A hard target term: ordinary cross entropy between the student logits and
   the ground truth labels.

The two terms are blended with a weight ``alpha``. Following Hinton et al. the
soft term is multiplied by ``T**2`` so that its gradient magnitude stays
comparable to the hard term as the temperature changes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_targets(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return temperature softened probabilities for a batch of logits.

    Args:
        logits: Tensor of shape ``(batch, num_classes)``.
        temperature: Softmax temperature ``T``. Must be strictly positive.

    Returns:
        Probabilities of shape ``(batch, num_classes)`` that sum to one along
        the last dimension.
    """
    if temperature <= 0:
        raise ValueError("temperature must be strictly positive")
    return F.softmax(logits / temperature, dim=-1)


def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """KL divergence distillation loss on temperature softened logits.

    Computes ``T**2 * KL(teacher || student)`` where both distributions are
    formed from logits divided by ``temperature``. The ``T**2`` factor keeps
    the gradient scale stable across temperatures.

    This term is zero, and minimal, exactly when the student logits induce the
    same softmax distribution as the teacher logits at the given temperature.

    Args:
        student_logits: Tensor of shape ``(batch, num_classes)``.
        teacher_logits: Tensor of shape ``(batch, num_classes)``.
        temperature: Softmax temperature ``T``.

    Returns:
        A scalar tensor.
    """
    if temperature <= 0:
        raise ValueError("temperature must be strictly positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher logits must have the same shape, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )

    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)

    # batchmean divides by the batch size so the result is a per sample mean
    # of the per row KL divergence.
    kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    return (temperature ** 2) * kl


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Combined distillation loss: soft KL term plus hard label cross entropy.

    The returned value is::

        alpha * kd_loss(student, teacher, T) + (1 - alpha) * CE(student, y)

    Args:
        student_logits: Tensor of shape ``(batch, num_classes)``.
        teacher_logits: Tensor of shape ``(batch, num_classes)``.
        targets: Integer class labels of shape ``(batch,)``.
        temperature: Softmax temperature ``T``.
        alpha: Weight on the soft target term in ``[0, 1]``. With ``alpha=0``
            the loss reduces to plain cross entropy, with ``alpha=1`` it is the
            pure distillation term.

    Returns:
        A scalar tensor.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")

    soft = kd_loss(student_logits, teacher_logits, temperature)
    hard = F.cross_entropy(student_logits, targets)
    return alpha * soft + (1.0 - alpha) * hard


class DistillationLoss(nn.Module):
    """Module wrapper around :func:`distillation_loss`.

    Storing the temperature and alpha as attributes makes the loss convenient
    to drop into a training loop alongside other ``nn.Module`` objects.
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.5) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be strictly positive")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        self.temperature = float(temperature)
        self.alpha = float(alpha)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return distillation_loss(
            student_logits,
            teacher_logits,
            targets,
            temperature=self.temperature,
            alpha=self.alpha,
        )
