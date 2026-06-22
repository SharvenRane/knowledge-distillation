import math

import pytest
import torch

from src.distill import (
    DistillationLoss,
    distillation_loss,
    kd_loss,
    soft_targets,
)


def test_kd_loss_zero_when_student_matches_teacher():
    # Identical logits induce identical softmax distributions, so the KL term
    # must be zero (up to floating point noise).
    torch.manual_seed(0)
    logits = torch.randn(8, 5)
    loss = kd_loss(logits, logits.clone(), temperature=3.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_kd_loss_zero_for_shifted_logits():
    # Softmax is invariant to a constant shift along the class dimension, so a
    # student whose logits differ from the teacher by a per row constant still
    # matches the distribution and yields zero KL.
    torch.manual_seed(1)
    teacher = torch.randn(6, 4)
    shift = torch.randn(6, 1)
    student = teacher + shift
    loss = kd_loss(student, teacher, temperature=2.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)


def test_kd_loss_positive_when_mismatched():
    torch.manual_seed(2)
    teacher = torch.randn(8, 5)
    student = torch.randn(8, 5)
    loss = kd_loss(student, teacher, temperature=4.0)
    assert loss.item() > 0.0


def test_kd_loss_minimized_at_match():
    # The matched case should give a strictly lower loss than a perturbed one.
    torch.manual_seed(3)
    teacher = torch.randn(8, 5)
    matched = kd_loss(teacher.clone(), teacher, temperature=4.0)
    perturbed = kd_loss(teacher + 0.5 * torch.randn_like(teacher), teacher, 4.0)
    assert matched.item() < perturbed.item()


def test_kd_loss_temperature_squared_scaling():
    # At fixed distributions the loss scales with T**2 times the KL of the
    # softened distributions. We verify the explicit T**2 prefactor by checking
    # that the raw kl_div recovered from the loss is independent of an extra
    # constant factor we apply.
    torch.manual_seed(4)
    teacher = torch.randn(4, 3)
    student = torch.randn(4, 3)
    t = 5.0
    loss = kd_loss(student, teacher, temperature=t)
    log_p = torch.log_softmax(student / t, dim=-1)
    q = torch.softmax(teacher / t, dim=-1)
    raw_kl = torch.nn.functional.kl_div(log_p, q, reduction="batchmean")
    assert loss.item() == pytest.approx((t ** 2) * raw_kl.item(), rel=1e-5)


def test_soft_targets_sum_to_one_and_smooth():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    cold = soft_targets(logits, temperature=1.0)
    hot = soft_targets(logits, temperature=10.0)
    assert cold.sum().item() == pytest.approx(1.0, abs=1e-6)
    assert hot.sum().item() == pytest.approx(1.0, abs=1e-6)
    # Higher temperature flattens the distribution: the max probability drops
    # and the min probability rises toward uniform.
    assert hot.max().item() < cold.max().item()
    assert hot.min().item() > cold.min().item()


def test_distillation_loss_reduces_to_ce_when_alpha_zero():
    torch.manual_seed(5)
    student = torch.randn(7, 4)
    teacher = torch.randn(7, 4)
    targets = torch.randint(0, 4, (7,))
    combined = distillation_loss(student, teacher, targets, alpha=0.0)
    ce = torch.nn.functional.cross_entropy(student, targets)
    assert combined.item() == pytest.approx(ce.item(), rel=1e-6)


def test_distillation_loss_reduces_to_kd_when_alpha_one():
    torch.manual_seed(6)
    student = torch.randn(7, 4)
    teacher = torch.randn(7, 4)
    targets = torch.randint(0, 4, (7,))
    combined = distillation_loss(
        student, teacher, targets, alpha=1.0, temperature=3.0
    )
    only_kd = kd_loss(student, teacher, temperature=3.0)
    assert combined.item() == pytest.approx(only_kd.item(), rel=1e-6)


def test_distillation_loss_blends_terms():
    torch.manual_seed(7)
    student = torch.randn(7, 4)
    teacher = torch.randn(7, 4)
    targets = torch.randint(0, 4, (7,))
    t, a = 3.0, 0.3
    combined = distillation_loss(
        student, teacher, targets, temperature=t, alpha=a
    )
    soft = kd_loss(student, teacher, temperature=t)
    hard = torch.nn.functional.cross_entropy(student, targets)
    expected = a * soft.item() + (1 - a) * hard.item()
    assert combined.item() == pytest.approx(expected, rel=1e-6)


def test_module_matches_functional():
    torch.manual_seed(8)
    student = torch.randn(5, 3)
    teacher = torch.randn(5, 3)
    targets = torch.randint(0, 3, (5,))
    mod = DistillationLoss(temperature=2.5, alpha=0.6)
    out = mod(student, teacher, targets)
    ref = distillation_loss(
        student, teacher, targets, temperature=2.5, alpha=0.6
    )
    assert out.item() == pytest.approx(ref.item(), rel=1e-6)


def test_kd_loss_is_differentiable():
    student = torch.randn(4, 3, requires_grad=True)
    teacher = torch.randn(4, 3)
    loss = kd_loss(student, teacher, temperature=2.0)
    loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()


def test_invalid_temperature_raises():
    with pytest.raises(ValueError):
        kd_loss(torch.randn(2, 2), torch.randn(2, 2), temperature=0.0)
    with pytest.raises(ValueError):
        soft_targets(torch.randn(2, 2), temperature=-1.0)


def test_invalid_alpha_raises():
    with pytest.raises(ValueError):
        distillation_loss(
            torch.randn(2, 2), torch.randn(2, 2), torch.tensor([0, 1]), alpha=1.5
        )


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        kd_loss(torch.randn(2, 3), torch.randn(2, 4), temperature=1.0)
