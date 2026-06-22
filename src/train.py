"""Tiny teacher then student training demo.

The ``run_demo`` function trains a teacher on synthetic data, freezes it, then
trains a small student with the combined distillation loss. It returns the
metrics so both a command line run and the test suite can inspect them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import make_synthetic_dataset
from .distill import DistillationLoss
from .models import StudentNet, TeacherNet


@dataclass
class DemoResult:
    teacher_accuracy: float
    student_start_accuracy: float
    student_end_accuracy: float
    losses: list


def accuracy(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of correct predictions for ``model`` on ``(X, y)``."""
    model.eval()
    with torch.no_grad():
        preds = model(X).argmax(dim=-1)
        return (preds == y).float().mean().item()


def train_teacher(
    model: TeacherNet,
    X: torch.Tensor,
    y: torch.Tensor,
    epochs: int = 60,
    lr: float = 1e-2,
    seed: int = 0,
) -> TeacherNet:
    """Train the teacher with plain cross entropy."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
    return model


def distill_student(
    student: StudentNet,
    teacher: TeacherNet,
    X: torch.Tensor,
    y: torch.Tensor,
    steps: int = 60,
    lr: float = 1e-2,
    temperature: float = 4.0,
    alpha: float = 0.7,
    batch_size: int = 128,
    seed: int = 0,
) -> list:
    """Train the student against teacher soft targets plus hard labels.

    Returns the list of per step loss values so callers can confirm that the
    loss trends downward.
    """
    torch.manual_seed(seed)
    teacher.eval()
    criterion = DistillationLoss(temperature=temperature, alpha=alpha)
    opt = torch.optim.Adam(student.parameters(), lr=lr)

    loader = DataLoader(
        TensorDataset(X, y), batch_size=batch_size, shuffle=True
    )
    losses = []
    student.train()
    it = iter(loader)
    for _ in range(steps):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader)
            xb, yb = next(it)

        with torch.no_grad():
            teacher_logits = teacher(xb)

        opt.zero_grad()
        student_logits = student(xb)
        loss = criterion(student_logits, teacher_logits, yb)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def run_demo(
    steps: int = 80,
    temperature: float = 4.0,
    alpha: float = 0.7,
    seed: int = 0,
) -> DemoResult:
    """Run the full teacher then student distillation demo."""
    X, y = make_synthetic_dataset(seed=seed)
    in_features = X.shape[1]
    num_classes = int(y.max().item()) + 1

    teacher = TeacherNet(in_features, num_classes)
    teacher = train_teacher(teacher, X, y, seed=seed)
    teacher_acc = accuracy(teacher, X, y)

    torch.manual_seed(seed + 1)
    student = StudentNet(in_features, num_classes)
    start_acc = accuracy(student, X, y)

    losses = distill_student(
        student,
        teacher,
        X,
        y,
        steps=steps,
        temperature=temperature,
        alpha=alpha,
        seed=seed,
    )
    end_acc = accuracy(student, X, y)

    return DemoResult(
        teacher_accuracy=teacher_acc,
        student_start_accuracy=start_acc,
        student_end_accuracy=end_acc,
        losses=losses,
    )


def main() -> None:
    result = run_demo()
    print(f"teacher accuracy:        {result.teacher_accuracy:.3f}")
    print(f"student accuracy before: {result.student_start_accuracy:.3f}")
    print(f"student accuracy after:  {result.student_end_accuracy:.3f}")
    print(
        f"distillation loss first/last: "
        f"{result.losses[0]:.4f} -> {result.losses[-1]:.4f}"
    )


if __name__ == "__main__":
    main()
