import torch

from src.data import make_synthetic_dataset
from src.distill import kd_loss
from src.models import StudentNet, TeacherNet
from src.train import accuracy, distill_student, run_demo, train_teacher


def test_synthetic_dataset_shapes():
    X, y = make_synthetic_dataset(n_samples=100, n_features=12, n_classes=3, seed=0)
    assert X.shape == (100, 12)
    assert y.shape == (100,)
    assert X.dtype == torch.float32
    assert y.dtype == torch.int64
    assert int(y.min()) >= 0 and int(y.max()) <= 2


def test_models_output_shapes():
    X, _ = make_synthetic_dataset(n_samples=10, n_features=8, n_classes=5, seed=1)
    teacher = TeacherNet(8, 5)
    student = StudentNet(8, 5)
    assert teacher(X).shape == (10, 5)
    assert student(X).shape == (10, 5)
    # Student should genuinely be the smaller model.
    t_params = sum(p.numel() for p in teacher.parameters())
    s_params = sum(p.numel() for p in student.parameters())
    assert s_params < t_params


def test_distilled_student_improves_over_steps():
    # The student starts essentially at chance and should improve after a few
    # distillation steps on the synthetic task.
    result = run_demo(steps=80, seed=0)
    assert result.student_end_accuracy > result.student_start_accuracy + 0.1
    # Teacher should be a competent reference on this learnable task.
    assert result.teacher_accuracy > 0.7


def test_distillation_loss_trends_down():
    X, y = make_synthetic_dataset(seed=0)
    in_features = X.shape[1]
    num_classes = int(y.max()) + 1

    teacher = train_teacher(TeacherNet(in_features, num_classes), X, y, seed=0)
    torch.manual_seed(2)
    student = StudentNet(in_features, num_classes)
    losses = distill_student(student, teacher, X, y, steps=120, seed=0)

    # Average of the last few steps should be clearly below the first steps.
    early = sum(losses[:10]) / 10
    late = sum(losses[-10:]) / 10
    assert late < early


def test_student_moves_toward_teacher_predictions():
    # After distillation the student agreement with the teacher's hard
    # predictions should rise compared to the untrained student.
    X, y = make_synthetic_dataset(seed=3)
    in_features = X.shape[1]
    num_classes = int(y.max()) + 1
    teacher = train_teacher(TeacherNet(in_features, num_classes), X, y, seed=3)

    torch.manual_seed(4)
    student = StudentNet(in_features, num_classes)

    with torch.no_grad():
        teacher_preds = teacher(X).argmax(-1)
        before = (student(X).argmax(-1) == teacher_preds).float().mean().item()

    distill_student(student, teacher, X, y, steps=120, seed=3)

    with torch.no_grad():
        after = (student(X).argmax(-1) == teacher_preds).float().mean().item()

    assert after > before


def test_kd_term_zero_against_self_distillation_logits():
    # Sanity tie in to the loss property using real model outputs: a network
    # distilled against its own frozen logits has a zero KD term at step zero.
    X, _ = make_synthetic_dataset(n_samples=32, seed=5)
    net = StudentNet(X.shape[1], 4)
    with torch.no_grad():
        logits = net(X)
    loss = kd_loss(logits, logits.clone(), temperature=4.0)
    assert abs(loss.item()) < 1e-6


def test_accuracy_bounds():
    X, y = make_synthetic_dataset(n_samples=50, seed=6)
    model = StudentNet(X.shape[1], int(y.max()) + 1)
    acc = accuracy(model, X, y)
    assert 0.0 <= acc <= 1.0
