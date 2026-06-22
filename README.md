# knowledge-distillation

A small, tested implementation of knowledge distillation in PyTorch. It covers
the classic Hinton objective: a KL divergence loss on temperature softened
logits combined with an ordinary cross entropy term on the hard labels, plus a
compact teacher and student training demo on synthetic data.

## What is in here

The core idea is that a large, well trained teacher network carries useful
information in the relative magnitudes of its output logits, not just in the
class it picks. Dividing the logits by a temperature before the softmax smooths
the distribution and exposes that signal. A smaller student is then trained to
match the teacher's softened distribution while also fitting the true labels.

The combined loss is

```
alpha * T^2 * KL(teacher_soft || student_soft) + (1 - alpha) * CE(student_logits, y)
```

The `T^2` factor on the soft term keeps its gradient magnitude comparable to
the hard term as the temperature changes, which follows the original paper.

## Layout

```
src/
  distill.py   loss functions: soft_targets, kd_loss, distillation_loss, DistillationLoss
  models.py    TeacherNet (wider) and StudentNet (narrower) MLPs
  data.py      synthetic multi class dataset built with scikit-learn
  train.py     teacher training, student distillation, and a runnable demo
tests/
  test_kd_loss.py    behaviour of the loss functions
  test_training.py   data, models, and the end to end demo
```

## Loss functions

`soft_targets(logits, temperature)` returns the temperature softened
probabilities.

`kd_loss(student_logits, teacher_logits, temperature)` returns the scaled KL
term. It is zero exactly when the student induces the same softened
distribution as the teacher. Because softmax ignores a constant shift across
the class dimension, a student whose logits differ from the teacher by a per row
constant also gives a zero loss, and the test suite checks both cases.

`distillation_loss(student_logits, teacher_logits, targets, temperature, alpha)`
blends the KL term with cross entropy. Setting `alpha=0` recovers plain cross
entropy and `alpha=1` recovers the pure distillation term.

`DistillationLoss` is an `nn.Module` wrapper that stores the temperature and
alpha for use inside a training loop.

## The demo

`src/train.py` trains the teacher with cross entropy on a synthetic
classification task, freezes it, then trains the smaller student with the
combined loss. Run it directly:

```
python -m src.train
```

It prints the teacher accuracy, the student accuracy before and after
distillation, and the first and last distillation loss values. On a typical run
the teacher reaches high accuracy on the synthetic data, the student begins near
chance, and its accuracy climbs well above its starting point while the
distillation loss falls. The exact figures move with the random seed, so the
tests assert the shape of the result (the student improves, the loss trends
down) rather than fixed numbers.

## Running the tests

The whole suite runs on CPU in a few seconds with no downloads. It uses tiny
tensors and a small in memory synthetic dataset.

```
python -m pytest tests/ -q
```

The tests cover the zero loss property when the student matches the teacher, the
shift invariance of the soft targets, temperature smoothing, the reduction of
the combined loss to its two limiting cases, differentiability, input
validation, and the end to end claim that a distilled student improves over a
few steps.

## Requirements

See `requirements.txt`. The code targets PyTorch, NumPy, and scikit-learn.
