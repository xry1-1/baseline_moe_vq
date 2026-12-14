"""Paper-mode epoch budget and cosine schedule, without a Torch dependency."""

import math
from numbers import Integral, Real


def _count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, not a boolean")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _rates(init_lr, min_lr):
    for name, value in (("init_lr", init_lr), ("min_lr", min_lr)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a finite real number, not a boolean")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 <= min_lr <= init_lr or init_lr <= 0:
        raise ValueError("rates must satisfy 0 <= min_lr <= init_lr and init_lr > 0")
    return float(init_lr), float(min_lr)


def resolve_paper_budget(args, steps_per_epoch):
    """Align both existing OR-loop thresholds to complete paper-mode epochs.

    Legacy mode returns None without validating or mutating the arguments.
    This helper changes the budget only; it does not add a training-loop break.
    """
    if not getattr(args, "paper_training", False):
        return None
    epochs = _count(args.max_epoch, "max_epoch", 1)
    batches = _count(steps_per_epoch, "steps_per_epoch", 1)
    args.max_opt_steps = epochs * batches
    return args.max_opt_steps


class PaperCosineLRScheduler:
    """Cosine LR across optimizer updates, with no extra warmup.

    Construction sets the first update's LR. Call step AFTER each optimizer
    update, passing the global number of completed batch iterations as
    cur_step, to select the next update's LR. For T > 1, indices 0 and T - 1
    consume init_lr and min_lr respectively. T = 1 keeps init_lr because the
    sole update is also the first update. Later indices clamp to the endpoint.

    The scalar state supports schedule continuity only. It does not capture
    optimizer, data-loader, random-generator, or model state for exact resume.
    """

    def __init__(self, optimizer, total_steps, init_lr, min_lr):
        self.total_steps = _count(total_steps, "total_steps", 1)
        self.init_lr, self.min_lr = _rates(init_lr, min_lr)
        self.optimizer = optimizer
        self.completed_steps = 0
        self._apply_next_lr()

    def _apply_next_lr(self):
        if self.total_steps == 1:
            lr = self.init_lr
        else:
            index = min(self.completed_steps, self.total_steps - 1)
            lr = self.min_lr + 0.5 * (self.init_lr - self.min_lr) * (
                1 + math.cos(math.pi * index / (self.total_steps - 1))
            )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self, cur_epoch, cur_step):
        """Set the next LR using completed batches; epoch does not affect it."""
        self.completed_steps = _count(cur_step, "cur_step", 0)
        self._apply_next_lr()

    def state_dict(self):
        """Return serializable schedule metadata and the completed count."""
        return {
            "total_steps": self.total_steps,
            "init_lr": self.init_lr,
            "min_lr": self.min_lr,
            "completed_steps": self.completed_steps,
        }

    def load_state_dict(self, state_dict):
        """Restore schedule continuity only when its fixed identity matches."""
        total_steps = _count(state_dict["total_steps"], "total_steps", 1)
        init_lr, min_lr = _rates(state_dict["init_lr"], state_dict["min_lr"])
        completed_steps = _count(state_dict["completed_steps"], "completed_steps", 0)
        if (total_steps, init_lr, min_lr) != (self.total_steps, self.init_lr, self.min_lr):
            raise ValueError("saved schedule identity does not match this scheduler")
        self.completed_steps = completed_steps
        self._apply_next_lr()
