from typing import List

from torch.optim import Optimizer


class PolynomialLRDecay:
    """
    Iteration-based polynomial LR decay.
    lr = base_lr * (1 - iter / max_iter) ** power
    """

    def __init__(self, optimizer: Optimizer, max_iters: int, power: float = 0.9, min_lr: float = 0.0):
        self.optimizer = optimizer
        self.max_iters = max_iters
        self.power = power
        self.min_lr = min_lr
        self.base_lrs: List[float] = [group["lr"] for group in optimizer.param_groups]
        self.last_iter = 0

    def get_lr(self, current_iter: int) -> List[float]:
        clipped_iter = min(max(current_iter, 0), self.max_iters)
        factor = (1 - clipped_iter / max(1, self.max_iters)) ** self.power
        return [max(self.min_lr, base_lr * factor) for base_lr in self.base_lrs]

    def step(self, current_iter: int) -> None:
        self.last_iter = current_iter
        lrs = self.get_lr(current_iter)
        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group["lr"] = lr


__all__ = ["PolynomialLRDecay"]
