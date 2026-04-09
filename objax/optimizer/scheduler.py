# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Learning rate schedulers for training deep learning models."""

__all__ = ['CosineAnnealingScheduler', 'WarmupCosineScheduler',
           'ExponentialDecay', 'StepDecay',
           'ConvexDecay', 'CyclicTriangular', 'PiecewiseConstant']

import math
from typing import List, Tuple


class CosineAnnealingScheduler:
    """Cosine annealing learning rate schedule."""

    def __init__(self, lr_max: float, lr_min: float, T_max: int):
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.T_max = T_max

    def __call__(self, step: int) -> float:
        return self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * step / self.T_max))


class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing decay."""

    def __init__(self, lr_max: float, lr_min: float, total_steps: int, warmup_steps: int):
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr_max * step / max(1, self.warmup_steps)
        decay_steps = self.total_steps - self.warmup_steps
        decay_step = step - self.warmup_steps
        cosine_decay = 0.5 * (1 + math.cos(math.pi * decay_step / max(1, decay_steps)))
        return self.lr_min + (self.lr_max - self.lr_min) * cosine_decay


class ExponentialDecay:
    """Exponential learning rate decay."""

    def __init__(self, lr_init: float, decay_rate: float, decay_steps: int):
        self.lr_init = lr_init
        self.decay_rate = decay_rate
        self.decay_steps = decay_steps

    def __call__(self, step: int) -> float:
        return self.lr_init * (self.decay_rate ** (step / self.decay_steps))


class StepDecay:
    """Step-wise learning rate decay at milestones."""

    def __init__(self, lr_init: float, decay_factor: float, milestones: List[int]):
        self.lr_init = lr_init
        self.decay_factor = decay_factor
        self.milestones = sorted(milestones)

    def __call__(self, step: int) -> float:
        lr = self.lr_init
        for m in self.milestones:
            if step >= m:
                lr *= self.decay_factor
            else:
                break
        return lr


class ConvexDecay:
    """Linear decay from lr_max to lr_min."""

    def __init__(self, lr_max: float, lr_min: float, total_steps: int):
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.total_steps = total_steps

    def __call__(self, step: int) -> float:
        t = min(step / max(1, self.total_steps), 1.0)
        return self.lr_max * (1 - t) + self.lr_min * t


class CyclicTriangular:
    """Cyclic triangular learning rate schedule."""

    def __init__(self, lr_min: float, lr_max: float, step_size: int):
        self.lr_min = lr_min
        self.lr_max = lr_max
        self.step_size = step_size

    def __call__(self, step: int) -> float:
        cycle = math.floor(1 + step / (2 * self.step_size))
        x = abs(step / self.step_size - 2 * cycle + 1)
        return self.lr_min + (self.lr_max - self.lr_min) * max(0, 1 - x)


class PiecewiseConstant:
    """Piecewise constant learning rate schedule."""

    def __init__(self, boundaries_and_scales: List[Tuple[int, float]], lr_init: float):
        self.boundaries_and_scales = sorted(boundaries_and_scales, key=lambda x: x[0])
        self.lr_init = lr_init

    def __call__(self, step: int) -> float:
        lr = self.lr_init
        for boundary, scale in self.boundaries_and_scales:
            if step >= boundary:
                lr = self.lr_init * scale
            else:
                break
        return lr
