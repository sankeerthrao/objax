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

"""AdamW optimizer with decoupled weight decay regularization."""

__all__ = ['AdamW']

from typing import List

from jax import numpy as jn

from objax import functional
from objax.module import Module, ModuleList
from objax.typing import JaxArray
from objax.util import class_name
from objax.variable import TrainRef, StateVar, TrainVar, VarCollection


class AdamW(Module):
    """AdamW optimizer with decoupled weight decay.

    Implements the algorithm from `Decoupled Weight Decay Regularization
    <https://arxiv.org/abs/1711.05101>`_.
    """

    def __init__(self, vc: VarCollection, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8, weight_decay: float = 0.01):
        """Creates an AdamW optimizer instance.

        Args:
            vc: collection of variables to optimize.
            beta1: exponential decay rate for the first moment estimates.
            beta2: exponential decay rate for the second moment estimates.
            eps: small value used for numerical stability.
            weight_decay: decoupled weight decay coefficient.
        """
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.step = StateVar(jn.array(0, dtype=jn.uint32))
        self.train_vars = ModuleList(TrainRef(x) for x in vc)
        self.m = ModuleList(StateVar(jn.zeros_like(x.value)) for x in vc)
        self.v = ModuleList(StateVar(jn.zeros_like(x.value)) for x in vc)

    def __call__(self, lr: float, grads: List[JaxArray]):
        """Perform one optimization step.

        Args:
            lr: learning rate for the current step.
            grads: list of gradients for each variable.
        """
        assert len(grads) == len(self.train_vars), \
            f'Expected {len(self.train_vars)} gradients, got {len(grads)}.'
        self.step.value += 1
        step = self.step.value
        bc1 = 1 - self.beta1 ** step
        bc2 = 1 - self.beta2 ** step
        for g, p, m, v in zip(grads, self.train_vars, self.m, self.v):
            m.value = self.beta1 * m.value + (1 - self.beta1) * g
            v.value = self.beta2 * v.value + (1 - self.beta2) * g ** 2
            m_hat = m.value / bc1
            v_hat = v.value / bc2
            p.value -= lr * (m_hat * functional.rsqrt(v_hat + self.eps) + self.weight_decay * p.value)

    def __repr__(self):
        return (f'{class_name(self)}(beta1={self.beta1}, beta2={self.beta2}, '
                f'eps={self.eps}, weight_decay={self.weight_decay})')
