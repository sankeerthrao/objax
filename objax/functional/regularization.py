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

"""Regularization utilities for training deep learning models."""

__all__ = ['l1_regularization', 'l2_regularization', 'elastic_net_regularization',
           'orthogonal_regularization']

import jax.numpy as jn

from objax.typing import JaxArray
from objax.variable import VarCollection, TrainVar


def l1_regularization(vc: VarCollection, scale: float = 1e-4) -> JaxArray:
    """Computes L1 regularization loss over trainable variables."""
    total = jn.array(0.0)
    for v in vc:
        if isinstance(v, TrainVar):
            total = total + jn.sum(jn.abs(v.value))
    return scale * total


def l2_regularization(vc: VarCollection, scale: float = 1e-4) -> JaxArray:
    """Computes L2 regularization loss over trainable variables."""
    total = jn.array(0.0)
    for v in vc:
        if isinstance(v, TrainVar):
            total = total + jn.sum(v.value ** 2)
    return 0.5 * scale * total


def elastic_net_regularization(vc: VarCollection, l1_scale: float = 1e-4,
                               l2_scale: float = 1e-4) -> JaxArray:
    """Computes Elastic Net regularization (L1 + L2)."""
    return l1_regularization(vc, l1_scale) + l2_regularization(vc, l2_scale)


def orthogonal_regularization(vc: VarCollection, scale: float = 1e-4) -> JaxArray:
    """Computes orthogonal regularization over 2D+ trainable variables.

    Reference: https://arxiv.org/abs/1809.11096
    """
    total = jn.array(0.0)
    for v in vc:
        if isinstance(v, TrainVar) and v.value.ndim >= 2:
            w = v.value.reshape(v.value.shape[0], -1)
            wtwmi = jn.matmul(w, w.T) - jn.eye(w.shape[0])
            total = total + jn.sum(wtwmi ** 2)
    return scale * total
