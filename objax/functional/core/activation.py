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

__all__ = ['celu', 'elu', 'gelu', 'glu', 'leaky_relu', 'log_sigmoid', 'log_softmax', 'logsumexp',
           'mish', 'relu', 'relu6', 'selu', 'sigmoid', 'silu', 'softmax', 'softplus', 'swish', 'tanh']

import jax.nn
import jax.numpy as jn
import jax.scipy.special
from jax import lax

from objax.typing import JaxArray

celu = jax.nn.celu
elu = jax.nn.elu
gelu = jax.nn.gelu
leaky_relu = jax.nn.leaky_relu
log_sigmoid = jax.nn.log_sigmoid
log_softmax = jax.nn.log_softmax
logsumexp = jax.scipy.special.logsumexp
selu = jax.nn.selu
sigmoid = jax.nn.sigmoid
silu = jax.nn.silu
softmax = jax.nn.softmax
softplus = jax.nn.softplus
tanh = lax.tanh
swish = jax.nn.swish
relu6 = jax.nn.relu6


# Have to redefine relu since jax.nn.relu isn't pickable.
def relu(x: JaxArray) -> JaxArray:
    """Rectified linear unit activation function.

    Args:
        x: input tensor.

    Returns:
        tensor with the element-wise output relu(x) = max(x, 0).
    """
    return jax.nn.relu(x)


def mish(x: JaxArray) -> JaxArray:
    """Mish activation function: x * tanh(softplus(x)).

    Reference: https://arxiv.org/abs/1908.08681

    Args:
        x: input tensor.

    Returns:
        tensor with the element-wise output mish(x) = x * tanh(softplus(x)).
    """
    return x * jn.tanh(jax.nn.softplus(x))


def glu(x: JaxArray, axis: int = -1) -> JaxArray:
    """Gated Linear Unit activation function.

    Splits the input in half along the given axis, applies sigmoid to the second half,
    and multiplies element-wise: GLU(a, b) = a * sigmoid(b).
    Reference: https://arxiv.org/abs/1612.08083

    Args:
        x: input tensor. Size along `axis` must be even.
        axis: the axis along which to split the input.

    Returns:
        tensor with size along `axis` halved.
    """
    a, b = jn.split(x, 2, axis=axis)
    return a * jax.nn.sigmoid(b)
