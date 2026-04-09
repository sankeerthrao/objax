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

"""Evaluation metrics for classification and regression tasks."""

__all__ = ['accuracy', 'top_k_accuracy', 'precision_score', 'recall_score',
           'f1_score', 'mean_absolute_error', 'mean_squared_error',
           'root_mean_squared_error', 'r2_score']

import jax.numpy as jn
from objax.typing import JaxArray


def accuracy(predictions: JaxArray, labels: JaxArray) -> JaxArray:
    """Computes classification accuracy."""
    if predictions.ndim > 1:
        predictions = jn.argmax(predictions, axis=-1)
    return jn.mean(predictions == labels)


def top_k_accuracy(predictions: JaxArray, labels: JaxArray, k: int = 5) -> JaxArray:
    """Computes top-k classification accuracy."""
    top_k_preds = jn.argsort(predictions, axis=-1)[:, -k:]
    correct = jn.any(top_k_preds == labels[:, None], axis=-1)
    return jn.mean(correct)


def precision_score(predictions: JaxArray, labels: JaxArray, num_classes: int,
                    average: str = 'macro') -> JaxArray:
    """Computes precision score."""
    if predictions.ndim > 1:
        predictions = jn.argmax(predictions, axis=-1)
    if average == 'micro':
        return jn.mean(predictions == labels)
    precisions = []
    for c in range(num_classes):
        predicted_c = (predictions == c)
        true_c = (labels == c)
        tp = jn.sum(predicted_c & true_c).astype(jn.float32)
        fp = jn.sum(predicted_c & ~true_c).astype(jn.float32)
        precisions.append(jn.where(tp + fp > 0, tp / (tp + fp), 0.0))
    return jn.mean(jn.array(precisions))


def recall_score(predictions: JaxArray, labels: JaxArray, num_classes: int,
                 average: str = 'macro') -> JaxArray:
    """Computes recall score."""
    if predictions.ndim > 1:
        predictions = jn.argmax(predictions, axis=-1)
    if average == 'micro':
        return jn.mean(predictions == labels)
    recalls = []
    for c in range(num_classes):
        predicted_c = (predictions == c)
        true_c = (labels == c)
        tp = jn.sum(predicted_c & true_c).astype(jn.float32)
        fn = jn.sum(~predicted_c & true_c).astype(jn.float32)
        recalls.append(jn.where(tp + fn > 0, tp / (tp + fn), 0.0))
    return jn.mean(jn.array(recalls))


def f1_score(predictions: JaxArray, labels: JaxArray, num_classes: int,
             average: str = 'macro') -> JaxArray:
    """Computes F1 score."""
    p = precision_score(predictions, labels, num_classes, average)
    r = recall_score(predictions, labels, num_classes, average)
    return jn.where(p + r > 0, 2 * p * r / (p + r), 0.0)


def mean_absolute_error(predictions: JaxArray, targets: JaxArray) -> JaxArray:
    """Computes mean absolute error."""
    return jn.mean(jn.abs(predictions - targets))


def mean_squared_error(predictions: JaxArray, targets: JaxArray) -> JaxArray:
    """Computes mean squared error."""
    return jn.mean((predictions - targets) ** 2)


def root_mean_squared_error(predictions: JaxArray, targets: JaxArray) -> JaxArray:
    """Computes root mean squared error."""
    return jn.sqrt(mean_squared_error(predictions, targets))


def r2_score(predictions: JaxArray, targets: JaxArray) -> JaxArray:
    """Computes R-squared (coefficient of determination)."""
    ss_res = jn.sum((targets - predictions) ** 2)
    ss_tot = jn.sum((targets - jn.mean(targets)) ** 2)
    return 1 - ss_res / jn.maximum(ss_tot, 1e-8)
