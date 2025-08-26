"""
A loss function determines the accuracy of the predictions.
This can be used to adjust parameters.
"""

from dylnet.tensor import Tensor
import numpy as np

class Loss:
    def loss(self, predicted: Tensor, actual: Tensor) -> float:
        raise NotImplementedError()

    def grad(self, predicted: Tensor, actual: Tensor) -> Tensor:
        raise NotImplementedError()

class SquaredError(Loss):
    def loss(self, predicted: Tensor, actual: Tensor) -> float:
        return np.sum((predicted-actual) **2)

    def grad(self, predicted: Tensor, actual: Tensor) -> Tensor:
        return 2* (predicted-actual)

