"""
Neural nets are made of layers where each layer passes its input forward
and propagates gradients backwards. For example,

input -> Linear -> Activation Layer -> Linear -> output
"""
from typing import Dict, Callable
from dylnet.tensor import Tensor
import numpy as np

class Layer:
    def __init__(self) -> None:
        self.params: Dict[str, Tensor] = {}
        self.grads: Dict[str, Tensor] = {}

    def forward(self, inputs: Tensor) -> Tensor:
        """
        Produces output to corresponding input
        """
        raise NotImplementedError()

    def backward(self, gradient: Tensor) -> Tensor:
        """
        Backpropagates gradients through the layer
        """
        raise NotImplementedError()

class Linear(Layer):
    """
    Linear layer computes output = inputs matrix mutliplied by some weights and a biased term
    """

    def __init__(self, input_size: int, output_size: int) -> None:
        # inputs will be (batch size, input size)
        # outputs will be (batch size, output size)
        super().__init__() # this initializes the dict declared above for params
        self.params["w"] = np.random.randn(input_size, output_size)
        self.params["b"] = np.zeros(output_size)

    def forward(self, inputs: Tensor) -> Tensor:
        """
        outputs = inputs @ w + b
        """
        self.inputs = inputs
        return inputs @ self.params["w"] + self.params["b"]

    def backward(self, gradient: Tensor) -> Tensor:
        """
        if x = a * b + c then for y = f(x)
        dy/da = f'(x) * b
        dy/db = f'(x) * a
        dy/db = f'(x)

        if x = a @ b + c then for y = f(x)
        dy/da = f'(x) @ b.T
        dy/db = a.T @ f'(x)
        dy/db = f'(x)
        """

        self.grads["b"] = np.sum(gradient, axis=0)

        """
        Notice here we are summing instead of averaging.
        
        Summing makes the size of the gradient scale with the batch size. 
        To keep updates consistent, we then need to divide the learning rate by the
        batch size (or be aware it scales).

        Averaging makes the gradient scale independent of 
        batch size. This is easier for stable training since  learning rate 
        doesn’t have to be adjusted when you change batch size.
        """
        self.grads["w"] = self.inputs.T @ gradient
        return gradient @ self.params["w"].T

F = Callable[[Tensor], Tensor]

class Activation(Layer):
    """
    This Activation layer is a subclass of Layer.

    It applies a function elementwise to its inputs
    """
    def __init__(self, f: F, f_prime: F) -> None:
        """
        This function creates an activation layer from the F type that
        takes a tensor and returns a tensor.
        """
        super().__init__()
        self.f = f
        self.f_prime = f_prime

    def forward(self, inputs: Tensor) -> Tensor:
        self.inputs = inputs
        return self.f(inputs)

    def backward(self, gradient: Tensor) -> Tensor:
        """
        if y = f(x) and x = g(z)
        then dy/dz = f'(x) * g'(z)

        f = the function this layer applies (e.g. activation function like sigmoid, ReLU, tanh).
        g = the “previous” function/layer in the chain.
        gradient = represents 𝑔′(𝑧) i.e. the derivative passed down from later in the network.
        self.f_prime(self.inputs) = evaluates f′(x), i.e. the derivative of this layer’s
        function wrt its input.

        """
        return self.f_prime(self.inputs) * gradient


def tanh(x: Tensor) -> Tensor:
    return np.tanh(x)

def tanh_prime(x: Tensor) -> Tensor:
    y = tanh(x)
    return 1- y ** 2

class Tanh(Activation):
    def __init__(self):
        super().__init__(tanh, tanh_prime)