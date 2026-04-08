"""ML model package for cipher learnability experiments."""

from .logistic import LogisticModel
from .mlp import MLPModel
from .cnn import CNNModel
from .mine import MINEEstimator

MODEL_REGISTRY = {
    'logistic': LogisticModel,
    'mlp': MLPModel,
    'cnn': CNNModel,
}

def get_model(name, input_size, output_size, **kwargs):
    """Factory function to get a model instance by name."""
    name = name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](input_size, output_size, **kwargs)
