"""DeepWaterMap package.

The TensorFlow model is loaded lazily so utility modules can be imported
without requiring TensorFlow to be installed.
"""

__version__ = "0.1.0"

__all__ = ["model"]


def __getattr__(name):
    if name == "model":  # pragma: no cover - imports the optional TensorFlow stack.
        from deepwatermap.model import model

        return model
    raise AttributeError(f"module 'deepwatermap' has no attribute {name!r}")
