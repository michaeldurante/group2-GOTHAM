# from .data_process import *       # alredy written inside the classes, maybe import from here in the future
import importlib

# "ClassName": "python file without .py"
_LAZY_IMPORTS = {
    "TransitClass": "transit_class",
    "RandomForestDetection": "random_forest_class",
    "ConvolutionalNeuralNetwork": "cnn_class",
}

__all__ = list(_LAZY_IMPORTS.keys())

def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(f".{module_name}", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

def __dir__():
    return sorted(list(globals().keys()) + __all__)