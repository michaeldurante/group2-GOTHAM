import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:   # added to maintain the auto completation in vscode and colors for classes and functions
    from .forward_model_class import ForwardModel
    from .retrieval_model_class import AtmosphereRetrieval

# "ClassName": "python file without .py"
_LAZY_IMPORTS = {
    "ForwardModel": "forward_model_class",
    "AtmosphereRetrieval": "retrieval_model_class",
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