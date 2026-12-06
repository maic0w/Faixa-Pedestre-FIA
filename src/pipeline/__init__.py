"""Modulo de orquestracao ponta a ponta do pipeline (Checkpoint 4)."""
from importlib import import_module

_EXPORTS = {
    "resolve_gt_dir": ".run_checkpoint4",
    "run_checkpoint4_pipeline": ".run_checkpoint4",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
