"""Modulo de avaliacao quantitativa de deteccao e rastreamento."""
from importlib import import_module

__all__ = [
    "BoundingBox",
    "DetectionEvaluator",
    "calculate_iou",
    "load_yolo_file",
    "yolo_to_xyxy",
]


def __getattr__(name: str):
    if name in __all__:
        module = import_module(".evaluator", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
