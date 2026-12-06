"""Modulo de avaliacao quantitativa e benchmarks de deteccao."""
from importlib import import_module

_EXPORTS = {
    "BoundingBox": ".evaluator",
    "DetectionEvaluator": ".evaluator",
    "calculate_iou": ".evaluator",
    "load_yolo_file": ".evaluator",
    "yolo_to_xyxy": ".evaluator",
    "run_audit_only": ".benchmark_sweep",
    "run_evaluation_sweep": ".benchmark_sweep",
    "profile_inference_callables": ".benchmark_latency",
    "run_latency_benchmark": ".benchmark_latency",
    "prepare_pilot_subset": ".prepare_pilot_subset",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
