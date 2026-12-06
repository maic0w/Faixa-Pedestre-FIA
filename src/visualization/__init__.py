"""Modulo de visualizacao e renderizacao de video anotado do PedestrianConflict-SE."""
from importlib import import_module

_EXPORTS = {
    "DetectedAgent": ".render_video",
    "draw_frame_annotations": ".render_video",
    "export_yolo_predictions": ".render_video",
    "load_ico_hud_summary": ".render_video",
    "render_annotated_video": ".render_video",
    "run_render_pipeline": ".render_video",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
