"""Modulo de tomada de decisao e calculo do Indice de Conflito Observacional (ICO)."""
from importlib import import_module

__all__ = [
    "EPISTEMIC_DISCLAIMER",
    "ConflictEvent",
    "ICOCalculator",
    "ICOWeights",
    "export_ico_reports",
    "format_ico_markdown",
    "load_contract_c_sessions",
]


def __getattr__(name: str):
    if name in __all__:
        module = import_module(".ico", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
