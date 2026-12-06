"""Modulo de tomada de decisao e calculo do Indice de Conflito Observacional (ICO)."""
from importlib import import_module

_EXPORTS = {
    "EPISTEMIC_DISCLAIMER": ".ico",
    "ConflictEvent": ".ico",
    "ICOCalculator": ".ico",
    "ICOWeights": ".ico",
    "export_ico_reports": ".ico",
    "format_ico_markdown": ".ico",
    "load_contract_c_sessions": ".ico",
    "export_benchmark_ico_reports": ".benchmark_ico",
    "run_ico_benchmark": ".benchmark_ico",
    "validate_contract_c_input": ".benchmark_ico",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
