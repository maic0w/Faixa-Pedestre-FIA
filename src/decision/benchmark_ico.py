"""Benchmark de Decisao e Estabilidade de Ranking do Indice de Conflito Observacional (ICO).

Valida o arquivo de entrada contra o schema oficial do Contrato C, computa a matriz
de indicadores por sessao (R_PET, E_norm, D_faixa, ICO_0_100 e criticidade), executa
analise de sensibilidade de pesos sob perturbacoes configuraveis e exporta relatorios
em reports/evaluation/benchmark_ico.md e .csv mantendo o enquadramento epistemico.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import jsonschema

from contracts.validator import load_schema, validate_contract_c
from .ico import EPISTEMIC_DISCLAIMER, ICOCalculator

DEFAULT_PERTURBATIONS: Tuple[float, ...] = (-0.20, -0.10, 0.10, 0.20)


def _fmt_val(value: Optional[float], decimals: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def validate_contract_c_input(json_path: Path) -> Dict[str, Any]:
    """Valida JSON do Contrato C (sessao unica ou multi-sessao) contra o schema oficial."""
    if not json_path.exists():
        raise FileNotFoundError(f"Arquivo do Contrato C nao encontrado: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    schema = load_schema("contract_c_event.json")

    def _validate_single_session(session_obj: Dict[str, Any]) -> None:
        if not isinstance(session_obj, dict):
            raise jsonschema.ValidationError("Cada sessao do Contrato C deve ser um objeto JSON.")
        if "summary" in session_obj:
            validate_contract_c(session_obj)
            return
        # Validacao de sessao com Nivel 1 (video_id + events) antes da agregacao do ICO
        if not isinstance(session_obj.get("video_id"), str) or not session_obj["video_id"].strip():
            raise jsonschema.ValidationError("Campo obrigatorio 'video_id' ausente ou invalido.")
        if "events" not in session_obj:
            raise jsonschema.ValidationError("Campo obrigatorio 'events' ausente na sessao.")
        jsonschema.validate(instance=session_obj["events"], schema=schema["properties"]["events"])

    if isinstance(data, dict) and "sessions" in data:
        sessions = data["sessions"]
        if not isinstance(sessions, list) or len(sessions) == 0:
            raise jsonschema.ValidationError("Campo 'sessions' deve ser uma lista nao-vazia.")
        for session in sessions:
            _validate_single_session(session)
    elif isinstance(data, dict) and "video_id" in data:
        _validate_single_session(data)
    elif isinstance(data, list) and len(data) > 0:
        for session in data:
            _validate_single_session(session)
    else:
        raise jsonschema.ValidationError("Estrutura JSON invalida para o Contrato C.")

    return {"schema_valid": True, "path": str(json_path)}


def run_ico_benchmark(
    contract_c_path: Path,
    perturbations: Sequence[float] = DEFAULT_PERTURBATIONS,
) -> Dict[str, Any]:
    """Valida o Contrato C, computa os escores ICO por sessao e testa estabilidade do ranking."""
    validation_info = validate_contract_c_input(contract_c_path)

    calc = ICOCalculator()
    summaries = calc.evaluate_contract_c(contract_c_path)
    sensitivity = calc.sensitivity_analysis_sessions(summaries, variations=tuple(perturbations))

    rank_map = {vid: idx + 1 for idx, vid in enumerate(sensitivity["base_ranking"])}
    for summary in summaries:
        summary["base_rank"] = rank_map.get(summary["video_id"])

    return {
        "contract_c_path": str(contract_c_path),
        "schema_valid": validation_info["schema_valid"],
        "epistemic_note": EPISTEMIC_DISCLAIMER,
        "perturbations": [float(p) for p in perturbations],
        "summaries": summaries,
        "sensitivity": sensitivity,
    }


def export_benchmark_ico_reports(
    payload: Dict[str, Any],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Exporta a matriz ICO e estabilidade de ranking em Markdown (.md) e CSV (.csv)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "benchmark_ico.md"
    csv_path = out_dir / "benchmark_ico.csv"

    summaries = payload["summaries"]
    sensitivity = payload["sensitivity"]

    md_lines = [
        "# Benchmark de Decisão e Sensibilidade — Índice de Conflito Observacional (ICO)",
        "",
        f"> **Nota Epistêmica:** {payload['epistemic_note']}",
        "",
        f"- **Entrada Contrato C:** `{payload['contract_c_path']}`",
        f"- **Validação contra Schema (`contract_c_event.json`):** `{'VÁLIDO' if payload['schema_valid'] else 'INVÁLIDO'}`",
        f"- **Perturbações Avaliadas:** `{', '.join(f'{p*100:+.0f}%' for p in payload['perturbations'])}`",
        "",
        "## 1. Matriz de Resultados por Sessão",
        "",
        "| Sessão (`video_id`) | Status | Elegíveis | $R_{\\text{PET}}$ | $E_{\\text{norm}}$ | $D_{\\text{faixa}}$ | ICO (0–1) | ICO (0–100) | Faixa | Rank Base |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for s in summaries:
        rank_str = str(s["base_rank"]) if s.get("base_rank") is not None else "N/A"
        md_lines.append(
            f"| `{s['video_id']}` | `{s['status']}` | {s['eligible_events']} | "
            f"{_fmt_val(s['r_pet'])} | {_fmt_val(s['e_norm'])} | {_fmt_val(s['d_faixa'])} | "
            f"{_fmt_val(s['ico'])} | {_fmt_val(s['ico_score'], 2)} | {s['risk_level']} | {rank_str} |"
        )

    md_lines.extend([
        "",
        "## 2. Estabilidade do Ranking sob Perturbações de Pesos",
        "",
        f"- **Ranking Base:** `{' > '.join(sensitivity['base_ranking']) or 'N/A'}`",
        f"- **Sessões indefinidas excluídas do ranking (`N/A`):** `{', '.join(sensitivity['excluded_undefined_sessions']) or 'nenhuma'}`",
        f"- **Estabilidade Global:** `{'INSTÁVEL (houve troca de posição)' if sensitivity['any_ranking_change'] else 'ESTÁVEL (ranking preservado em todos os cenários)'}`",
        "",
        "| Parâmetro | Perturbação | $w_{\\text{PET}}$ | $w_{\\text{espera}}$ | $w_{\\text{faixa}}$ | Ranking Resultante | Alterou Ranking? |",
        "|---|---:|---:|---:|---:|---|---|",
    ])
    for sc in sensitivity["scenarios"]:
        ranking_str = " > ".join(sc["ranking"]) if sc["ranking"] else "N/A"
        md_lines.append(
            f"| `{sc['parameter']}` | {sc['variation']} | {sc['w_pet']:.4f} | {sc['w_wait']:.4f} | {sc['w_yield']:.4f} | "
            f"{ranking_str} | {'Sim' if sc['ranking_changed'] else 'Não'} |"
        )

    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    ranking_stable_global = not sensitivity["any_ranking_change"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow([
            "video_id", "status", "eligible_events",
            "R_PET", "E_norm", "D_faixa",
            "ICO_0_1", "ICO_0_100", "risk_level",
            "base_rank", "ranking_stable",
        ])
        for s in summaries:
            rank_val = str(s["base_rank"]) if s.get("base_rank") is not None else "N/A"
            stable_val = str(ranking_stable_global) if s.get("base_rank") is not None else "N/A"
            writer.writerow([
                s["video_id"],
                s["status"],
                s["eligible_events"],
                _fmt_val(s["r_pet"]),
                _fmt_val(s["e_norm"]),
                _fmt_val(s["d_faixa"]),
                _fmt_val(s["ico"]),
                _fmt_val(s["ico_score"], 2),
                s["risk_level"],
                rank_val,
                stable_val,
            ])

    return md_path, csv_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do benchmark de decisao ICO."""
    parser = argparse.ArgumentParser(description="Benchmark de validacao do Contrato C, calculo ICO e sensibilidade.")
    parser.add_argument(
        "--contract-c",
        type=Path,
        default=Path("tests/fixtures/mock_contrato_c.json"),
        help="Caminho do JSON do Contrato C",
    )
    parser.add_argument(
        "--perturbations",
        type=float,
        nargs="+",
        default=[-0.20, -0.10, 0.10, 0.20],
        help="Perturbacoes relativas aplicadas aos pesos",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/evaluation"),
        help="Diretorio de saida dos relatorios",
    )

    args = parser.parse_args(argv)
    payload = run_ico_benchmark(contract_c_path=args.contract_c, perturbations=args.perturbations)
    md_path, csv_path = export_benchmark_ico_reports(payload, args.out_dir)

    print(
        f"[ICO BENCHMARK] {len(payload['summaries'])} sessoes avaliadas | "
        f"Ranking estavel: {'Nao' if payload['sensitivity']['any_ranking_change'] else 'Sim'}"
    )
    print(f"Relatorios exportados:\n- Markdown: {md_path}\n- CSV:      {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
