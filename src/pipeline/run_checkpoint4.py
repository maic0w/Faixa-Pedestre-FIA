"""Orquestrador Ponta a Ponta do Pipeline de Avaliacao e Decisao (Checkpoint 4).

Encadeia em um comando reproduzivel:
1. Deteccao/Auditoria via src.evaluation.benchmark_sweep (deteccao automatica de GT ou AUDIT_ONLY);
2. Benchmark computacional (reaproveita benchmark_latency.csv ou reexecuta com --run-latency);
3. Decisao e sensibilidade do Indice de Conflito Observacional (ICO) via src.decision.benchmark_ico;
4. Geracao do relatorio consolidado reports/evaluation/CHECKPOINT4_SUMMARY.md.
"""

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.decision.benchmark_ico import export_benchmark_ico_reports, run_ico_benchmark
from src.decision.ico import EPISTEMIC_DISCLAIMER
from src.evaluation.benchmark_latency import export_latency_reports, run_latency_benchmark
from src.evaluation.benchmark_sweep import (
    TARGET_CLASSES,
    _export_audit_reports,
    _export_evaluation_reports,
    run_audit_only,
    run_evaluation_sweep,
)

DEFAULT_CONFS: List[float] = [0.10, 0.15, 0.25, 0.35, 0.50]
DEFAULT_IOUS: List[float] = [0.50, 0.75]
DEFAULT_PERTURBATIONS: List[float] = [-0.20, -0.10, 0.10, 0.20]


def _fmt_opt(value: Optional[float], decimals: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def _has_txt_files(folder: Path) -> bool:
    return folder.is_dir() and any(folder.glob("*.txt"))


def resolve_gt_dir(gt_dir: Optional[Path] = None) -> Optional[Path]:
    """Detecta automaticamente se ha pasta de Ground Truth populada com arquivos .txt."""
    if gt_dir is not None:
        return gt_dir if _has_txt_files(gt_dir) else None

    for candidate in (Path("data/annotations/labels"), Path("data/annotations/piloto_30/labels")):
        if _has_txt_files(candidate):
            return candidate
    return None


def _read_latency_csv(csv_path: Path) -> Optional[Dict[str, Any]]:
    if not csv_path.is_file():
        return None
    with open(csv_path, "r", encoding="utf-8") as f_csv:
        rows = list(csv.DictReader(f_csv))
    if not rows:
        return None

    parsed_rows: List[Dict[str, Any]] = []
    overall_status = rows[0].get("status", "UNKNOWN")
    reason = rows[0].get("reason", "reused_from_csv")
    for r in rows:
        def _to_float(key: str) -> Optional[float]:
            raw = r.get(key, "N/A")
            if raw in ("N/A", "", None):
                return None
            return float(raw)

        parsed_rows.append({
            "imgsz": int(r["imgsz"]),
            "status": r["status"],
            "warmup_frames": int(r.get("warmup_frames", 0)),
            "measured_frames": int(r.get("measured_frames", 0)),
            "ped_mean_ms": _to_float("ped_mean_ms"),
            "veh_mean_ms": _to_float("veh_mean_ms"),
            "mean_ms": _to_float("mean_ms"),
            "std_ms": _to_float("std_ms"),
            "p95_ms": _to_float("p95_ms"),
            "fps": _to_float("fps"),
            "dual_cost_ratio": _to_float("dual_cost_ratio"),
            "peak_mem_mb": _to_float("peak_mem_mb"),
        })

    return {
        "status": overall_status,
        "reason": reason,
        "source_csv": str(csv_path),
        "results": parsed_rows,
    }


def _count_files(folder: Path, patterns: Sequence[str]) -> int:
    if not folder.is_dir():
        return 0
    total = 0
    for pat in patterns:
        total += sum(1 for _ in folder.glob(pat))
    return total


def _build_summary_markdown(
    frames_dir: Path,
    pred_dir: Path,
    resolved_gt: Optional[Path],
    contract_c_path: Path,
    sweep_result: Dict[str, Any],
    latency_result: Optional[Dict[str, Any]],
    ico_result: Dict[str, Any],
) -> str:
    frames_count = _count_files(frames_dir, ("*.png", "*.jpg", "*.jpeg"))
    pred_count = _count_files(pred_dir, ("*.txt",))
    demo_video = Path("reports/demo/pedestrian_conflict_demo.mp4")
    demo_exists = demo_video.is_file()

    contract_is_mock = "mock" in str(contract_c_path).lower() or "fixtures" in str(contract_c_path).lower()
    lat_status = latency_result["status"] if latency_result else "NAO_EXECUTADO"
    lat_source = "Reexecutado agora" if (latency_result and "source_csv" not in latency_result) else (
        f"Reaproveitado de `{latency_result['source_csv']}`" if latency_result else "Indisponivel"
    )

    lines = [
        "# Resumo Executivo Consolidado — Checkpoint 4 (PedestrianConflict-SE)",
        "",
        f"> **Nota Epistêmica:** {EPISTEMIC_DISCLAIMER}",
        "",
        "## Status dos Artefatos (Dados Reais vs. Fixtures)",
        "",
        "| Etapa / Artefato | Origem dos Dados | Status | Detalhe |",
        "|---|---|---|---|",
        f"| Quadros extraídos (`{frames_dir}`) | **Dados Reais** | `{'OK' if frames_count > 0 else 'AUSENTE'}` | `{frames_count}` imagens encontradas |",
        f"| Predições YOLO (`{pred_dir}`) | **Dados Reais** | `{'OK' if pred_count > 0 else 'AUSENTE'}` | `{pred_count}` arquivos `.txt` exportados |",
        f"| Vídeo Demo (`{demo_video}`) | **Dados Reais** | `{'OK' if demo_exists else 'PENDENTE'}` | Renderizado com ByteTrack + ancoragem no solo |",
        f"| Benchmark Latência CPU | **Dados Reais** | `{lat_status}` | {lat_source} |",
        (
            f"| Avaliação Quantitativa (GT) | **Dados Reais** (`{resolved_gt}`) | `EVALUATION` | Métricas TP/FP/FN, Precisão, Revocação e F1 |"
            if resolved_gt
            else "| Ground Truth (`data/annotations/`) | **Pendente de Rotulagem** | `AUDIT_ONLY` | Auditoria executada sobre as predições reais brutas |"
        ),
        (
            f"| Contrato C & Escore ICO (`{contract_c_path}`) | **Fixture Validada** | `OK (Schema Válido)` | Aguardando Contrato C de eventos reais de vídeo |"
            if contract_is_mock
            else f"| Contrato C & Escore ICO (`{contract_c_path}`) | **Dados Reais** | `OK (Schema Válido)` | Calculado sobre sessões reais |"
        ),
        "",
    ]

    # Tabela 1: Desempenho de Deteccao ou Auditoria sem GT
    if sweep_result["mode"] == "EVALUATION":
        rows = sweep_result["rows"]
        chosen = next((r for r in rows if r["iou_threshold"] == 0.50 and r["conf_threshold"] == 0.25), rows[0])
        lines.extend([
            f"## Tabela 1 — Desempenho de Detecção (IoU >= {chosen['iou_threshold']:.2f} | conf >= {chosen['conf_threshold']:.2f})",
            "",
            "| Classe COCO | TP | FP | FN | Precisão | Revocação | F1-Score |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cname in TARGET_CLASSES:
            cm = chosen["per_class"][cname]
            lines.append(
                f"| `{cname}` | {cm['TP']} | {cm['FP']} | {cm['FN']} | "
                f"{_fmt_opt(cm['precision'])} | {_fmt_opt(cm['recall'])} | {_fmt_opt(cm['f1_score'])} |"
            )
        lines.append(
            f"| **`[Micro Avg]`** | **{chosen['micro_tp']}** | **{chosen['micro_fp']}** | **{chosen['micro_fn']}** | "
            f"**{_fmt_opt(chosen['micro_precision'])}** | **{_fmt_opt(chosen['micro_recall'])}** | **{_fmt_opt(chosen['micro_f1'])}** |"
        )
        lines.append(
            f"| **`[Macro Avg]`** | - | - | - | "
            f"**{_fmt_opt(chosen['macro_precision'])}** | **{_fmt_opt(chosen['macro_recall'])}** | **{_fmt_opt(chosen['macro_f1'])}** |"
        )
    else:
        cut_rows = [r for r in sweep_result["cut_rows"] if r["conf_threshold"] == 0.25]
        if not cut_rows:
            cut_rows = sweep_result["cut_rows"]
        lines.extend([
            "## Tabela 1 — Auditoria de Predições Brutas sem Ground Truth (`AUDIT_ONLY`, corte `conf >= 0.25`)",
            "",
            f"- **Total de arquivos auditados:** `{sweep_result['pred_files_count']}` | **Caixas brutas totais:** `{sweep_result['total_raw_boxes']}`",
            "",
            "| Classe COCO | Caixas Sobreviventes (`conf >= 0.25`) | Área Média Normalizada | Confiança Média |",
            "|---|---:|---:|---:|",
        ])
        for r in cut_rows:
            lines.append(
                f"| `{r['class_name']}` | {r['box_count']} | "
                f"{_fmt_opt(r['mean_area_norm'], 6)} | {_fmt_opt(r['mean_confidence'], 4)} |"
            )

    # Tabela 2: Trade-off Computacional (CPU)
    lines.extend([
        "",
        "## Tabela 2 — Trade-off Computacional em CPU (`yolo26n` + `yolo11n`)",
        "",
        "| Resolução (`imgsz`) | Status | Medidos | Pedestre (ms) | Veículo (ms) | Média Total (ms) | P95 (ms) | FPS | Custo Rel. Duplo |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    if latency_result and latency_result.get("results"):
        for r in latency_result["results"]:
            lines.append(
                f"| {r['imgsz']} px | `{r['status']}` | {r['measured_frames']} | "
                f"{_fmt_opt(r['ped_mean_ms'], 3)} | {_fmt_opt(r['veh_mean_ms'], 3)} | "
                f"{_fmt_opt(r['mean_ms'], 3)} | {_fmt_opt(r['p95_ms'], 3)} | "
                f"{_fmt_opt(r['fps'], 2)} | {_fmt_opt(r['dual_cost_ratio'], 3)}x |"
            )
        ok_by_sz = {r["imgsz"]: r for r in latency_result["results"] if r["status"] == "OK" and r["mean_ms"]}
        if 640 in ok_by_sz and 960 in ok_by_sz:
            ratio = ok_by_sz[960]["mean_ms"] / ok_by_sz[640]["mean_ms"]
            lines.append("")
            lines.append(f"- **Razão de latência `960 px / 640 px`:** `{ratio:.2f}x`")
    else:
        lines.append("| - | `NAO_EXECUTADO` | 0 | N/A | N/A | N/A | N/A | N/A | N/A |")

    # Tabela 3: ICO e Sensibilidade
    sens = ico_result["sensitivity"]
    lines.extend([
        "",
        "## Tabela 3 — Índice de Conflito Observacional (ICO) e Sensibilidade de Pesos",
        "",
        "| Sessão (`video_id`) | Status | Elegíveis | $R_{\\text{PET}}$ | $E_{\\text{norm}}$ | $D_{\\text{faixa}}$ | ICO (0–100) | Faixa Observacional | Rank Base |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ])
    for s in ico_result["summaries"]:
        rank_str = str(s["base_rank"]) if s.get("base_rank") is not None else "N/A"
        lines.append(
            f"| `{s['video_id']}` | `{s['status']}` | {s['eligible_events']} | "
            f"{_fmt_opt(s['r_pet'])} | {_fmt_opt(s['e_norm'])} | {_fmt_opt(s['d_faixa'])} | "
            f"{_fmt_opt(s['ico_score'], 2)} | {s['risk_level']} | {rank_str} |"
        )

    lines.extend([
        "",
        f"- **Ranking Base (sessões válidas):** `{' > '.join(sens['base_ranking']) or 'N/A'}`",
        f"- **Sessões indefinidas excluídas (`N/A`):** `{', '.join(sens['excluded_undefined_sessions']) or 'nenhuma'}`",
        f"- **Estabilidade sob perturbações (`±10%` e `±20%` em {len(sens['scenarios'])} cenários):** "
        f"`{'INSTÁVEL (houve troca de ranking)' if sens['any_ranking_change'] else 'ESTÁVEL (ranking inalterado)'}`",
        "",
        f"> *Enquadramento Epistêmico:* {EPISTEMIC_DISCLAIMER}",
        "",
    ])
    return "\n".join(lines)


def run_checkpoint4_pipeline(
    frames_dir: Path = Path("data/raw/frames"),
    pred_dir: Path = Path("data/predictions/yolo_baseline"),
    gt_dir: Optional[Path] = None,
    contract_c_path: Path = Path("tests/fixtures/mock_contrato_c.json"),
    run_latency: bool = False,
    out_dir: Path = Path("reports/evaluation"),
) -> Dict[str, Any]:
    """Executa o fluxo consolidado do Checkpoint 4 e gera CHECKPOINT4_SUMMARY.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_gt = resolve_gt_dir(gt_dir)

    # 1. Benchmark de Deteccao ou Auditoria sem GT
    if resolved_gt is not None:
        sweep_result = run_evaluation_sweep(
            gt_dir=resolved_gt,
            pred_dir=pred_dir,
            confs=DEFAULT_CONFS,
            ious=DEFAULT_IOUS,
        )
        sweep_md, sweep_csv = _export_evaluation_reports(sweep_result, out_dir)
    else:
        sweep_result = run_audit_only(pred_dir=pred_dir, confs=DEFAULT_CONFS)
        sweep_md, sweep_csv = _export_audit_reports(sweep_result, out_dir)

    # 2. Latencia e FPS (reaproveita CSV existente ou reexecuta se --run-latency)
    if run_latency:
        latency_result = run_latency_benchmark(
            frames_dir=frames_dir,
            imgsz_list=[640, 960],
            warmup=5,
            max_frames=50,
        )
        export_latency_reports(latency_result, out_dir)
    else:
        local_csv = out_dir / "benchmark_latency.csv"
        fallback_csv = Path("reports/evaluation/benchmark_latency.csv")
        latency_result = _read_latency_csv(local_csv)
        if latency_result is None and out_dir.resolve() != fallback_csv.parent.resolve():
            latency_result = _read_latency_csv(fallback_csv)

    # 3. Benchmark ICO e Sensibilidade
    ico_result = run_ico_benchmark(contract_c_path=contract_c_path, perturbations=DEFAULT_PERTURBATIONS)
    ico_md, ico_csv = export_benchmark_ico_reports(ico_result, out_dir)

    # 4. Sumario Executivo Consolidado
    summary_md_path = out_dir / "CHECKPOINT4_SUMMARY.md"
    summary_content = _build_summary_markdown(
        frames_dir=frames_dir,
        pred_dir=pred_dir,
        resolved_gt=resolved_gt,
        contract_c_path=contract_c_path,
        sweep_result=sweep_result,
        latency_result=latency_result,
        ico_result=ico_result,
    )
    summary_md_path.write_text(summary_content, encoding="utf-8")

    return {
        "mode": sweep_result["mode"],
        "resolved_gt": str(resolved_gt) if resolved_gt else None,
        "sweep_md": str(sweep_md),
        "sweep_csv": str(sweep_csv),
        "latency_status": latency_result["status"] if latency_result else "NAO_EXECUTADO",
        "ico_md": str(ico_md),
        "ico_csv": str(ico_csv),
        "summary_md": str(summary_md_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do orquestrador do Checkpoint 4."""
    parser = argparse.ArgumentParser(description="Orquestrador E2E do Checkpoint 4 (PedestrianConflict-SE).")
    parser.add_argument("--frames-dir", type=Path, default=Path("data/raw/frames"), help="Diretorio de quadros")
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=Path("data/predictions/yolo_baseline"),
        help="Diretorio de predicoes YOLO (.txt)",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=None,
        help="Diretorio de Ground Truth (.txt); se omitido, detecta automaticamente",
    )
    parser.add_argument(
        "--contract-c",
        type=Path,
        default=Path("tests/fixtures/mock_contrato_c.json"),
        help="JSON do Contrato C para calculo do ICO",
    )
    parser.add_argument(
        "--run-latency",
        action="store_true",
        help="Reexecuta benchmark_latency.py em vez de reaproveitar CSV existente",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/evaluation"), help="Diretorio de saida")

    args = parser.parse_args(argv)
    outcome = run_checkpoint4_pipeline(
        frames_dir=args.frames_dir,
        pred_dir=args.pred_dir,
        gt_dir=args.gt_dir,
        contract_c_path=args.contract_c,
        run_latency=args.run_latency,
        out_dir=args.out_dir,
    )

    print(
        f"[CHECKPOINT 4] Modo Deteccao: {outcome['mode']} | "
        f"Latencia: {outcome['latency_status']} | "
        f"Resumo salvo em: {outcome['summary_md']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
