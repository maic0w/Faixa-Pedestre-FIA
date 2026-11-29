"""Benchmark de Varredura Parametrica de Deteccao (IoU x Confianca) e Auditoria sem GT.

Reutiliza DetectionEvaluator e load_yolo_file para:
1. Executar grade parametrica completa (IoU x Confianca) consolidando metricas Micro, Macro
   e detalhadas por classe COCO.
2. Executar modo diagnostico (--audit-only ou quando --gt nao existir) contabilizando caixas
   sobreviventes e area media por classe e faixa de confianca.
3. Exportar resultados em reports/evaluation/benchmark_sweep.md e .csv.
"""

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .evaluator import DetectionEvaluator, load_yolo_file

TARGET_CLASSES: Tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
)

CONFIDENCE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("[0.00, 0.10)", 0.00, 0.10),
    ("[0.10, 0.15)", 0.10, 0.15),
    ("[0.15, 0.25)", 0.15, 0.25),
    ("[0.25, 0.35)", 0.25, 0.35),
    ("[0.35, 0.50)", 0.35, 0.50),
    ("[0.50, 1.00]", 0.50, 1.01),
)


def _fmt_opt(value: Optional[float], decimals: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def run_evaluation_sweep(
    gt_dir: Path,
    pred_dir: Path,
    confs: Sequence[float],
    ious: Sequence[float],
) -> Dict[str, Any]:
    """Executa a grade completa (ious x confs) usando DetectionEvaluator."""
    rows: List[Dict[str, Any]] = []
    frames_evaluated = 0
    empty_gt_frames = 0

    for iou in ious:
        for conf in confs:
            evaluator = DetectionEvaluator(iou_threshold=iou, conf_threshold=conf)
            outcome = evaluator.evaluate_directories(gt_dir=gt_dir, pred_dir=pred_dir, conf_threshold=conf)
            report = outcome["report"]
            meta = outcome["metadata"]
            frames_evaluated = meta["frames_evaluated"]
            empty_gt_frames = meta["empty_gt_frames"]

            micro = report.get("MICRO_AVG", {})
            macro = report.get("MACRO_AVG", {})

            per_class: Dict[str, Dict[str, Any]] = {}
            for cname in TARGET_CLASSES:
                cmetrics = report.get(cname)
                if cmetrics is not None:
                    per_class[cname] = {
                        "TP": int(cmetrics["TP"] or 0),
                        "FP": int(cmetrics["FP"] or 0),
                        "FN": int(cmetrics["FN"] or 0),
                        "precision": cmetrics["precision"],
                        "recall": cmetrics["recall"],
                        "f1_score": cmetrics["f1_score"],
                    }
                else:
                    per_class[cname] = {
                        "TP": 0,
                        "FP": 0,
                        "FN": 0,
                        "precision": None,
                        "recall": None,
                        "f1_score": None,
                    }

            rows.append({
                "iou_threshold": round(float(iou), 2),
                "conf_threshold": round(float(conf), 2),
                "micro_tp": int(micro.get("TP") or 0),
                "micro_fp": int(micro.get("FP") or 0),
                "micro_fn": int(micro.get("FN") or 0),
                "micro_precision": micro.get("precision"),
                "micro_recall": micro.get("recall"),
                "micro_f1": micro.get("f1_score"),
                "macro_precision": macro.get("precision"),
                "macro_recall": macro.get("recall"),
                "macro_f1": macro.get("f1_score"),
                "per_class": per_class,
            })

    return {
        "mode": "EVALUATION",
        "gt_dir": str(gt_dir),
        "pred_dir": str(pred_dir),
        "frames_evaluated": frames_evaluated,
        "empty_gt_frames": empty_gt_frames,
        "confs": [float(c) for c in confs],
        "ious": [float(i) for i in ious],
        "rows": rows,
    }


def run_audit_only(
    pred_dir: Path,
    confs: Sequence[float],
) -> Dict[str, Any]:
    """Audita distribuicao de predicoes brutas por classe e faixa de confianca sem GT."""
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Diretorio de Predicoes nao encontrado: {pred_dir}")

    pred_files = sorted(pred_dir.glob("*.txt"))
    all_boxes = []
    for pfile in pred_files:
        all_boxes.extend(load_yolo_file(pfile, class_mapping=DetectionEvaluator.COCO_CLASSES))

    cut_rows: List[Dict[str, Any]] = []
    for conf in confs:
        surviving = [b for b in all_boxes if b.confidence >= conf]
        for cname in TARGET_CLASSES:
            c_boxes = [b for b in surviving if b.class_name == cname]
            areas = [max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1) for b in c_boxes]
            confs_vals = [b.confidence for b in c_boxes]
            cut_rows.append({
                "conf_threshold": round(float(conf), 2),
                "class_name": cname,
                "box_count": len(c_boxes),
                "mean_area_norm": round(float(np.mean(areas)), 6) if areas else None,
                "mean_confidence": round(float(np.mean(confs_vals)), 4) if confs_vals else None,
            })

    band_rows: List[Dict[str, Any]] = []
    for label, low, high in CONFIDENCE_BANDS:
        band_boxes = [b for b in all_boxes if low <= b.confidence < high]
        areas = [max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1) for b in band_boxes]
        per_cls_counts = {
            cname: sum(1 for b in band_boxes if b.class_name == cname)
            for cname in TARGET_CLASSES
        }
        band_rows.append({
            "band": label,
            "total_boxes": len(band_boxes),
            "mean_area_norm": round(float(np.mean(areas)), 6) if areas else None,
            "per_class_counts": per_cls_counts,
        })

    return {
        "mode": "AUDIT_ONLY",
        "pred_dir": str(pred_dir),
        "pred_files_count": len(pred_files),
        "total_raw_boxes": len(all_boxes),
        "confs": [float(c) for c in confs],
        "cut_rows": cut_rows,
        "band_rows": band_rows,
    }


def _export_evaluation_reports(sweep: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "benchmark_sweep.md"
    csv_path = out_dir / "benchmark_sweep.csv"

    md_lines = [
        "# Benchmark de Varredura Paramétrica de Detecção (IoU × Confiança)",
        "",
        f"- **Modo:** `{sweep['mode']}`",
        f"- **Ground Truth:** `{sweep['gt_dir']}`",
        f"- **Predições:** `{sweep['pred_dir']}`",
        f"- **Quadros Avaliados:** `{sweep['frames_evaluated']}` (vazios no GT: `{sweep['empty_gt_frames']}`)",
        "",
        "## 1. Grade Consolidada (Micro & Macro)",
        "",
        "| IoU | Conf | TP | FP | FN | Micro-P | Micro-R | Micro-F1 | Macro-P | Macro-R | Macro-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sweep["rows"]:
        md_lines.append(
            f"| {r['iou_threshold']:.2f} | {r['conf_threshold']:.2f} | "
            f"{r['micro_tp']} | {r['micro_fp']} | {r['micro_fn']} | "
            f"{_fmt_opt(r['micro_precision'])} | {_fmt_opt(r['micro_recall'])} | {_fmt_opt(r['micro_f1'])} | "
            f"{_fmt_opt(r['macro_precision'])} | {_fmt_opt(r['macro_recall'])} | {_fmt_opt(r['macro_f1'])} |"
        )

    md_lines.extend([
        "",
        "## 2. Métricas Detalhadas por Classe COCO",
        "",
        "| IoU | Conf | Classe | TP | FP | FN | Precisão | Revocação | F1-Score |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in sweep["rows"]:
        for cname in TARGET_CLASSES:
            cm = r["per_class"][cname]
            md_lines.append(
                f"| {r['iou_threshold']:.2f} | {r['conf_threshold']:.2f} | `{cname}` | "
                f"{cm['TP']} | {cm['FP']} | {cm['FN']} | "
                f"{_fmt_opt(cm['precision'])} | {_fmt_opt(cm['recall'])} | {_fmt_opt(cm['f1_score'])} |"
            )

    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    csv_header = [
        "iou_threshold", "conf_threshold", "micro_tp", "micro_fp", "micro_fn",
        "micro_precision", "micro_recall", "micro_f1",
        "macro_precision", "macro_recall", "macro_f1",
    ]
    for cname in TARGET_CLASSES:
        csv_header.extend([
            f"{cname}_tp", f"{cname}_fp", f"{cname}_fn",
            f"{cname}_precision", f"{cname}_recall", f"{cname}_f1",
        ])

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(csv_header)
        for r in sweep["rows"]:
            row_vals: List[Any] = [
                f"{r['iou_threshold']:.2f}",
                f"{r['conf_threshold']:.2f}",
                r["micro_tp"],
                r["micro_fp"],
                r["micro_fn"],
                _fmt_opt(r["micro_precision"]),
                _fmt_opt(r["micro_recall"]),
                _fmt_opt(r["micro_f1"]),
                _fmt_opt(r["macro_precision"]),
                _fmt_opt(r["macro_recall"]),
                _fmt_opt(r["macro_f1"]),
            ]
            for cname in TARGET_CLASSES:
                cm = r["per_class"][cname]
                row_vals.extend([
                    cm["TP"],
                    cm["FP"],
                    cm["FN"],
                    _fmt_opt(cm["precision"]),
                    _fmt_opt(cm["recall"]),
                    _fmt_opt(cm["f1_score"]),
                ])
            writer.writerow(row_vals)

    return md_path, csv_path


def _export_audit_reports(audit: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "benchmark_sweep.md"
    csv_path = out_dir / "benchmark_sweep.csv"

    md_lines = [
        "# Diagnóstico de Predições sem Ground Truth (`AUDIT_ONLY`)",
        "",
        f"- **Modo:** `{audit['mode']}`",
        f"- **Predições Auditadas:** `{audit['pred_dir']}` ({audit['pred_files_count']} arquivos | {audit['total_raw_boxes']} caixas brutas)",
        "",
        "## 1. Sobrevivência por Corte de Confiança e Classe",
        "",
        "| Corte Confiança | Classe | Caixas Sobreviventes | Área Média Normalizada | Confiança Média |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in audit["cut_rows"]:
        md_lines.append(
            f"| {row['conf_threshold']:.2f} | `{row['class_name']}` | {row['box_count']} | "
            f"{_fmt_opt(row['mean_area_norm'], 6)} | {_fmt_opt(row['mean_confidence'])} |"
        )

    md_lines.extend([
        "",
        "## 2. Distribuição por Faixa de Confiança",
        "",
        "| Faixa de Confiança | Total Caixas | Área Média Norm. | " + " | ".join(TARGET_CLASSES) + " |",
        "|---|---:|---:|" + "|".join("---:" for _ in TARGET_CLASSES) + "|",
    ])
    for band in audit["band_rows"]:
        cls_cells = " | ".join(str(band["per_class_counts"][c]) for c in TARGET_CLASSES)
        md_lines.append(
            f"| `{band['band']}` | {band['total_boxes']} | {_fmt_opt(band['mean_area_norm'], 6)} | {cls_cells} |"
        )

    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["mode", "conf_threshold", "class_name", "box_count", "mean_area_norm", "mean_confidence"])
        for row in audit["cut_rows"]:
            writer.writerow([
                "AUDIT_ONLY",
                f"{row['conf_threshold']:.2f}",
                row["class_name"],
                row["box_count"],
                _fmt_opt(row["mean_area_norm"], 6),
                _fmt_opt(row["mean_confidence"]),
            ])

    return md_path, csv_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do benchmark de varredura de deteccao."""
    parser = argparse.ArgumentParser(description="Benchmark de varredura IoU x Confianca e auditoria de predicoes.")
    parser.add_argument("--gt", type=Path, default=Path("tests/fixtures/mock_gt_labels"), help="Pasta GT YOLO (.txt)")
    parser.add_argument("--pred", type=Path, default=Path("tests/fixtures/mock_pred_labels"), help="Pasta predicoes YOLO")
    parser.add_argument(
        "--confs",
        type=float,
        nargs="+",
        default=[0.10, 0.15, 0.25, 0.35, 0.50],
        help="Cortes de confianca a avaliar",
    )
    parser.add_argument(
        "--ious",
        type=float,
        nargs="+",
        default=[0.50, 0.75],
        help="Limiares de IoU a avaliar",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Forca modo diagnostico sem ground truth",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/evaluation"),
        help="Diretorio de saida dos relatorios",
    )

    args = parser.parse_args(argv)
    use_audit = args.audit_only or (not args.gt.is_dir())

    if use_audit:
        audit = run_audit_only(pred_dir=args.pred, confs=args.confs)
        md_path, csv_path = _export_audit_reports(audit, args.out_dir)
        print(f"[AUDIT_ONLY] {audit['total_raw_boxes']} caixas brutas em {audit['pred_files_count']} arquivos.")
    else:
        sweep = run_evaluation_sweep(gt_dir=args.gt, pred_dir=args.pred, confs=args.confs, ious=args.ious)
        md_path, csv_path = _export_evaluation_reports(sweep, args.out_dir)
        print(f"[EVALUATION] {len(sweep['rows'])} combinacoes avaliadas sobre {sweep['frames_evaluated']} quadros.")

    print(f"Relatorios exportados:\n- Markdown: {md_path}\n- CSV:      {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
