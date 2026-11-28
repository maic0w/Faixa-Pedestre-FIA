"""Avaliador Quantitativo de Deteccao de Objetos (IoU, Precisao, Revocacao e F1-Score).

Projetado para comparar predicoes de modelos (como YOLO) contra o ground truth anotado
manualmente pela equipe no CVAT / Label Studio.
Suporta formato YOLO (.txt normalizado) e CLI para exportacao de relatorios em
Markdown e CSV.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class BoundingBox:
    """Caixa delimitadora padronizada em coordenadas [x1, y1, x2, y2]."""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    confidence: float = 1.0
    class_name: Optional[str] = None


def _safe_div(numerator: float, denominator: float) -> Optional[float]:
    """Divide com seguranca, retornando None (indefinido / N/A) quando denominador e zero."""
    if denominator <= 0:
        return None
    return numerator / denominator


def _fmt_metric(value: Optional[float]) -> str:
    """Formata metrica numerica para exibicao ou retorna 'N/A' quando indefinida."""
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def calculate_iou(box1: BoundingBox, box2: BoundingBox) -> float:
    """Calcula a Intersection over Union (IoU) entre duas caixas."""
    xi1 = max(box1.x1, box2.x1)
    yi1 = max(box1.y1, box2.y1)
    xi2 = min(box1.x2, box2.x2)
    yi2 = min(box1.y2, box2.y2)

    inter_width = max(0.0, xi2 - xi1)
    inter_height = max(0.0, yi2 - yi1)
    inter_area = inter_width * inter_height

    area1 = max(0.0, box1.x2 - box1.x1) * max(0.0, box1.y2 - box1.y1)
    area2 = max(0.0, box2.x2 - box2.x1) * max(0.0, box2.y2 - box2.y1)

    union_area = area1 + area2 - inter_area
    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def yolo_to_xyxy(
    line: str,
    img_width: float = 1.0,
    img_height: float = 1.0,
    class_mapping: Optional[Dict[int, str]] = None,
) -> Optional[BoundingBox]:
    """Converte linha YOLO normalizada 'class_id x_center y_center w h [conf]' para BoundingBox."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    class_id = int(parts[0])
    xc = float(parts[1]) * img_width
    yc = float(parts[2]) * img_height
    w = float(parts[3]) * img_width
    h = float(parts[4]) * img_height
    conf = float(parts[5]) if len(parts) >= 6 else 1.0

    x1 = xc - w / 2.0
    y1 = yc - h / 2.0
    x2 = xc + w / 2.0
    y2 = yc + h / 2.0

    class_name = class_mapping.get(class_id) if class_mapping else str(class_id)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=class_id, confidence=conf, class_name=class_name)


def load_yolo_file(
    file_path: Path,
    class_mapping: Optional[Dict[int, str]] = None,
) -> List[BoundingBox]:
    """Carrega caixas delimitadoras de um arquivo .txt no formato YOLO normalizado."""
    if not file_path.exists():
        return []

    boxes: List[BoundingBox] = []
    content = file_path.read_text(encoding="utf-8")
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        box = yolo_to_xyxy(stripped, img_width=1.0, img_height=1.0, class_mapping=class_mapping)
        if box is not None:
            boxes.append(box)
    return boxes


class DetectionEvaluator:
    """Avaliador quantitativo para correspondencia um-para-um e metricas por classe.

    Desacopla o limiar de confianca de avaliacao (conf_threshold, padrao 0.25) do limiar
    permissivo do rastreador (ex: 0.10), evitando inundacao artificial de falsos positivos.
    """

    COCO_CLASSES = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    def __init__(
        self,
        iou_threshold: float = 0.50,
        conf_threshold: float = 0.25,
        class_mapping: Optional[Dict[int, str]] = None,
    ):
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
        self.class_mapping = class_mapping or self.COCO_CLASSES

    def filter_predictions_by_confidence(
        self,
        predictions: List[BoundingBox],
        conf_threshold: Optional[float] = None,
    ) -> List[BoundingBox]:
        """Filtra predicoes descartando caixas abaixo do limiar de confianca configurado."""
        threshold = self.conf_threshold if conf_threshold is None else conf_threshold
        return [b for b in predictions if b.confidence >= threshold]

    def evaluate_frame(
        self,
        ground_truth: List[BoundingBox],
        predictions: List[BoundingBox],
        conf_threshold: Optional[float] = None,
    ) -> List[Tuple[Optional[BoundingBox], Optional[BoundingBox], str]]:
        """Realiza correspondencia gulosa 1-para-1 por classe e confianca decrescente.

        Retorna lista de tuplas (gt_box, pred_box, match_type) com 'TP', 'FP' ou 'FN'.
        """
        filtered_preds = self.filter_predictions_by_confidence(predictions, conf_threshold)
        sorted_preds = sorted(filtered_preds, key=lambda b: b.confidence, reverse=True)
        matched_gt_indices = set()
        matches: List[Tuple[Optional[BoundingBox], Optional[BoundingBox], str]] = []

        for pred in sorted_preds:
            best_iou = 0.0
            best_gt_idx: Optional[int] = None

            for idx, gt in enumerate(ground_truth):
                if idx in matched_gt_indices:
                    continue
                if gt.class_id != pred.class_id:
                    continue

                iou = calculate_iou(pred, gt)
                if iou >= self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx

            if best_gt_idx is not None:
                matched_gt_indices.add(best_gt_idx)
                matches.append((ground_truth[best_gt_idx], pred, "TP"))
            else:
                matches.append((None, pred, "FP"))

        for idx, gt in enumerate(ground_truth):
            if idx not in matched_gt_indices:
                matches.append((gt, None, "FN"))

        return matches

    @staticmethod
    def _compute_metrics(tp: int, fp: int, fn: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Calcula Precisao, Revocacao e F1-Score tratando divisao por zero como None (N/A)."""
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        if prec is None or rec is None:
            f1 = None
        else:
            f1 = _safe_div(2.0 * prec * rec, prec + rec)
            if f1 is None:
                # Quando P == 0.0 e R == 0.0 (ex: TP=0, FP>0, FN>0), F1 e 0.0
                f1 = 0.0

        return (
            round(prec, 4) if prec is not None else None,
            round(rec, 4) if rec is not None else None,
            round(f1, 4) if f1 is not None else None,
        )

    def evaluate_dataset(
        self,
        dataset_matches: List[List[Tuple[Optional[BoundingBox], Optional[BoundingBox], str]]],
    ) -> Dict[str, Dict[str, Optional[float]]]:
        """Calcula TP, FP, FN, Precisao, Revocacao e F1-Score por classe (divisao por zero -> None)."""
        stats: Dict[int, Dict[str, int]] = {}

        for frame_matches in dataset_matches:
            for gt, pred, match_type in frame_matches:
                cid = gt.class_id if gt is not None else pred.class_id  # type: ignore[union-attr]
                if cid not in stats:
                    stats[cid] = {"TP": 0, "FP": 0, "FN": 0}
                stats[cid][match_type] += 1

        results: Dict[str, Dict[str, Optional[float]]] = {}
        total_tp, total_fp, total_fn = 0, 0, 0

        for cid in sorted(stats.keys()):
            counts = stats[cid]
            tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
            total_tp += tp
            total_fp += fp
            total_fn += fn

            prec, rec, f1 = self._compute_metrics(tp, fp, fn)
            class_name = self.class_mapping.get(cid, f"class_{cid}")
            results[class_name] = {
                "class_id": cid,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
            }

        micro_prec, micro_rec, micro_f1 = self._compute_metrics(total_tp, total_fp, total_fn)
        results["MICRO_AVG"] = {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "precision": micro_prec,
            "recall": micro_rec,
            "f1_score": micro_f1,
        }

        classes_only = [v for k, v in results.items() if k != "MICRO_AVG"]
        valid_precs = [c["precision"] for c in classes_only if c["precision"] is not None]
        valid_recs = [c["recall"] for c in classes_only if c["recall"] is not None]
        valid_f1s = [c["f1_score"] for c in classes_only if c["f1_score"] is not None]

        results["MACRO_AVG"] = {
            "precision": round(float(np.mean(valid_precs)), 4) if valid_precs else None,
            "recall": round(float(np.mean(valid_recs)), 4) if valid_recs else None,
            "f1_score": round(float(np.mean(valid_f1s)), 4) if valid_f1s else None,
        }

        return results

    def evaluate_directories(
        self,
        gt_dir: Path,
        pred_dir: Path,
        conf_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Avalia todos os pares de arquivos .txt YOLO entre diretorio de GT e de predicoes."""
        if not gt_dir.is_dir():
            raise FileNotFoundError(f"Diretorio de Ground Truth nao encontrado: {gt_dir}")
        if not pred_dir.is_dir():
            raise FileNotFoundError(f"Diretorio de Predicoes nao encontrado: {pred_dir}")

        gt_files = {p.stem: p for p in gt_dir.glob("*.txt")}
        pred_files = {p.stem: p for p in pred_dir.glob("*.txt")}
        all_stems = sorted(set(gt_files.keys()) | set(pred_files.keys()))

        dataset_matches = []
        empty_gt_frames = 0

        for stem in all_stems:
            gt_boxes = load_yolo_file(gt_files[stem], self.class_mapping) if stem in gt_files else []
            pred_boxes = load_yolo_file(pred_files[stem], self.class_mapping) if stem in pred_files else []
            if not gt_boxes:
                empty_gt_frames += 1
            dataset_matches.append(self.evaluate_frame(gt_boxes, pred_boxes, conf_threshold=conf_threshold))

        report = self.evaluate_dataset(dataset_matches)
        used_conf = self.conf_threshold if conf_threshold is None else conf_threshold
        metadata = {
            "gt_dir": str(gt_dir),
            "pred_dir": str(pred_dir),
            "frames_evaluated": len(all_stems),
            "empty_gt_frames": empty_gt_frames,
            "iou_threshold": self.iou_threshold,
            "conf_threshold": used_conf,
        }
        return {"report": report, "metadata": metadata}

    def format_table(self, report: Dict[str, Dict[str, Optional[float]]]) -> str:
        """Formata o relatorio quantitativo em tabela Markdown exibindo 'N/A' para indefinidos."""
        header = f"| {'Classe':<14} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'Precisão':>9} | {'Revocação':>9} | {'F1-Score':>9} |"
        sep = f"|{'-'*16}|{'-'*6}|{'-'*6}|{'-'*6}|{'-'*11}|{'-'*11}|{'-'*11}|"
        lines = [header, sep]

        for name, metrics in report.items():
            if name in ("MICRO_AVG", "MACRO_AVG"):
                continue
            lines.append(
                f"| {name:<14} | {int(metrics['TP'] or 0):>4} | {int(metrics['FP'] or 0):>4} | {int(metrics['FN'] or 0):>4} | "
                f"{_fmt_metric(metrics['precision']):>9} | {_fmt_metric(metrics['recall']):>9} | {_fmt_metric(metrics['f1_score']):>9} |"
            )

        lines.append(sep)
        if "MICRO_AVG" in report:
            m = report["MICRO_AVG"]
            lines.append(
                f"| {'[Micro Avg]':<14} | {int(m['TP'] or 0):>4} | {int(m['FP'] or 0):>4} | {int(m['FN'] or 0):>4} | "
                f"{_fmt_metric(m['precision']):>9} | {_fmt_metric(m['recall']):>9} | {_fmt_metric(m['f1_score']):>9} |"
            )
        if "MACRO_AVG" in report:
            m = report["MACRO_AVG"]
            lines.append(
                f"| {'[Macro Avg]':<14} | {'-':>4} | {'-':>4} | {'-':>4} | "
                f"{_fmt_metric(m['precision']):>9} | {_fmt_metric(m['recall']):>9} | {_fmt_metric(m['f1_score']):>9} |"
            )

        return "\n".join(lines)

    def export_reports(
        self,
        report: Dict[str, Dict[str, Optional[float]]],
        output_dir: Path,
        prefix: str = "detection_evaluation",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Path, Path]:
        """Exporta a tabela quantitativa em Markdown (.md) e CSV (.csv) para o diretorio indicado."""
        output_dir.mkdir(parents=True, exist_ok=True)
        md_path = output_dir / f"{prefix}.md"
        csv_path = output_dir / f"{prefix}.csv"

        meta = metadata or {}
        md_lines = [
            "# Relatório Quantitativo de Avaliação de Detecção",
            "",
            f"- **Limiar de IoU (`--iou`):** `{meta.get('iou_threshold', self.iou_threshold):.2f}`",
            f"- **Limiar de Confiança (`--conf`):** `{meta.get('conf_threshold', self.conf_threshold):.2f}`",
            f"- **Quadros Avaliados:** `{meta.get('frames_evaluated', '-')}` (quadros vazios no GT: `{meta.get('empty_gt_frames', '-')}`)",
            f"- **Ground Truth:** `{meta.get('gt_dir', '-')}`",
            f"- **Predições:** `{meta.get('pred_dir', '-')}`",
            "",
            "## Métricas por Classe",
            "",
            self.format_table(report),
            "",
            "> **Nota Metodológica:** Pareamento guloso 1-para-1 por classe em ordem decrescente de confiança. "
            "Divisões por zero são registradas explicitamente como `N/A`.",
            "",
        ]
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow(["class_name", "class_id", "TP", "FP", "FN", "precision", "recall", "f1_score"])
            for name, metrics in report.items():
                writer.writerow([
                    name,
                    metrics.get("class_id", "-"),
                    metrics.get("TP", "-"),
                    metrics.get("FP", "-"),
                    metrics.get("FN", "-"),
                    _fmt_metric(metrics.get("precision")),
                    _fmt_metric(metrics.get("recall")),
                    _fmt_metric(metrics.get("f1_score")),
                ])

        return md_path, csv_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do avaliador quantitativo de deteccao."""
    parser = argparse.ArgumentParser(description="Avaliador quantitativo de deteccao YOLO (IoU, Precisao, Revocacao e F1).")
    parser.add_argument("--gt", type=Path, required=True, help="Diretorio com arquivos .txt de Ground Truth (YOLO)")
    parser.add_argument("--pred", type=Path, required=True, help="Diretorio com arquivos .txt de Predicoes (YOLO + conf)")
    parser.add_argument("--iou", type=float, default=0.50, help="Limiar minimo de IoU para pareamento TP (padrao: 0.50)")
    parser.add_argument("--conf", type=float, default=0.25, help="Limiar minimo de confianca das predicoes (padrao: 0.25)")
    parser.add_argument("--out", type=Path, default=Path("reports/evaluation"), help="Diretorio de saida dos relatorios")
    parser.add_argument("--prefix", type=str, default="detection_evaluation", help="Prefixo dos arquivos exportados")

    args = parser.parse_args(argv)
    evaluator = DetectionEvaluator(iou_threshold=args.iou, conf_threshold=args.conf)
    outcome = evaluator.evaluate_directories(gt_dir=args.gt, pred_dir=args.pred, conf_threshold=args.conf)

    report = outcome["report"]
    metadata = outcome["metadata"]
    md_path, csv_path = evaluator.export_reports(report, output_dir=args.out, prefix=args.prefix, metadata=metadata)

    print(f"Avaliacao concluida ({metadata['frames_evaluated']} quadros | IoU >= {args.iou:.2f} | conf >= {args.conf:.2f})")
    print()
    print(evaluator.format_table(report))
    print()
    print(f"Relatorios exportados:\n- Markdown: {md_path}\n- CSV:      {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
