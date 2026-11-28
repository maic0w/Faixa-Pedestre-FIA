from pathlib import Path
import pytest
from src.evaluation.evaluator import (
    BoundingBox,
    DetectionEvaluator,
    calculate_iou,
    load_yolo_file,
    main as evaluator_main,
    yolo_to_xyxy,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_iou_edge_cases():
    b1 = BoundingBox(0.0, 0.0, 10.0, 10.0, class_id=0)
    b_same = BoundingBox(0.0, 0.0, 10.0, 10.0, class_id=0)
    b_disjoint = BoundingBox(20.0, 20.0, 30.0, 30.0, class_id=0)
    b_degenerate = BoundingBox(5.0, 5.0, 5.0, 5.0, class_id=0)

    assert calculate_iou(b1, b_same) == pytest.approx(1.0)
    assert calculate_iou(b1, b_disjoint) == 0.0
    assert calculate_iou(b_degenerate, b_degenerate) == 0.0


def test_confidence_filtering_decouples_tracking_threshold():
    evaluator = DetectionEvaluator(iou_threshold=0.50, conf_threshold=0.25)
    gt = [BoundingBox(0.1, 0.1, 0.3, 0.3, class_id=0)]
    preds = [
        BoundingBox(0.1, 0.1, 0.3, 0.3, class_id=0, confidence=0.90),
        # Deteccao fraca de rastreamento (conf=0.12) deve ser filtrada com conf=0.25
        BoundingBox(0.7, 0.7, 0.9, 0.9, class_id=2, confidence=0.12),
    ]

    matches_eval = evaluator.evaluate_frame(gt, preds)
    assert [m[2] for m in matches_eval] == ["TP"]

    # Quando se reduz explicitamente para 0.10, a caixa fraca entra como FP
    matches_low = evaluator.evaluate_frame(gt, preds, conf_threshold=0.10)
    assert sorted(m[2] for m in matches_low) == ["FP", "TP"]


def test_greedy_one_to_one_matching_and_class_mismatch():
    evaluator = DetectionEvaluator(iou_threshold=0.50, conf_threshold=0.25)
    gt = [
        BoundingBox(0.20, 0.40, 0.30, 0.60, class_id=0),
        BoundingBox(0.50, 0.49, 0.60, 0.61, class_id=3),  # motorcycle
    ]
    preds = [
        # Duplicata sobre o mesmo person: apenas a maior confianca vira TP; a outra vira FP
        BoundingBox(0.20, 0.40, 0.30, 0.60, class_id=0, confidence=0.70),
        BoundingBox(0.205, 0.40, 0.305, 0.60, class_id=0, confidence=0.95),
        # Classe errada (car no lugar de motorcycle)
        BoundingBox(0.50, 0.49, 0.60, 0.61, class_id=2, confidence=0.88),
    ]

    matches = evaluator.evaluate_frame(gt, preds)
    report = evaluator.evaluate_dataset([matches])

    assert report["person"]["TP"] == 1
    assert report["person"]["FP"] == 1
    assert report["person"]["FN"] == 0
    assert report["motorcycle"]["TP"] == 0
    assert report["motorcycle"]["FN"] == 1
    # Divisao por zero em TP + FP = 0 deve retornar None (N/A), nunca 0
    assert report["motorcycle"]["precision"] is None
    assert report["motorcycle"]["recall"] == 0.0
    assert report["motorcycle"]["f1_score"] is None
    assert report["car"]["FP"] == 1
    assert report["car"]["recall"] is None


def test_empty_frame_handling_and_na_formatting():
    evaluator = DetectionEvaluator(iou_threshold=0.50, conf_threshold=0.25)
    matches = evaluator.evaluate_frame([], [])
    assert matches == []

    report = evaluator.evaluate_dataset([matches])
    assert report["MICRO_AVG"]["precision"] is None
    assert report["MICRO_AVG"]["recall"] is None
    assert report["MICRO_AVG"]["f1_score"] is None

    table = evaluator.format_table(report)
    assert "N/A" in table


def test_mock_gt_and_pred_directories_end_to_end(tmp_path):
    gt_dir = FIXTURES_DIR / "mock_gt_labels"
    pred_dir = FIXTURES_DIR / "mock_pred_labels"

    evaluator = DetectionEvaluator(iou_threshold=0.50, conf_threshold=0.25)
    outcome = evaluator.evaluate_directories(gt_dir, pred_dir)
    report = outcome["report"]
    meta = outcome["metadata"]

    assert meta["frames_evaluated"] == 5
    assert meta["empty_gt_frames"] == 1

    # Validacao das contagens exatas calculadas nos mocks
    assert report["person"]["TP"] == 3
    assert report["person"]["FP"] == 3
    assert report["person"]["FN"] == 1
    assert report["person"]["precision"] == pytest.approx(0.5000)
    assert report["person"]["recall"] == pytest.approx(0.7500)
    assert report["person"]["f1_score"] == pytest.approx(0.6000)

    assert report["bicycle"]["TP"] == 1
    assert report["bicycle"]["FP"] == 0
    assert report["bicycle"]["FN"] == 0
    assert report["bicycle"]["f1_score"] == pytest.approx(1.0000)

    assert report["car"]["TP"] == 2
    assert report["car"]["FP"] == 2
    assert report["car"]["FN"] == 0
    assert report["car"]["precision"] == pytest.approx(0.5000)
    assert report["car"]["recall"] == pytest.approx(1.0000)

    assert report["motorcycle"]["TP"] == 0
    assert report["motorcycle"]["FP"] == 0
    assert report["motorcycle"]["FN"] == 1
    assert report["motorcycle"]["precision"] is None
    assert report["motorcycle"]["recall"] == 0.0
    assert report["motorcycle"]["f1_score"] is None

    assert report["bus"]["TP"] == 1
    assert report["bus"]["FP"] == 0
    assert report["bus"]["FN"] == 1
    assert report["bus"]["f1_score"] == pytest.approx(0.6667)

    assert report["truck"]["TP"] == 1
    assert report["truck"]["FP"] == 0
    assert report["truck"]["FN"] == 0
    assert report["truck"]["f1_score"] == pytest.approx(1.0000)

    assert report["MICRO_AVG"]["TP"] == 8
    assert report["MICRO_AVG"]["FP"] == 5
    assert report["MICRO_AVG"]["FN"] == 3

    # Testa CLI e exportacao MD + CSV
    rc = evaluator_main([
        "--gt", str(gt_dir),
        "--pred", str(pred_dir),
        "--iou", "0.50",
        "--conf", "0.25",
        "--out", str(tmp_path),
        "--prefix", "eval_mock",
    ])
    assert rc == 0
    md_text = (tmp_path / "eval_mock.md").read_text(encoding="utf-8")
    csv_text = (tmp_path / "eval_mock.csv").read_text(encoding="utf-8")
    assert "motorcycle" in md_text and "N/A" in md_text
    assert "motorcycle,3,0,0,1,N/A,0.0000,N/A" in csv_text
