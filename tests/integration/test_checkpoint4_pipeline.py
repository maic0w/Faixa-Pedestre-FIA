import csv
from pathlib import Path
import cv2
import numpy as np

from src.evaluation.prepare_pilot_subset import main as subset_main, prepare_pilot_subset
from src.pipeline.run_checkpoint4 import main as checkpoint4_main

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _write_dummy_frames(frames_dir: Path, count: int = 16) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    for idx in range(1, count + 1):
        cv2.imwrite(str(frames_dir / f"frame_{idx:04d}.png"), img)


def _write_dummy_latency_csv(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark_latency.csv", "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow([
            "imgsz", "status", "reason", "warmup_frames", "measured_frames",
            "ped_mean_ms", "veh_mean_ms", "mean_ms", "std_ms", "p95_ms",
            "fps", "dual_cost_ratio", "peak_mem_mb",
        ])
        writer.writerow([640, "OK", "completed", 5, 50, 79.333, 77.102, 156.434, 15.209, 186.183, 6.39, 1.972, 2.174])
        writer.writerow([960, "OK", "completed", 5, 50, 121.766, 121.602, 243.368, 15.937, 273.230, 4.11, 1.999, 4.252])


def test_prepare_pilot_subset_stratified_sampling(tmp_path):
    frames_dir = tmp_path / "raw_frames"
    _write_dummy_frames(frames_dir, count=16)

    out_images = tmp_path / "piloto_30" / "images"
    rc = subset_main(["--frames-dir", str(frames_dir), "--step", "5", "--out-dir", str(out_images)])
    assert rc == 0

    copied = sorted(p.name for p in out_images.glob("*.png"))
    # Indices 1, 6, 11, 16 -> 4 quadros
    assert copied == ["frame_0001.png", "frame_0006.png", "frame_0011.png", "frame_0016.png"]

    labels_dir = tmp_path / "piloto_30" / "labels"
    assert labels_dir.is_dir()
    assert list(labels_dir.iterdir()) == []


def test_checkpoint4_pipeline_audit_only_mode(tmp_path):
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, count=5)

    out_dir = tmp_path / "reports"
    _write_dummy_latency_csv(out_dir)

    missing_gt = tmp_path / "gt_vazio"
    missing_gt.mkdir()

    rc = checkpoint4_main([
        "--frames-dir", str(frames_dir),
        "--pred-dir", str(FIXTURES_DIR / "mock_pred_labels"),
        "--gt-dir", str(missing_gt),
        "--contract-c", str(FIXTURES_DIR / "mock_contrato_c.json"),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0

    summary_path = out_dir / "CHECKPOINT4_SUMMARY.md"
    assert summary_path.is_file()
    summary_text = summary_path.read_text(encoding="utf-8")

    assert "Status dos Artefatos" in summary_text
    assert "AUDIT_ONLY" in summary_text
    assert "Tabela 1" in summary_text
    assert "Tabela 2" in summary_text
    assert "Tabela 3" in summary_text
    assert "6.39" in summary_text and "4.11" in summary_text
    assert "sessao_critica_av_beira_mar" in summary_text
    assert "não representa estimativa de probabilidade absoluta de colisão" in summary_text


def test_checkpoint4_pipeline_with_ground_truth_mode(tmp_path):
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, count=5)

    out_dir = tmp_path / "reports"
    _write_dummy_latency_csv(out_dir)

    rc = checkpoint4_main([
        "--frames-dir", str(frames_dir),
        "--pred-dir", str(FIXTURES_DIR / "mock_pred_labels"),
        "--gt-dir", str(FIXTURES_DIR / "mock_gt_labels"),
        "--contract-c", str(FIXTURES_DIR / "mock_contrato_c.json"),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0

    summary_path = out_dir / "CHECKPOINT4_SUMMARY.md"
    assert summary_path.is_file()
    summary_text = summary_path.read_text(encoding="utf-8")

    assert "EVALUATION" in summary_text
    assert "Desempenho de Detecção" in summary_text
    assert "`person`" in summary_text
    assert "`motorcycle`" in summary_text
    assert "N/A" in summary_text
    assert "80.00" in summary_text
    assert (out_dir / "benchmark_sweep.md").is_file()
    assert (out_dir / "benchmark_ico.md").is_file()
