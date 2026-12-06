import builtins
import importlib.util
from pathlib import Path
import cv2
import numpy as np
import pytest

from src.evaluation.evaluator import load_yolo_file
from src.visualization.render_video import (
    DetectedAgent,
    load_ico_hud_summary,
    main as render_main,
    render_annotated_video,
    run_render_pipeline,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _create_synthetic_frames(frames_dir: Path, count: int = 3, width: int = 320, height: int = 240):
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx in range(1, count + 1):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)
        p = frames_dir / f"frame_{idx:04d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def test_render_annotated_video_with_hud_and_ground_anchors(tmp_path):
    frames_dir = tmp_path / "frames"
    frame_paths = _create_synthetic_frames(frames_dir, count=4, width=320, height=240)
    out_video = tmp_path / "demo" / "test_demo.mp4"

    ico_hud = load_ico_hud_summary(FIXTURES_DIR / "mock_contrato_c.json")
    assert ico_hud is not None
    assert "ICO: 80.0" in ico_hud
    assert "Indicador Observacional" in ico_hud

    def fake_detect(frame):
        return [
            DetectedAgent(40.0, 60.0, 90.0, 180.0, class_id=0, class_name="person", confidence=0.91, track_id=1),
            DetectedAgent(150.0, 80.0, 260.0, 190.0, class_id=2, class_name="car", confidence=0.87, track_id=2),
            DetectedAgent(100.0, 100.0, 140.0, 170.0, class_id=1, class_name="bicycle", confidence=0.65, track_id=None),
        ]

    summary = render_annotated_video(
        frame_paths=frame_paths,
        output_path=out_video,
        detect_fn=fake_detect,
        fps=6.0,
        ico_hud_text=ico_hud,
    )

    assert summary["status"] == "OK"
    assert summary["frames_rendered"] == 4
    assert summary["total_detections"] == 12
    assert out_video.is_file()

    cap = cv2.VideoCapture(str(out_video))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 240
        ok, frame_read = cap.read()
        assert ok
        # Garante que caixas, HUD e ponto no solo alteraram os pixels do fundo uniforme (30, 30, 30)
        assert not np.all(frame_read == 30)
    finally:
        cap.release()


def test_export_yolo_predictions_six_columns(tmp_path):
    frames_dir = tmp_path / "frames"
    frame_paths = _create_synthetic_frames(frames_dir, count=2, width=400, height=200)
    out_video = tmp_path / "demo" / "export_test.mp4"
    preds_dir = tmp_path / "preds"

    call_idx = {"i": 0}

    def fake_detect(frame):
        call_idx["i"] += 1
        if call_idx["i"] == 1:
            return [
                DetectedAgent(100.0, 50.0, 200.0, 150.0, class_id=0, class_name="person", confidence=0.92, track_id=10),
                DetectedAgent(220.0, 40.0, 340.0, 160.0, class_id=5, class_name="bus", confidence=0.78, track_id=11),
            ]
        return []

    summary = render_annotated_video(
        frame_paths=frame_paths,
        output_path=out_video,
        detect_fn=fake_detect,
        fps=6.0,
        export_preds_dir=preds_dir,
    )

    assert summary["exported_preds_count"] == 2
    txt_1 = preds_dir / "frame_0001.txt"
    txt_2 = preds_dir / "frame_0002.txt"
    assert txt_1.is_file()
    assert txt_2.is_file()
    assert txt_2.read_text(encoding="utf-8") == ""

    lines = txt_1.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        assert len(line.split()) == 6

    loaded_boxes = load_yolo_file(txt_1)
    assert len(loaded_boxes) == 2
    assert loaded_boxes[0].class_id == 0
    assert loaded_boxes[0].confidence == pytest.approx(0.92, abs=1e-4)
    assert loaded_boxes[1].class_id == 5


def test_render_video_skipped_no_assets_fallbacks(tmp_path, monkeypatch, capsys):
    # Caso 1: pasta de frames inexistente via CLI
    missing_frames = tmp_path / "nao_existe"
    out_mp4 = tmp_path / "demo" / "skip1.mp4"
    rc1 = render_main(["--frames-dir", str(missing_frames), "--output", str(out_mp4)])
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert "SKIPPED_NO_ASSETS" in out1
    assert not out_mp4.exists()

    # Caso 2: frames presentes, simulando pesos .pt ausentes
    frames_dir = tmp_path / "frames"
    _create_synthetic_frames(frames_dir, count=2)
    monkeypatch.setattr("src.visualization.render_video._resolve_weights", lambda *args, **kwargs: None)
    rc2 = render_main(["--frames-dir", str(frames_dir), "--output", str(out_mp4)])
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert "SKIPPED_NO_ASSETS" in out2
    assert "missing_weights" in out2

    # Caso 3: simulando dependencia ultralytics ausente
    orig_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "ultralytics":
            return None
        return orig_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    res3 = run_render_pipeline(frames_dir, out_mp4)
    assert res3["status"] == "SKIPPED_NO_ASSETS"
    assert res3["reason"] == "missing_dependency: ultralytics"
