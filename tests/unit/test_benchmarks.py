import csv
import json
from pathlib import Path
import time
import jsonschema
import numpy as np
import pytest

from src.evaluation.benchmark_sweep import (
    main as sweep_main,
    run_audit_only,
    run_evaluation_sweep,
)
from src.evaluation.benchmark_latency import (
    main as latency_main,
    profile_inference_callables,
    run_latency_benchmark,
)
from src.decision.benchmark_ico import (
    main as benchmark_ico_main,
    run_ico_benchmark,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_benchmark_sweep_grid_on_fixtures(tmp_path):
    gt_dir = FIXTURES_DIR / "mock_gt_labels"
    pred_dir = FIXTURES_DIR / "mock_pred_labels"

    sweep = run_evaluation_sweep(
        gt_dir=gt_dir,
        pred_dir=pred_dir,
        confs=[0.10, 0.15, 0.25, 0.35, 0.50],
        ious=[0.50, 0.75],
    )
    assert sweep["mode"] == "EVALUATION"
    assert sweep["frames_evaluated"] == 5
    # 2 IoUs x 5 confs = 10 combinacoes
    assert len(sweep["rows"]) == 10

    by_key = {(r["iou_threshold"], r["conf_threshold"]): r for r in sweep["rows"]}
    # Em conf=0.10 as 2 caixas com conf=0.12 entram como FP extras (FP=7 vs FP=5 em 0.25)
    assert by_key[(0.50, 0.10)]["micro_fp"] == 7
    assert by_key[(0.50, 0.25)]["micro_fp"] == 5
    assert by_key[(0.50, 0.25)]["micro_tp"] == 8
    assert by_key[(0.50, 0.25)]["per_class"]["motorcycle"]["precision"] is None

    rc = sweep_main([
        "--gt", str(gt_dir),
        "--pred", str(pred_dir),
        "--out-dir", str(tmp_path),
    ])
    assert rc == 0
    md_text = (tmp_path / "benchmark_sweep.md").read_text(encoding="utf-8")
    csv_text = (tmp_path / "benchmark_sweep.csv").read_text(encoding="utf-8")
    assert "Grade Consolidada" in md_text
    assert "motorcycle" in md_text and "N/A" in md_text
    with open(tmp_path / "benchmark_sweep.csv", "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 11  # header + 10 combinacoes
    assert "N/A" in csv_text


def test_benchmark_sweep_audit_only_and_missing_gt(tmp_path):
    pred_dir = FIXTURES_DIR / "mock_pred_labels"
    missing_gt = tmp_path / "gt_inexistente"

    # Direto pela funcao de auditoria
    audit = run_audit_only(pred_dir=pred_dir, confs=[0.10, 0.25, 0.50])
    assert audit["mode"] == "AUDIT_ONLY"
    assert audit["pred_files_count"] == 5
    assert audit["total_raw_boxes"] == 15

    # Soma de caixas sobreviventes em conf=0.10 (15) e em conf=0.25 (13)
    total_010 = sum(r["box_count"] for r in audit["cut_rows"] if r["conf_threshold"] == 0.10)
    total_025 = sum(r["box_count"] for r in audit["cut_rows"] if r["conf_threshold"] == 0.25)
    assert total_010 == 15
    assert total_025 == 13

    # CLI com --gt inexistente ativa modo AUDIT_ONLY automaticamente
    rc = sweep_main([
        "--gt", str(missing_gt),
        "--pred", str(pred_dir),
        "--out-dir", str(tmp_path),
    ])
    assert rc == 0
    md_text = (tmp_path / "benchmark_sweep.md").read_text(encoding="utf-8")
    csv_text = (tmp_path / "benchmark_sweep.csv").read_text(encoding="utf-8")
    assert "AUDIT_ONLY" in md_text
    assert "AUDIT_ONLY" in csv_text


def test_benchmark_latency_fallback_missing_frames_and_weights(tmp_path, monkeypatch):
    # Caso 1: pasta de frames ausente -> fallback SKIPPED_NO_ASSETS sem excecao (funcao e CLI)
    missing_frames = tmp_path / "sem_frames"
    payload_no_frames = run_latency_benchmark(missing_frames, [640, 960])
    assert payload_no_frames["status"] == "SKIPPED_NO_ASSETS"
    assert len(payload_no_frames["results"]) == 2
    assert all(r["status"] == "SKIPPED_NO_ASSETS" for r in payload_no_frames["results"])

    out_missing = tmp_path / "reports_missing"
    rc_missing = latency_main([
        "--frames-dir", str(missing_frames),
        "--imgsz", "640", "960",
        "--out-dir", str(out_missing),
    ])
    assert rc_missing == 0
    assert "SKIPPED_NO_ASSETS" in (out_missing / "benchmark_latency.md").read_text(encoding="utf-8")
    assert "SKIPPED_NO_ASSETS" in (out_missing / "benchmark_latency.csv").read_text(encoding="utf-8")

    # Caso 2: pasta de frames com imagens validas, simulando pesos .pt ausentes -> SKIPPED_NO_ASSETS
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    import cv2
    cv2.imwrite(str(frames_dir / "frame_0001.png"), np.zeros((64, 64, 3), dtype=np.uint8))

    monkeypatch.setattr("src.evaluation.benchmark_latency._resolve_weights", lambda *args, **kwargs: None)

    out_dir = tmp_path / "reports"
    rc = latency_main([
        "--frames-dir", str(frames_dir),
        "--imgsz", "640", "960",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    md_text = (out_dir / "benchmark_latency.md").read_text(encoding="utf-8")
    csv_text = (out_dir / "benchmark_latency.csv").read_text(encoding="utf-8")
    assert "SKIPPED_NO_ASSETS" in md_text
    assert "SKIPPED_NO_ASSETS" in csv_text


def test_benchmark_latency_profiler_metrics_with_mocked_models():
    frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(6)]
    calls = []

    def fake_ped(frm, imgsz):
        calls.append(("ped", imgsz))
        time.sleep(0.002 if imgsz == 640 else 0.004)

    def fake_veh(frm, imgsz):
        calls.append(("veh", imgsz))
        time.sleep(0.002 if imgsz == 640 else 0.004)

    results = profile_inference_callables(
        frames=frames,
        imgsz_list=[640, 960],
        ped_fn=fake_ped,
        veh_fn=fake_veh,
        warmup=2,
        max_frames=4,
    )
    assert len(results) == 2
    # 6 frames por resolucao (2 warmup + 4 medidos) x 2 modelos x 2 resolucoes = 24 chamadas
    assert len(calls) == 24
    for r in results:
        assert r["status"] == "OK"
        assert r["warmup_frames"] == 2
        assert r["measured_frames"] == 4
        assert r["mean_ms"] > 0
        assert r["p95_ms"] >= r["mean_ms"] or np.isclose(r["p95_ms"], r["mean_ms"], rtol=0.5)
        assert r["fps"] > 0
        assert r["dual_cost_ratio"] > 1.0
        assert r["peak_mem_mb"] >= 0


def test_benchmark_ico_on_mock_contract_c(tmp_path):
    mock_path = FIXTURES_DIR / "mock_contrato_c.json"
    payload = run_ico_benchmark(mock_path, perturbations=[-0.20, -0.10, 0.10, 0.20])

    assert payload["schema_valid"] is True
    assert len(payload["summaries"]) == 3
    by_id = {s["video_id"]: s for s in payload["summaries"]}

    assert by_id["sessao_critica_av_beira_mar"]["ico_score"] == pytest.approx(80.0)
    assert by_id["sessao_critica_av_beira_mar"]["risk_level"] == "Crítico"
    assert by_id["sessao_critica_av_beira_mar"]["base_rank"] == 1

    assert by_id["sessao_moderada_av_hermes_fontes"]["ico_score"] == pytest.approx(48.75)
    assert by_id["sessao_moderada_av_hermes_fontes"]["risk_level"] == "Moderado"
    assert by_id["sessao_moderada_av_hermes_fontes"]["base_rank"] == 2

    assert by_id["sessao_sem_eventos_rua_estancia"]["ico_score"] is None
    assert by_id["sessao_sem_eventos_rua_estancia"]["risk_level"] == "N/A"
    assert by_id["sessao_sem_eventos_rua_estancia"]["base_rank"] is None

    rc = benchmark_ico_main(["--contract-c", str(mock_path), "--out-dir", str(tmp_path)])
    assert rc == 0
    md_text = (tmp_path / "benchmark_ico.md").read_text(encoding="utf-8")
    csv_text = (tmp_path / "benchmark_ico.csv").read_text(encoding="utf-8")
    assert "priorização técnica de vistorias viárias" in md_text
    assert "VÁLIDO" in md_text
    assert "sessao_sem_eventos_rua_estancia" in csv_text and "N/A" in csv_text


def test_benchmark_ico_invalid_schema_raises(tmp_path):
    bad_json = tmp_path / "invalid_contract_c.json"
    bad_json.write_text(json.dumps({"sessions": [{"video_id": ""}]}), encoding="utf-8")

    with pytest.raises(jsonschema.ValidationError):
        run_ico_benchmark(bad_json)
