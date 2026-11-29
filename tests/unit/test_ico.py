from pathlib import Path
import pytest
from src.decision.ico import (
    EPISTEMIC_DISCLAIMER,
    ConflictEvent,
    ICOCalculator,
    ICOWeights,
    main as ico_main,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_ico_normalized_formula_and_zero_denominators():
    calc = ICOCalculator()

    # ICO = 0.50 * 0.8 + 0.25 * 0.8 + 0.25 * 0.8 = 0.80 (80.00 / Crítico)
    assert calc.calculate_ico_normalized(0.8, 0.8, 0.8) == pytest.approx(0.8)
    assert calc.calculate_from_rates(0.8, 0.8, 0.8) == pytest.approx(80.0)
    assert calc.classify_risk(80.0) == "Crítico"

    # Sessao com eventos_elegiveis = 0 deve retornar indefinido (None / N/A), nunca zero
    empty_summary = calc.aggregate_session("sessao_vazia", [])
    assert empty_summary["status"] == "indefinido"
    assert empty_summary["r_pet"] is None
    assert empty_summary["e_norm"] is None
    assert empty_summary["d_faixa"] is None
    assert empty_summary["ico"] is None
    assert empty_summary["ico_score"] is None
    assert empty_summary["risk_level"] == "N/A"

    # Evento elegivel mas sem PET valido e t_referencia_s = 0 -> denominadores zero indefinidos
    ev_no_pet = ConflictEvent(
        event_id="E1",
        pedestrian_track_id=1,
        vehicle_track_id=None,
        roi_id="roi_1",
        t_entry_pedestrian=1.0,
        t_exit_pedestrian=4.0,
        t_entry_vehicle=None,
        pedestrian_wait_time_s=10.0,
        vehicle_yielded=False,
        is_valid=True,
    )
    partial_summary = calc.aggregate_session("sessao_sem_pet", [ev_no_pet], t_referencia_s=0.0)
    assert partial_summary["r_pet"] is None
    assert partial_summary["e_norm"] is None
    assert partial_summary["d_faixa"] == pytest.approx(1.0)
    assert partial_summary["ico"] is None
    assert partial_summary["risk_level"] == "N/A"


def test_contract_c_mock_consumption_and_epistemic_framing(tmp_path):
    mock_path = FIXTURES_DIR / "mock_contrato_c.json"
    calc = ICOCalculator()

    summaries = calc.evaluate_contract_c(mock_path)
    assert len(summaries) == 3

    by_id = {s["video_id"]: s for s in summaries}

    crit = by_id["sessao_critica_av_beira_mar"]
    assert crit["r_pet"] == pytest.approx(0.8)
    assert crit["e_norm"] == pytest.approx(0.8)
    assert crit["d_faixa"] == pytest.approx(0.8)
    assert crit["ico"] == pytest.approx(0.8)
    assert crit["ico_score"] == pytest.approx(80.0)
    assert crit["risk_level"] == "Crítico"
    assert crit["epistemic_note"] == EPISTEMIC_DISCLAIMER

    mod = by_id["sessao_moderada_av_hermes_fontes"]
    assert mod["r_pet"] == pytest.approx(0.25)
    assert mod["e_norm"] == pytest.approx(0.70)
    assert mod["d_faixa"] == pytest.approx(0.75)
    assert mod["ico"] == pytest.approx(0.4875)
    assert mod["ico_score"] == pytest.approx(48.75)
    assert mod["risk_level"] == "Moderado"

    undef = by_id["sessao_sem_eventos_rua_estancia"]
    assert undef["eligible_events"] == 0
    assert undef["ico"] is None
    assert undef["ico_score"] is None
    assert undef["risk_level"] == "N/A"
    assert undef["status"] == "indefinido"

    sensitivity = calc.sensitivity_analysis_sessions(summaries)
    assert sensitivity["base_ranking"] == [
        "sessao_critica_av_beira_mar",
        "sessao_moderada_av_hermes_fontes",
    ]
    assert sensitivity["excluded_undefined_sessions"] == ["sessao_sem_eventos_rua_estancia"]
    # 3 pesos x 4 variacoes (-20%, -10%, +10%, +20%) = 12 cenarios
    assert len(sensitivity["scenarios"]) == 12
    assert sensitivity["any_ranking_change"] is False

    # Testa CLI e exportacao MD + CSV
    rc = ico_main(["--input", str(mock_path), "--out", str(tmp_path), "--prefix", "ico_mock"])
    assert rc == 0
    md_text = (tmp_path / "ico_mock.md").read_text(encoding="utf-8")
    csv_text = (tmp_path / "ico_mock.csv").read_text(encoding="utf-8")
    assert "priorização técnica de vistorias" in md_text
    assert "não representa estimativa de probabilidade absoluta de colisão" in md_text
    assert "sessao_sem_eventos_rua_estancia" in csv_text and "N/A" in csv_text


def test_sensitivity_analysis_detects_ranking_swap():
    calc = ICOCalculator()
    # Duas sessoes com ICO base muito proximo, porem perfis opostos:
    # A (dominada por R_PET): 0.50*0.68 + 0.25*0.20 + 0.25*0.20 = 0.4400
    # B (dominada por espera/nao-cedencia): 0.50*0.22 + 0.25*0.64 + 0.25*0.64 = 0.4300
    sessions = [
        {"video_id": "sessao_A_pet", "r_pet": 0.68, "e_norm": 0.20, "d_faixa": 0.20, "ico": 0.44},
        {"video_id": "sessao_B_espera", "r_pet": 0.22, "e_norm": 0.64, "d_faixa": 0.64, "ico": 0.43},
    ]
    result = calc.sensitivity_analysis_sessions(sessions)
    assert result["base_ranking"] == ["sessao_A_pet", "sessao_B_espera"]
    assert result["any_ranking_change"] is True
    assert any(
        sc["ranking"] == ["sessao_B_espera", "sessao_A_pet"] and sc["ranking_changed"]
        for sc in result["scenarios"]
    )
