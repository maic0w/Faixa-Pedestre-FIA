"""Modulo de Decisao e Calculo do Indice de Conflito Observacional (ICO).

Responsavel por agregar metricas substitutas de seguranca (SSMs) — R_PET, E_norm e D_faixa —
em um indicador observacional de suporte a priorizacao tecnica de vistorias viarias pela SMTT.

Enquadramento Epistemico:
O ICO (escala [0, 1] ou [0, 100]) e estritamente um indicador observacional descritivo para
triagem e ordenacao de travessias em Sistemas de Apoio a Decisao (SAD). Nao estima
probabilidade absoluta de colisao, previsao individual de sinistro ou risco universal.
"""

import argparse
import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

logger = logging.getLogger("PedestrianConflict.Decision")

EPISTEMIC_DISCLAIMER = (
    "O Índice de Conflito Observacional (ICO) é um indicador observacional de suporte à "
    "priorização técnica de vistorias viárias (SMTT) e não representa estimativa de "
    "probabilidade absoluta de colisão nem previsão individual de sinistro."
)


def _fmt_ico(value: Optional[float], decimals: int = 4) -> str:
    """Formata valor numerico ou retorna 'N/A' quando indefinido."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


@dataclass
class ConflictEvent:
    """Representacao de um evento observacional de interacao entre pedestre e veiculo."""
    event_id: str
    pedestrian_track_id: int
    vehicle_track_id: Optional[int]
    roi_id: str
    t_entry_pedestrian: float
    t_exit_pedestrian: float
    t_entry_vehicle: Optional[float]
    pedestrian_wait_time_s: float = 0.0
    vehicle_yielded: bool = True
    is_valid: bool = True
    pet_critical_threshold_s: float = 2.0

    @property
    def pet_s(self) -> Optional[float]:
        """Calcula o Post-Encroachment Time (PET = t_entry_veiculo - t_exit_pedestre)."""
        if self.t_entry_vehicle is None or self.t_exit_pedestrian is None:
            return None
        return round(self.t_entry_vehicle - self.t_exit_pedestrian, 3)

    @property
    def is_pet_critical(self) -> bool:
        """Verifica se o PET observado viola a margem operacional de proximidade (< 2.0s)."""
        pet = self.pet_s
        if pet is None:
            return False
        return pet < self.pet_critical_threshold_s


@dataclass
class ICOWeights:
    """Pesos do modelo linear ponderado do ICO."""
    w_pet: float = 0.50
    w_wait: float = 0.25
    w_yield: float = 0.25

    def __post_init__(self):
        total = self.w_pet + self.w_wait + self.w_yield
        if not np.isclose(total, 1.0, atol=1e-3):
            raise ValueError(f"A soma dos pesos deve ser 1.0 (obtido: {total:.4f})")
        if any(w < 0 for w in (self.w_pet, self.w_wait, self.w_yield)):
            raise ValueError("Todos os pesos devem ser nao-negativos.")


def load_contract_c_sessions(json_path: Path) -> List[Dict[str, Any]]:
    """Carrega sessoes de um arquivo JSON no formato do Contrato C (multi-sessao ou sessao unica)."""
    if not json_path.exists():
        raise FileNotFoundError(f"Arquivo do Contrato C nao encontrado: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "sessions" in data:
        return list(data["sessions"])
    if isinstance(data, dict) and "video_id" in data:
        return [data]
    if isinstance(data, list):
        return data
    raise ValueError("Estrutura JSON invalida para o Contrato C.")


class ICOCalculator:
    """Calculador do Indice de Conflito Observacional (ICO) e analise de sensibilidade."""

    def __init__(
        self,
        weights: Optional[ICOWeights] = None,
        t_max_wait_s: float = 30.0,
        pet_critical_threshold_s: float = 2.0,
    ):
        self.weights = weights or ICOWeights()
        self.t_max_wait_s = t_max_wait_s
        self.pet_critical_threshold_s = pet_critical_threshold_s

    @staticmethod
    def classify_risk(ico_score: Optional[float]) -> str:
        """Classifica o escore ICO (0-100) em faixas operacionais ou 'N/A' se indefinido.

        - None: N/A (Indefinido por ausencia de denominador valido)
        - [0, 35): Baixo (Travessia fluida; monitoramento de rotina)
        - [35, 65): Moderado (Retencao pontual ou desrespeito eventual; vistoria de sinalizacao)
        - [65, 100]: Critico (Conflitos frequentes de PET e alta retencao; prioridade tecnica)
        """
        if ico_score is None:
            return "N/A"
        if ico_score < 35.0:
            return "Baixo"
        if ico_score < 65.0:
            return "Moderado"
        return "Crítico"

    def calculate_ico_normalized(
        self,
        r_pet: Optional[float],
        e_norm: Optional[float],
        d_faixa: Optional[float],
        weights: Optional[ICOWeights] = None,
    ) -> Optional[float]:
        """Calcula ICO normalizado [0, 1] = w1*R_PET + w2*E_norm + w3*D_faixa (None se indefinido)."""
        if r_pet is None or e_norm is None or d_faixa is None:
            return None
        w = weights or self.weights
        r_clamped = float(np.clip(r_pet, 0.0, 1.0))
        e_clamped = float(np.clip(e_norm, 0.0, 1.0))
        d_clamped = float(np.clip(d_faixa, 0.0, 1.0))

        ico = w.w_pet * r_clamped + w.w_wait * e_clamped + w.w_yield * d_clamped
        return round(float(ico), 4)

    def calculate_from_rates(
        self,
        p_crit: Optional[float],
        e_norm: Optional[float],
        d_faixa: Optional[float],
        weights: Optional[ICOWeights] = None,
    ) -> Optional[float]:
        """Calcula o escore percentual do ICO (0 a 100) a partir das taxas normalizadas [0, 1]."""
        ico = self.calculate_ico_normalized(p_crit, e_norm, d_faixa, weights=weights)
        if ico is None:
            return None
        return float(np.round(100.0 * ico, 2))

    def aggregate_session(
        self,
        video_id: str,
        events: List[ConflictEvent],
        t_referencia_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Agrega eventos observacionais em sumario da sessao tratando denominadores zero como indefinido (None)."""
        valid_events = [e for e in events if e.is_valid]
        total_crossings = len(events)
        eligible_events = len(valid_events)

        if eligible_events == 0:
            logger.info("Sessao %s com 0 eventos elegiveis; indicadores marcados como indefinidos (N/A).", video_id)
            return {
                "video_id": video_id,
                "status": "indefinido",
                "total_crossings": total_crossings,
                "eligible_events": 0,
                "valid_pet_count": 0,
                "critical_pet_count": 0,
                "r_pet": None,
                "p_crit": None,
                "mean_wait_time_s": None,
                "e_norm": None,
                "non_yield_count": 0,
                "d_faixa": None,
                "ico": None,
                "ico_score": None,
                "risk_level": "N/A",
                "epistemic_note": EPISTEMIC_DISCLAIMER,
            }

        # 1. R_PET (P_crit) - denominador: valid_pet_count (> 0), nunca silenciosamente 0
        events_with_pet = [e for e in valid_events if e.pet_s is not None]
        valid_pet_count = len(events_with_pet)
        critical_pet_count = sum(1 for e in events_with_pet if e.is_pet_critical)
        r_pet: Optional[float] = (
            round(critical_pet_count / valid_pet_count, 4) if valid_pet_count > 0 else None
        )

        # 2. E_norm - denominador: t_referencia_s (> 0), nunca silenciosamente 0
        t_ref = self.t_max_wait_s if t_referencia_s is None else t_referencia_s
        wait_times = [e.pedestrian_wait_time_s for e in valid_events]
        mean_wait_time = round(float(np.mean(wait_times)), 2)
        e_norm: Optional[float] = (
            round(min(1.0, mean_wait_time / t_ref), 4) if t_ref > 0 else None
        )

        # 3. D_faixa - denominador: eligible_events (> 0 garantido acima)
        non_yield_count = sum(1 for e in valid_events if not e.vehicle_yielded)
        d_faixa = round(non_yield_count / eligible_events, 4)

        ico = self.calculate_ico_normalized(r_pet, e_norm, d_faixa)
        ico_score = round(100.0 * ico, 2) if ico is not None else None
        risk_level = self.classify_risk(ico_score)
        status = "valido" if ico is not None else "indefinido"

        return {
            "video_id": video_id,
            "status": status,
            "total_crossings": total_crossings,
            "eligible_events": eligible_events,
            "valid_pet_count": valid_pet_count,
            "critical_pet_count": critical_pet_count,
            "r_pet": r_pet,
            "p_crit": r_pet,
            "mean_wait_time_s": mean_wait_time,
            "e_norm": e_norm,
            "non_yield_count": non_yield_count,
            "d_faixa": d_faixa,
            "ico": ico,
            "ico_score": ico_score,
            "risk_level": risk_level,
            "epistemic_note": EPISTEMIC_DISCLAIMER,
        }

    def evaluate_contract_c(self, json_path: Path) -> List[Dict[str, Any]]:
        """Carrega sessoes do Contrato C e computa os indicadores e o ICO por sessao."""
        raw_sessions = load_contract_c_sessions(json_path)
        summaries: List[Dict[str, Any]] = []

        for session in raw_sessions:
            video_id = session["video_id"]
            t_ref = session.get("t_referencia_s", self.t_max_wait_s)
            raw_events = session.get("events", [])
            explicit_eligible = session.get("eventos_elegiveis")

            # Se a sessao declarar explicitamente 0 eventos elegiveis, preserva esse estado
            if explicit_eligible == 0:
                events: List[ConflictEvent] = []
            else:
                events = [
                    ConflictEvent(
                        event_id=ev["event_id"],
                        pedestrian_track_id=ev["pedestrian_track_id"],
                        vehicle_track_id=ev.get("vehicle_track_id"),
                        roi_id=ev["roi_id"],
                        t_entry_pedestrian=ev["t_entry_pedestrian"],
                        t_exit_pedestrian=ev["t_exit_pedestrian"],
                        t_entry_vehicle=ev.get("t_entry_vehicle"),
                        pedestrian_wait_time_s=ev.get("pedestrian_wait_time_s", 0.0),
                        vehicle_yielded=ev.get("vehicle_yielded", True),
                        is_valid=ev.get("is_valid", True),
                        pet_critical_threshold_s=self.pet_critical_threshold_s,
                    )
                    for ev in raw_events
                ]

            summaries.append(self.aggregate_session(video_id=video_id, events=events, t_referencia_s=t_ref))

        return summaries

    def sensitivity_analysis(
        self,
        p_crit: float,
        e_norm: float,
        d_faixa: float,
        variations: Tuple[float, ...] = (-0.20, -0.10, 0.10, 0.20),
    ) -> List[Dict[str, Any]]:
        """Realiza analise de sensibilidade nos pesos (variacoes de +/-10% e +/-20%) para uma sessao."""
        base_score = self.calculate_from_rates(p_crit, e_norm, d_faixa)
        results = [{
            "variation": "0% (Base)",
            "w_pet": self.weights.w_pet,
            "w_wait": self.weights.w_wait,
            "w_yield": self.weights.w_yield,
            "ico_score": base_score,
            "risk_level": self.classify_risk(base_score),
        }]

        for delta in variations:
            new_w_pet = self.weights.w_pet * (1.0 + delta)
            remaining = 1.0 - new_w_pet
            sum_other = self.weights.w_wait + self.weights.w_yield
            if sum_other > 0:
                new_w_wait = remaining * (self.weights.w_wait / sum_other)
                new_w_yield = remaining * (self.weights.w_yield / sum_other)
            else:
                new_w_wait = remaining / 2
                new_w_yield = remaining / 2

            try:
                temp_weights = ICOWeights(
                    w_pet=new_w_pet,
                    w_wait=new_w_wait,
                    w_yield=new_w_yield,
                )
                score = self.calculate_from_rates(p_crit, e_norm, d_faixa, temp_weights)
                results.append({
                    "variation": f"{delta * 100:+.0f}% w_pet",
                    "w_pet": round(new_w_pet, 4),
                    "w_wait": round(new_w_wait, 4),
                    "w_yield": round(new_w_yield, 4),
                    "ico_score": score,
                    "risk_level": self.classify_risk(score),
                })
            except ValueError:
                continue

        return results

    @staticmethod
    def _redistribute_weights(base: ICOWeights, target_field: str, delta: float) -> Optional[ICOWeights]:
        """Varia um peso em `delta` (+/-10%, +/-20%) e redistribui proporcionalmente nos demais."""
        fields = ("w_pet", "w_wait", "w_yield")
        current = {f: getattr(base, f) for f in fields}
        new_target = current[target_field] * (1.0 + delta)
        if not (0.0 <= new_target <= 1.0):
            return None

        remaining = 1.0 - new_target
        others = [f for f in fields if f != target_field]
        sum_others = sum(current[f] for f in others)
        updated = {target_field: new_target}
        for f in others:
            updated[f] = remaining * (current[f] / sum_others) if sum_others > 0 else remaining / len(others)

        try:
            return ICOWeights(**updated)
        except ValueError:
            return None

    def sensitivity_analysis_sessions(
        self,
        session_summaries: List[Dict[str, Any]],
        variations: Tuple[float, ...] = (-0.20, -0.10, 0.10, 0.20),
    ) -> Dict[str, Any]:
        """Executa analise de sensibilidade (+/-10% e +/-20% em cada peso) e verifica mudanca de ranking."""
        valid_sessions = [s for s in session_summaries if s.get("ico") is not None]
        undefined_sessions = [s["video_id"] for s in session_summaries if s.get("ico") is None]

        def _rank_sessions(weights: ICOWeights) -> List[Tuple[str, float]]:
            scored = []
            for s in valid_sessions:
                ico = self.calculate_ico_normalized(s["r_pet"], s["e_norm"], s["d_faixa"], weights=weights)
                assert ico is not None
                scored.append((s["video_id"], ico))
            scored.sort(key=lambda item: (-item[1], item[0]))
            return scored

        base_scored = _rank_sessions(self.weights)
        base_ranking = [vid for vid, _ in base_scored]

        scenarios: List[Dict[str, Any]] = []
        any_ranking_change = False

        for target_field in ("w_pet", "w_wait", "w_yield"):
            for delta in variations:
                varied_weights = self._redistribute_weights(self.weights, target_field, delta)
                if varied_weights is None:
                    continue
                scored = _rank_sessions(varied_weights)
                ranking = [vid for vid, _ in scored]
                ranking_changed = ranking != base_ranking
                if ranking_changed:
                    any_ranking_change = True

                scenarios.append({
                    "parameter": target_field,
                    "variation": f"{delta * 100:+.0f}%",
                    "w_pet": round(varied_weights.w_pet, 4),
                    "w_wait": round(varied_weights.w_wait, 4),
                    "w_yield": round(varied_weights.w_yield, 4),
                    "scores": {vid: score for vid, score in scored},
                    "ranking": ranking,
                    "ranking_changed": ranking_changed,
                })

        return {
            "base_ranking": base_ranking,
            "base_scores": {vid: score for vid, score in base_scored},
            "excluded_undefined_sessions": undefined_sessions,
            "scenarios": scenarios,
            "any_ranking_change": any_ranking_change,
        }


def format_ico_markdown(
    summaries: List[Dict[str, Any]],
    sensitivity_result: Dict[str, Any],
) -> str:
    """Formata relatorio completo do ICO e sensibilidade em Markdown."""
    lines = [
        "# Relatório de Priorização Técnica — Índice de Conflito Observacional (ICO)",
        "",
        f"> **Nota Epistêmica:** {EPISTEMIC_DISCLAIMER}",
        "",
        "## 1. Indicadores por Sessão",
        "",
        "| Sessão (`video_id`) | Elegíveis | $R_{\\text{PET}}$ | $E_{\\text{norm}}$ | $D_{\\text{faixa}}$ | ICO (0-1) | ICO (0-100) | Faixa |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['video_id']} | {s['eligible_events']} | "
            f"{_fmt_ico(s['r_pet'])} | {_fmt_ico(s['e_norm'])} | {_fmt_ico(s['d_faixa'])} | "
            f"{_fmt_ico(s['ico'])} | {_fmt_ico(s['ico_score'], 2)} | {s['risk_level']} |"
        )

    lines.extend([
        "",
        "## 2. Análise de Sensibilidade dos Pesos (±10% e ±20%)",
        "",
        f"- **Ranking Base (sessões válidas):** `{' > '.join(sensitivity_result['base_ranking']) or 'N/A'}`",
        f"- **Sessões indefinidas excluídas do ranking (`N/A`):** `{', '.join(sensitivity_result['excluded_undefined_sessions']) or 'nenhuma'}`",
        f"- **Houve alteração de ordenação em algum cenário?** `{'Sim' if sensitivity_result['any_ranking_change'] else 'Não'}`",
        "",
        "| Parâmetro | Variação | $w_{\\text{PET}}$ | $w_{\\text{espera}}$ | $w_{\\text{faixa}}$ | Ranking | Alterou Ordem? |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for sc in sensitivity_result["scenarios"]:
        ranking_str = " > ".join(sc["ranking"]) if sc["ranking"] else "N/A"
        lines.append(
            f"| `{sc['parameter']}` | {sc['variation']} | {sc['w_pet']:.4f} | {sc['w_wait']:.4f} | {sc['w_yield']:.4f} | "
            f"{ranking_str} | {'Sim' if sc['ranking_changed'] else 'Não'} |"
        )

    lines.append("")
    return "\n".join(lines)


def export_ico_reports(
    summaries: List[Dict[str, Any]],
    sensitivity_result: Dict[str, Any],
    output_dir: Path,
    prefix: str = "ico_evaluation",
) -> Tuple[Path, Path]:
    """Exporta relatorio ICO e analise de sensibilidade em Markdown (.md) e CSV (.csv)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{prefix}.md"
    csv_path = output_dir / f"{prefix}.csv"

    md_path.write_text(format_ico_markdown(summaries, sensitivity_result), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow([
            "video_id", "status", "eligible_events", "valid_pet_count", "critical_pet_count",
            "r_pet", "mean_wait_time_s", "e_norm", "non_yield_count", "d_faixa",
            "ico", "ico_score", "risk_level",
        ])
        for s in summaries:
            writer.writerow([
                s["video_id"],
                s["status"],
                s["eligible_events"],
                s["valid_pet_count"],
                s["critical_pet_count"],
                _fmt_ico(s["r_pet"]),
                _fmt_ico(s["mean_wait_time_s"], 2),
                _fmt_ico(s["e_norm"]),
                s["non_yield_count"],
                _fmt_ico(s["d_faixa"]),
                _fmt_ico(s["ico"]),
                _fmt_ico(s["ico_score"], 2),
                s["risk_level"],
            ])

    return md_path, csv_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do modulo de decisao ICO."""
    parser = argparse.ArgumentParser(
        description="Calcula o Indice de Conflito Observacional (ICO) a partir do Contrato C."
    )
    parser.add_argument("--input", type=Path, required=True, help="Caminho do arquivo JSON no formato do Contrato C")
    parser.add_argument("--out", type=Path, default=Path("reports/evaluation"), help="Diretorio de saida dos relatorios")
    parser.add_argument("--prefix", type=str, default="ico_evaluation", help="Prefixo dos arquivos exportados")

    args = parser.parse_args(argv)
    calc = ICOCalculator()
    summaries = calc.evaluate_contract_c(args.input)
    sensitivity = calc.sensitivity_analysis_sessions(summaries)
    md_path, csv_path = export_ico_reports(summaries, sensitivity, output_dir=args.out, prefix=args.prefix)

    print(format_ico_markdown(summaries, sensitivity))
    print(f"Relatorios exportados:\n- Markdown: {md_path}\n- CSV:      {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
