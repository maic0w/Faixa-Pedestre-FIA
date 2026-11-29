# Benchmark de Decisão e Sensibilidade — Índice de Conflito Observacional (ICO)

> **Nota Epistêmica:** O Índice de Conflito Observacional (ICO) é um indicador observacional de suporte à priorização técnica de vistorias viárias (SMTT) e não representa estimativa de probabilidade absoluta de colisão nem previsão individual de sinistro.

- **Entrada Contrato C:** `tests\fixtures\mock_contrato_c.json`
- **Validação contra Schema (`contract_c_event.json`):** `VÁLIDO`
- **Perturbações Avaliadas:** `-20%, -10%, +10%, +20%`

## 1. Matriz de Resultados por Sessão

| Sessão (`video_id`) | Status | Elegíveis | $R_{\text{PET}}$ | $E_{\text{norm}}$ | $D_{\text{faixa}}$ | ICO (0–1) | ICO (0–100) | Faixa | Rank Base |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `sessao_critica_av_beira_mar` | `valido` | 5 | 0.8000 | 0.8000 | 0.8000 | 0.8000 | 80.00 | Crítico | 1 |
| `sessao_moderada_av_hermes_fontes` | `valido` | 4 | 0.2500 | 0.7000 | 0.7500 | 0.4875 | 48.75 | Moderado | 2 |
| `sessao_sem_eventos_rua_estancia` | `indefinido` | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 2. Estabilidade do Ranking sob Perturbações de Pesos

- **Ranking Base:** `sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes`
- **Sessões indefinidas excluídas do ranking (`N/A`):** `sessao_sem_eventos_rua_estancia`
- **Estabilidade Global:** `ESTÁVEL (ranking preservado em todos os cenários)`

| Parâmetro | Perturbação | $w_{\text{PET}}$ | $w_{\text{espera}}$ | $w_{\text{faixa}}$ | Ranking Resultante | Alterou Ranking? |
|---|---:|---:|---:|---:|---|---|
| `w_pet` | -20% | 0.4000 | 0.3000 | 0.3000 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_pet` | -10% | 0.4500 | 0.2750 | 0.2750 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_pet` | +10% | 0.5500 | 0.2250 | 0.2250 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_pet` | +20% | 0.6000 | 0.2000 | 0.2000 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_wait` | -20% | 0.5333 | 0.2000 | 0.2667 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_wait` | -10% | 0.5167 | 0.2250 | 0.2583 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_wait` | +10% | 0.4833 | 0.2750 | 0.2417 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_wait` | +20% | 0.4667 | 0.3000 | 0.2333 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_yield` | -20% | 0.5333 | 0.2667 | 0.2000 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_yield` | -10% | 0.5167 | 0.2583 | 0.2250 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_yield` | +10% | 0.4833 | 0.2417 | 0.2750 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
| `w_yield` | +20% | 0.4667 | 0.2333 | 0.3000 | sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes | Não |
