# Resumo Executivo Consolidado — Checkpoint 4 (PedestrianConflict-SE)

> **Nota Epistêmica:** O Índice de Conflito Observacional (ICO) é um indicador observacional de suporte à priorização técnica de vistorias viárias (SMTT) e não representa estimativa de probabilidade absoluta de colisão nem previsão individual de sinistro.

## Status dos Artefatos (Dados Reais vs. Fixtures)

| Etapa / Artefato | Origem dos Dados | Status | Detalhe |
|---|---|---|---|
| Quadros extraídos (`data\raw\frames`) | **Dados Reais** | `OK` | `153` imagens encontradas |
| Predições YOLO (`data\predictions\yolo_baseline`) | **Dados Reais** | `OK` | `153` arquivos `.txt` exportados |
| Vídeo Demo (`reports\demo\pedestrian_conflict_demo.mp4`) | **Dados Reais** | `OK` | Renderizado com ByteTrack + ancoragem no solo |
| Benchmark Latência CPU | **Dados Reais** | `OK` | Reaproveitado de `reports\evaluation\benchmark_latency.csv` |
| Ground Truth (`data/annotations/`) | **Pendente de Rotulagem** | `AUDIT_ONLY` | Auditoria executada sobre as predições reais brutas |
| Contrato C & Escore ICO (`tests\fixtures\mock_contrato_c.json`) | **Fixture Validada** | `OK (Schema Válido)` | Aguardando Contrato C de eventos reais de vídeo |

## Tabela 1 — Auditoria de Predições Brutas sem Ground Truth (`AUDIT_ONLY`, corte `conf >= 0.25`)

- **Total de arquivos auditados:** `153` | **Caixas brutas totais:** `825`

| Classe COCO | Caixas Sobreviventes (`conf >= 0.25`) | Área Média Normalizada | Confiança Média |
|---|---:|---:|---:|
| `person` | 674 | 0.054091 | 0.6161 |
| `bicycle` | 0 | N/A | N/A |
| `car` | 142 | 0.011461 | 0.5766 |
| `motorcycle` | 0 | N/A | N/A |
| `bus` | 8 | 0.069341 | 0.4138 |
| `truck` | 1 | 0.006128 | 0.3469 |

## Tabela 2 — Trade-off Computacional em CPU (`yolo26n` + `yolo11n`)

| Resolução (`imgsz`) | Status | Medidos | Pedestre (ms) | Veículo (ms) | Média Total (ms) | P95 (ms) | FPS | Custo Rel. Duplo |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 640 px | `OK` | 50 | 79.333 | 77.102 | 156.434 | 186.183 | 6.39 | 1.972x |
| 960 px | `OK` | 50 | 121.766 | 121.602 | 243.368 | 273.230 | 4.11 | 1.999x |

- **Razão de latência `960 px / 640 px`:** `1.56x`

## Tabela 3 — Índice de Conflito Observacional (ICO) e Sensibilidade de Pesos

| Sessão (`video_id`) | Status | Elegíveis | $R_{\text{PET}}$ | $E_{\text{norm}}$ | $D_{\text{faixa}}$ | ICO (0–100) | Faixa Observacional | Rank Base |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `sessao_critica_av_beira_mar` | `valido` | 5 | 0.8000 | 0.8000 | 0.8000 | 80.00 | Crítico | 1 |
| `sessao_moderada_av_hermes_fontes` | `valido` | 4 | 0.2500 | 0.7000 | 0.7500 | 48.75 | Moderado | 2 |
| `sessao_sem_eventos_rua_estancia` | `indefinido` | 0 | N/A | N/A | N/A | N/A | N/A | N/A |

- **Ranking Base (sessões válidas):** `sessao_critica_av_beira_mar > sessao_moderada_av_hermes_fontes`
- **Sessões indefinidas excluídas (`N/A`):** `sessao_sem_eventos_rua_estancia`
- **Estabilidade sob perturbações (`±10%` e `±20%` em 12 cenários):** `ESTÁVEL (ranking inalterado)`

> *Enquadramento Epistêmico:* O Índice de Conflito Observacional (ICO) é um indicador observacional de suporte à priorização técnica de vistorias viárias (SMTT) e não representa estimativa de probabilidade absoluta de colisão nem previsão individual de sinistro.
