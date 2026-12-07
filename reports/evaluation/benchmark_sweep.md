# Diagnóstico de Predições sem Ground Truth (`AUDIT_ONLY`)

- **Modo:** `AUDIT_ONLY`
- **Predições Auditadas:** `data\predictions\yolo_baseline` (153 arquivos | 825 caixas brutas)

## 1. Sobrevivência por Corte de Confiança e Classe

| Corte Confiança | Classe | Caixas Sobreviventes | Área Média Normalizada | Confiança Média |
|---:|---|---:|---:|---:|
| 0.10 | `person` | 674 | 0.054091 | 0.6161 |
| 0.10 | `bicycle` | 0 | N/A | N/A |
| 0.10 | `car` | 142 | 0.011461 | 0.5766 |
| 0.10 | `motorcycle` | 0 | N/A | N/A |
| 0.10 | `bus` | 8 | 0.069341 | 0.4138 |
| 0.10 | `truck` | 1 | 0.006128 | 0.3469 |
| 0.15 | `person` | 674 | 0.054091 | 0.6161 |
| 0.15 | `bicycle` | 0 | N/A | N/A |
| 0.15 | `car` | 142 | 0.011461 | 0.5766 |
| 0.15 | `motorcycle` | 0 | N/A | N/A |
| 0.15 | `bus` | 8 | 0.069341 | 0.4138 |
| 0.15 | `truck` | 1 | 0.006128 | 0.3469 |
| 0.25 | `person` | 674 | 0.054091 | 0.6161 |
| 0.25 | `bicycle` | 0 | N/A | N/A |
| 0.25 | `car` | 142 | 0.011461 | 0.5766 |
| 0.25 | `motorcycle` | 0 | N/A | N/A |
| 0.25 | `bus` | 8 | 0.069341 | 0.4138 |
| 0.25 | `truck` | 1 | 0.006128 | 0.3469 |
| 0.35 | `person` | 633 | 0.055418 | 0.6363 |
| 0.35 | `bicycle` | 0 | N/A | N/A |
| 0.35 | `car` | 123 | 0.012663 | 0.6166 |
| 0.35 | `motorcycle` | 0 | N/A | N/A |
| 0.35 | `bus` | 3 | 0.174820 | 0.6065 |
| 0.35 | `truck` | 0 | N/A | N/A |
| 0.50 | `person` | 495 | 0.061788 | 0.6928 |
| 0.50 | `bicycle` | 0 | N/A | N/A |
| 0.50 | `car` | 83 | 0.016679 | 0.7121 |
| 0.50 | `motorcycle` | 0 | N/A | N/A |
| 0.50 | `bus` | 2 | 0.259308 | 0.7271 |
| 0.50 | `truck` | 0 | N/A | N/A |

## 2. Distribuição por Faixa de Confiança

| Faixa de Confiança | Total Caixas | Área Média Norm. | person | bicycle | car | motorcycle | bus | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0.00, 0.10)` | 0 | N/A | 0 | 0 | 0 | 0 | 0 | 0 |
| `[0.10, 0.15)` | 0 | N/A | 0 | 0 | 0 | 0 | 0 | 0 |
| `[0.15, 0.25)` | 0 | N/A | 0 | 0 | 0 | 0 | 0 | 0 |
| `[0.25, 0.35)` | 66 | 0.022485 | 41 | 0 | 19 | 0 | 5 | 1 |
| `[0.35, 0.50)` | 179 | 0.026111 | 138 | 0 | 40 | 0 | 1 | 0 |
| `[0.50, 1.00]` | 580 | 0.056014 | 495 | 0 | 83 | 0 | 2 | 0 |
