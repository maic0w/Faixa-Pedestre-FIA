# Relatório Quantitativo de Avaliação de Detecção

- **Limiar de IoU (`--iou`):** `0.50`
- **Limiar de Confiança (`--conf`):** `0.25`
- **Quadros Avaliados:** `5` (quadros vazios no GT: `1`)
- **Ground Truth:** `tests\fixtures\mock_gt_labels`
- **Predições:** `tests\fixtures\mock_pred_labels`

## Métricas por Classe

| Classe         |   TP |   FP |   FN |  Precisão | Revocação |  F1-Score |
|----------------|------|------|------|-----------|-----------|-----------|
| person         |    3 |    3 |    1 |    0.5000 |    0.7500 |    0.6000 |
| bicycle        |    1 |    0 |    0 |    1.0000 |    1.0000 |    1.0000 |
| car            |    2 |    2 |    0 |    0.5000 |    1.0000 |    0.6667 |
| motorcycle     |    0 |    0 |    1 |       N/A |    0.0000 |       N/A |
| bus            |    1 |    0 |    1 |    1.0000 |    0.5000 |    0.6667 |
| truck          |    1 |    0 |    0 |    1.0000 |    1.0000 |    1.0000 |
|----------------|------|------|------|-----------|-----------|-----------|
| [Micro Avg]    |    8 |    5 |    3 |    0.6154 |    0.7273 |    0.6667 |
| [Macro Avg]    |    - |    - |    - |    0.8000 |    0.7083 |    0.7867 |

> **Nota Metodológica:** Pareamento guloso 1-para-1 por classe em ordem decrescente de confiança. Divisões por zero são registradas explicitamente como `N/A`.
