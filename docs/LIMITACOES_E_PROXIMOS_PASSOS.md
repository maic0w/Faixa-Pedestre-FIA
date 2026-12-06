# Limitações Metodológicas e Próximos Passos (Pós-Checkpoint 4)

**Projeto:** PedestrianConflict-SE  
**Disciplina:** Fundamentos de Inteligência Artificial (DCOMP/UFS)  
**Escopo do Documento:** Registro transparente das premissas experimentais, gargalos observados no Checkpoint 4 e plano de evolução para a etapa final.

---

## 1. Operação em Modo Pré-Treinado (Zero-Shot COCO)

Nesta fase, os detectores do pipeline (`yolo26n.pt` para `person` e `yolo11n.pt` para `bicycle`, `car`, `motorcycle`, `bus` e `truck`) operam exclusivamente com **pesos pré-treinados no dataset COCO** (*zero-shot* sobre o domínio urbano analisado), sem ajuste fino (*fine-tuning*) prévio.

**Justificativa técnica:**
* Estabelecer uma linha de base (*baseline*) limpa, auditável e reproduzível para mensurar o poder de generalização fora da caixa antes de investir esforço computacional e de rotulagem em treinamento supervisionado.
* Separar o limiar operacional de rastreamento (`conf=0.10` no BoT-SORT/ByteTrack para tolerar oclusões parciais) do limiar de avaliação quantitativa pura (`conf=0.25`), evitando distorções artificiais na contagem de falsos positivos.

---

## 2. Limitação de Dados, Liberação de Filmagens e Evidências Empíricas

O projeto depende da liberação institucional ou aquisição autorizada de novos trechos de vídeo de trânsito em Aracaju/SE para compor conjuntos independentes de treino, validação e teste (evitando vazamento temporal entre quadros contíguos de uma mesma gravação).

**Impactos observados na amostra piloto de 153 quadros (`conf >= 0.25`, `imgsz = 640`):**
1. **Desbalanceamento e ausência de micromobilidade (`0` detecções):** na auditoria real das **825 caixas** exportadas em [`data/predictions/yolo_baseline/`](file:///c:/Users/rs281/Documents/PROJETOS_26/Faixa-Pedestre-FIA/data/predictions/yolo_baseline), o detector identificou `674 person`, `142 car`, `8 bus` e `1 truck`, porém registrou **0 detecções de `bicycle` e `motorcycle`** na resolução `640 px` com `conf >= 0.25` — seja por sub-representação na cena ou perda de recall em objetos menores/parcialmente ocluídos em ângulo noturno/oblíquo.
2. **Pendência de Ground Truth completo:** enquanto a rotulagem dos 153 quadros no CVAT não é finalizada, a avaliação de detecção opera no modo diagnóstico `AUDIT_ONLY`, utilizando o utilitário estratificado [`src/evaluation/prepare_pilot_subset.py`](../src/evaluation/prepare_pilot_subset.py) (~31 quadros com `step=5`) como contingência imediata para destravar métricas reais (`TP`, `FP`, `FN`, Precisão, Revocação e $F_1$-Score).
3. **Custo computacional do modelo duplo em CPU:** o profiler empírico ([`reports/evaluation/benchmark_latency.md`](../reports/evaluation/benchmark_latency.md)) registrou **`156.43 ms/frame` (`6.39 FPS`)** em `640 px` e **`243.37 ms/frame` (`4.11 FPS`)** em `960 px` (razão de `1.56x` e sobrecusto do modelo duplo de **`1.97x–2.00x`**). Logo, o sistema não reivindica execução em tempo real sem aceleração por GPU, posicionando-se estritamente como ferramenta de análise em lote/offline.
4. **Contrato C em fixture validada:** o módulo de decisão do **Índice de Conflito Observacional (ICO)** e sua análise de sensibilidade (`±10%` e `±20%`) já estão validados sobre schema oficial com dados simulados (`mock_contrato_c.json`), mantendo o enquadramento estritamente observacional para priorização técnica de vistorias da SMTT (sem estimar probabilidade absoluta de colisão).

---

## 3. Roadmap Pós-Checkpoint 4

1. **Fechamento do Ground Truth Piloto e Completo (`data/annotations/`):**
   * Rotular primeiro o lote estratificado de ~31 quadros (`piloto_30`) no CVAT para obter a primeira matriz real de `IoU >= 0.50` no `benchmark_sweep.py`, e em seguida concluir os 153 quadros.
2. **Calibração de Homografia Planar com Erro Medido:**
   * Registrar matriz $H$ ($3 \times 3$) sobre pontos físicos conhecidos da via para ao menos um trecho calibrado, medir o erro de reprojeção e integrar estritamente o ponto de contato inferior central $(u = (x_1+x_2)/2, v = y_2)$.
3. **Ingestão do Contrato C Real:**
   * Conectar as trajetórias do rastreador às ROIs poligonais (faixa de pedestres e zona de espera na calçada) para produzir `PET`, tempo de espera normalizado ($E_{\text{norm}}$) e taxa de não-cedência ($D_{\text{faixa}}$) reais para o `benchmark_ico.py`.
4. **Fine-Tuning Supervisionado e Unificação do Detector:**
   * Assim que o lote completo de vídeos autorizados estiver disponível (com divisão por sessão/local, nunca por quadros aleatórios), realizar *fine-tuning* focado em **micromobilidade (`bicycle` / `motorcycle`) e oclusões**, além de consolidar os dois modelos em um único detector multiclasse para eliminar o overhead de `~2x` em inferência.
