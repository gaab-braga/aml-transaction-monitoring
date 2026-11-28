# aml-transaction-monitoring: detecção de lavagem de dinheiro com XGBoost

[![Tests](https://github.com/gaab-braga/aml-transaction-monitoring/actions/workflows/test.yml/badge.svg)](https://github.com/gaab-braga/aml-transaction-monitoring/actions/workflows/test.yml)
[![Docker Build](https://github.com/gaab-braga/aml-transaction-monitoring/actions/workflows/docker.yml/badge.svg)](https://github.com/gaab-braga/aml-transaction-monitoring/actions/workflows/docker.yml)

Modelo que dá um score de risco para cada transação bancária e marca as que parecem lavagem de dinheiro. O projeto começou em notebooks e depois virou código em `src/`, com API, linha de comando, testes e imagem Docker.

A base é a IBM AML HI-Small (dados sintéticos): 5.078.336 transações, das quais 0,10% são lavagem (`artifacts/sampling_report.json`).

## Resultado

Os números da versão anterior tinham **vazamento de dados** (data leakage): o modelo usava, nas features, informação do próprio período de teste. A seção [Vazamento de dados](#vazamento-de-dados) explica o que estava errado e como foi medido. A tabela compara as duas versões no **mesmo teste**: as 1.015.668 transações mais recentes, com 1.797 lavagens (0,18%).

| Métrica no teste | Antes (com vazamento) | Depois (sem vazamento) | O que quer dizer |
|---|---|---|---|
| **PR-AUC** | 0,389 | **0,090** | Métrica principal. Resume quantos alertas são lavagem de verdade em cada nível de cobertura. Chutar ao acaso dá 0,0018 (a taxa de lavagem do teste). |
| ROC-AUC | 0,953 | 0,823 | Mede se o modelo põe lavagem acima de transação normal. Com classe tão rara fica alta mesmo com muitos alertas falsos, por isso não é a principal. |
| Precisão nos 100 maiores scores | 0,98 | 0,81 | Das 100 transações com score mais alto, 81 eram lavagem. |
| Precisão nos 500 maiores scores | 0,84 | 0,32 | Nas 500 primeiras, 159 eram lavagem. |
| Recall com 5% de falso positivo | 0,81 | 0,42 | Marcando 5% das transações legítimas (cerca de 50 mil alertas falsos), o modelo acha 42% da lavagem. |

- **Antes**: previsões salvas em `artifacts/tabular_predictions.csv` (notebook 03).
- **Depois**: previsões salvas em [`artifacts/leakfree/test_predictions.csv.gz`](artifacts/leakfree/test_predictions.csv.gz) e métricas em [`artifacts/leakfree/metrics.json`](artifacts/leakfree/metrics.json), geradas por `scripts/train_leakfree.py`.
- As duas colunas saem de `python scripts/recompute_metrics.py`, que recalcula tudo a partir das previsões e falha se algum número não bater com o JSON.

**Divisão do tempo.** Treino = 70% mais antigos (até 07/09 14h55). Validação = 10% seguintes (até 08/09 16h12): serve para parada antecipada, calibração e escolha do limiar. Teste = 20% mais recentes (até 18/09), o mesmo corte da versão anterior. O teste não é usado para nenhuma escolha.

**Limiar de alerta.** O limiar que minimiza o custo (50 por alerta falso, 5.000 por lavagem perdida, como no notebook 04) foi escolhido na validação: 0,0114 na probabilidade calibrada. No teste ele gera 11.139 alertas, com 440 lavagens (precisão de 4,0%, recall de 24,5%).

**Sem a cauda do teste.** Depois de 10/09 a base tem só 1.108 transações, e 655 delas são lavagem (59%): são continuações de padrões que já tinham começado. Todas caem no teste. Sem essas transações, a PR-AUC fica em 0,268 (antes) e 0,077 (depois). A cauda inflava bastante o número antigo: metade dos 100 maiores scores do modelo antigo estava nela.

Modelo: XGBoost com os mesmos hiperparâmetros da versão anterior (`max_depth=12`, até 760 árvores, `scale_pos_weight` de cerca de 1.244) e 38 features. Detalhes no [model card](artifacts/model_card.json).

## Vazamento de dados

Vazamento é quando o modelo aprende com informação que não existiria no momento de decidir. Aqui, as features do teste "sabiam" o que as contas fariam até o fim da base. Legenda: ✅ provado · 🔶 hipótese · ❓ aberto.

1. ✅ **Contagens com a base inteira.** O arquivo de features (`features_with_patterns.parquet`) vinha de um notebook apagado do repositório (`notebooks/02_FeatureEngineering_e_Pipelines.ipynb`, recuperável com `git show 2b67484^:notebooks/02_FeatureEngineering_e_Pipelines.ipynb`). Ele contava, com treino e teste juntos, quantos destinos e remetentes cada conta tinha (`fan_out_degree`, `fan_in_degree`, `account_out_degree`, `source_degree` e parecidas) e o tamanho de cada banco (`from_bank_frequency`, `to_bank_frequency`). A média e o desvio do valor de cada tipo de padrão de lavagem (`amount_zscore_*`) vinham de `HI-Small_Patterns.txt`, a lista das lavagens, inclusive as do teste. As 10 features mais importantes do modelo antigo (`artifacts/feature_importance.csv`) eram todas dessas contagens.
2. ✅ **Timestamp e IDs como features.** `timestamp` (convertido em número), `from_bank`, `to_bank`, `Bank ID` e `Bank ID_to` estavam entre as 44 features.
3. ✅ **SHAP de outro modelo.** O notebook 05 não achou os dados e treinou um modelo novo sobre a tabela de contas (518.581 linhas, 5 colunas). Por isso o relatório apontava `Bank ID`, `Entity ID` e `Account Number`. O SHAP foi refeito sobre o modelo sem vazamento: [`artifacts/leakfree/shap_importance.json`](artifacts/leakfree/shap_importance.json) e [`artifacts/interpretability_report.json`](artifacts/interpretability_report.json).
4. ✅ **Calibração e limiar no próprio teste.** O notebook 04 ajustou a calibração em 20% do teste e escolheu o limiar nos outros 80%, onde mediu as métricas. Agora as duas coisas usam só a validação, que vem antes do teste.
5. ✅ **Validação cruzada do Optuna × teste.** O melhor trial do XGBoost no Optuna teve PR-AUC média de 0,196 nas 5 dobras, contra 0,389 no teste. `scripts/explain_cv_gap.py` refez essa validação cruzada com as mesmas features e chegou a 0,193. A média esconde dobras muito diferentes: 0,007 · 0,023 · 0,264 · 0,294 · 0,376 ([`cv_gap.json`](artifacts/leakfree/cv_gap.json)). As duas primeiras dobras treinam com 147 e 425 lavagens, e a segunda para logo na primeira árvore. A última dobra, que treina com 3,4 milhões de transações, dá 0,376, perto do teste. Some a isso a cauda, que só existe no teste.
6. ✅ **API, Docker, drift e robustez.** Ver [Limitações](#limitações). O drift foi corrigido: `AMLMonitor.set_reference(X_treino)` passa a comparar cada lote com a distribuição do treino (PSI, índice de estabilidade de população).

**Como a correção funciona** (`src/features/leakage_safe.py`):

- Contagens e frequência de banco são "aprendidas" só no treino e aplicadas à validação e ao teste. Conta que só aparece depois do treino recebe 0.
- A média e o desvio dos padrões de lavagem usam só padrões até o fim do treino.
- As janelas de 7 e 30 dias e das últimas 3 transações só olham o passado da conta (já era assim antes).
- Timestamp e IDs saem das features. Ficam 38 das 44.

**Quanto pesava o vazamento.** O mesmo código, com e sem vazamento, no mesmo teste:

| Variante | Features | Treino | PR-AUC | ROC-AUC | Precisão top 100 | Recall a 5% FP |
|---|---|---|---|---|---|---|
| Versão anterior (artefato salvo) | com vazamento | 80% | 0,389 | 0,953 | 0,98 | 0,81 |
| Reprodução da versão anterior (`old_repro`) | com vazamento | 80% | 0,395 | 0,948 | 0,99 | 0,81 |
| Só sem o vazamento (`safe_80`) | sem vazamento | 80% | 0,114 | 0,849 | 0,92 | 0,46 |
| Com vazamento, protocolo novo (`leaky_70`) | com vazamento | 70% + validação | 0,338 | 0,945 | 0,98 | 0,75 |
| **Modelo atual (`safe`)** | sem vazamento | 70% + validação | **0,090** | 0,823 | 0,81 | 0,42 |

A reprodução bate com o artefato antigo (0,395 × 0,389), então o pipeline foi reconstruído com fidelidade. Mudando só as features, a PR-AUC cai de 0,395 para 0,114. O modelo atual usa 70% para treinar, porque precisa de uma validação antes do teste para calibrar e escolher o limiar. Por isso fica abaixo do `safe_80`.

**Testes que reprovam se o vazamento voltar** (`tests/test_leakage.py`, 9 testes). Eles foram rodados contra quatro versões sabotadas do código: contagens com a base inteira (4 falhas), padrões com todos os rótulos (1 falha), janelas olhando o futuro (1 falha) e timestamp de volta (7 falhas).

### Sobre a comparação com GNN

Uma versão anterior deste README dizia que o XGBoost tinha F1 "235 vezes" o benchmark de GNN da IBM. Isso estava errado:

- O F1 = 0,0012 em `artifacts/gnn_comparison_results.json` é de uma reprodução minha da arquitetura Multi-GNN (código em `benchmark/Multi-GNN`). Essa reprodução não funcionou. Não é um resultado publicado pela IBM.
- Outra rodada de GNN (`models/multignn/outputs/final_metrics.json`) avaliou 4.572 nós do grafo, não transações. Os números não são comparáveis com os do XGBoost.

Por isso o projeto não traz comparação com GNN.

### Outros artefatos com números diferentes

A pasta `artifacts/` guarda saídas de várias rodadas. Valem só os arquivos de `artifacts/leakfree/`, o model card e o `interpretability_report.json`.

| Arquivo | PR-AUC | Situação |
|---|---|---|
| `competition_results.json`, `tabular_predictions.csv` | 0,389 | Versão anterior, com vazamento. Mantidos como o "antes" da tabela. |
| `final_evaluation_results.json` | 0,219 | Outro XGBoost (`n_estimators=200`). As previsões não foram salvas, não dá para recalcular. |
| `calibration_results.json`, `calibrated_predictions.csv` | 0,369 | Calibração e limiar ajustados no próprio teste. Inválido. |
| `feature_importance_shap.csv`, `shap_plots/` | — | SHAP do modelo refeito sobre a tabela de contas. Inválido. |
| `robustness_report.json` | — | Vazio: os ataques não acharam as features (`attacked_features: []`). |
| `error_analysis_report.json`, `feature_importance.csv` | — | Do modelo com vazamento. |

Os notebooks 03, 04 e 05 ficam como registro histórico, com um aviso no topo. Eles não rodam mais: o arquivo de features que leem não está no repositório.

## Estrutura

```
entrypoints/   API (FastAPI), linha de comando (Typer) e processamento em lote
src/           código do pipeline: dados, features, modelo, monitoramento
               src/features/leakage_safe.py: features sem vazamento
notebooks/     01 EDA · 02 GNN · 03 competição de modelos · 04 calibração · 05 SHAP · 06 robustez · 07 resumo
artifacts/     métricas, gráficos e previsões das rodadas (artifacts/leakfree/: modelo atual)
benchmark/     código da reprodução Multi-GNN
scripts/       train_leakfree.py (treino e avaliação) · recompute_metrics.py (confere os números)
               explain_cv_gap.py (validação cruzada antiga refeita)
tests/         testes com pytest
```

## Como rodar

```bash
pip install -r requirements.txt
pytest tests/
```

Os testes da API e do lote treinam antes um XGBoost pequeno com dados sintéticos (`tests/conftest.py`). Esse modelo só confere o formato das respostas; ele não é o modelo avaliado acima.

Recalcular as métricas do README a partir das previsões salvas:

```bash
git lfs pull --include="artifacts/tabular_predictions.csv"   # só para a coluna "antes"
python scripts/recompute_metrics.py
```

Treinar de novo (base bruta no Git LFS, cerca de 50 minutos com 12 núcleos e 16 GB de RAM):

```bash
git lfs pull --include="data/raw/HI-Small_Trans.csv"
python scripts/train_leakfree.py            # todas as variantes da tabela
python scripts/train_leakfree.py --variants safe
python scripts/explain_cv_gap.py           # validação cruzada antiga refeita
```

O modelo treinado fica em `models/leakfree_xgb.pkl` (fora do git, cerca de 20 MB).

API com Docker:

```bash
docker build -t aml-project .
docker run -p 8000:8000 aml-project
curl http://localhost:8000/health
```

A imagem não traz modelo treinado (`models/*.pkl` fica fora do git). Sem ele, `/health` responde `"model_loaded": false` e `/predict` devolve 503. Com um modelo em `models/model.pkl`:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amount": 1500.0, "payment_format": 2, "hour": 14, "day_of_week": 3, "transaction_count": 5}'
# resposta: {"prediction": 0 ou 1, "probability": entre 0 e 1, "risk_level": "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"}
```

`amount` e `payment_format` são obrigatórios. Os outros campos, se faltarem, vão como vazios (NaN) para o modelo. `/predict/batch` recebe `{"transactions": [...]}` e devolve `{"predictions": [...]}`.

Os dados brutos (`data/`) estão no Git LFS. Para clonar sem baixá-los:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/gaab-braga/aml-transaction-monitoring.git
```

## Limitações

- Uma única divisão temporal de teste. Não há medição em produção.
- Base sintética. O desempenho em dados reais não foi medido.
- ❓ A PR-AUC cai de 0,147 na validação para 0,090 no teste (0,077 sem a cauda). A causa não foi isolada. Contas novas não explicam: a fatia de lavagens com conta de origem nunca vista no treino é a mesma nos dois (cerca de 6%).
- 🔶 Os hiperparâmetros são os da versão anterior, achados pelo Optuna com features vazadas. Uma busca nova, só com a validação, pode mudar os números.
- 🔶 As contagens poderiam ser calculadas até o momento de cada transação, em vez de paradas no fim do treino. Isso é permitido (só usa o passado) e talvez recupere parte do desempenho. Não foi testado.
- A API recebe 5 campos (`amount`, `payment_format`, `hour`, `day_of_week`, `transaction_count`) e não calcula as 38 features do modelo atual. O modelo sem vazamento não é servido pela API.
- A imagem Docker não traz modelo.
- `artifacts/robustness_report.json` está vazio (ver tabela acima). A robustez do modelo atual não foi avaliada.
- O SHAP usa 3.000 transações aleatórias do teste e as 1.797 lavagens, não o teste inteiro.

## Licença

Apache 2.0. Ver [LICENSE](LICENSE).
