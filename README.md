# 🔮 Modelo preditivo para criptomoedas

![CI](https://github.com/sergiohmendess/predictivemodel_cryptos/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E)

**Dá para prever se uma criptomoeda vai subir ou cair amanhã usando indicadores técnicos?**

Estudo de machine learning com 10 criptomoedas (2017–2026). O foco é **metodologia correta para séries financeiras**: sem vazamento de dados, com validação temporal, baselines e backtest com custos.

👉 **[Abrir o notebook](PredictiveModel_Cryptos.ipynb)**

## Resultados (período de teste: 2024 em diante)

| Modelo | Acurácia | ROC AUC |
|---|---|---|
| Baseline: sempre a classe mais comum | 48,5% | — |
| Baseline: momentum | 49,7% | — |
| Regressão logística | 50,6% | 0,510 |
| **Gradient boosting** | **51,5%** | **0,517** |

- Existe um sinal estatístico **pequeno**, de 1 a 3 pontos acima dos baselines.
- No **backtest com taxa de 0,1%**, o sinal **não paga os custos**: as estratégias do modelo perdem dinheiro. A versão mais seletiva reduz o *drawdown* em relação a ficar sempre comprado (−42% contra −74%).

## O que mudou em relação à v1

A primeira versão reportava **R² = 0,996**, mas o número vinha de erros metodológicos clássicos:

| Problema na v1 | Correção na v2 |
|---|---|
| Previa o **preço** a partir da SMA_7, que já contém o preço do próprio dia | Prevê a **direção do retorno do dia seguinte** |
| Normalizava os dados **antes** de dividir treino e teste | Scaler dentro de um `Pipeline`, ajustado só no treino |
| Concatenava 23 moedas e calculava médias móveis "atravessando" de uma moeda para outra | Indicadores calculados **por moeda** (`groupby`) |
| Sem comparação com baseline | Baselines ingênuos e backtest com custos |
| Dependia de CSVs do Kaggle que não estavam no repositório | Dados baixados da API pública da Binance e versionados (565 KB) |

O notebook mostra o problema de forma reproduzível: o modelo ingênuo "amanhã = hoje" também chega a R² ≈ 0,99. Para retornos, o R² real é ≈ 0.

## Estrutura

```
PredictiveModel_Cryptos.ipynb   # análise completa, já executada
cripto/
├── data.py                     # download (Binance) + cache em data/
└── features.py                 # features por moeda, sem look-ahead
tests/test_features.py          # garante que não há vazamento do futuro
data/crypto_daily.csv.gz        # dataset usado no notebook
```

## Como reproduzir

```bash
pip install -r requirements.txt
jupyter lab PredictiveModel_Cryptos.ipynb
```

Para atualizar os dados com os candles mais recentes: `python -c "from cripto import data; data.load(refresh=True)"`.

**Testes:**

```bash
pytest
```

Os testes verificam que alterar o preço de amanhã não muda nenhuma feature de hoje, que os indicadores não misturam moedas e que as features não dependem da escala do preço.

---

⚠️ Projeto educacional. Não é recomendação de investimento.

Desenvolvido por **Sérgio Mendes**
