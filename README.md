# Previsão de Distribuição de Medicamentos — SUS

Modelo de machine learning para prever a quantidade mensal de medicamentos a serem distribuídos para cada capital brasileira, com base em dados históricos do DATASUS.

## Problema

O SUS distribui mensalmente medicamentos para as capitais dos estados. A ausência de previsões adequadas resulta em **desperdício** (excesso de estoque) ou **desabastecimento** (falta de medicamentos). Este projeto constrói um modelo preditivo para apoiar o planejamento dessa distribuição.

**Fonte dos dados:** [DATASUS — TabNet](http://tabnet.datasus.gov.br/cgi/tabcgi.exe?sia/cnv/qabr.def)  
**Medicamento modelado:** 060403  
**Período:** Abril/2010 a Março/2025  
**Granularidade:** 27 capitais × mensal  

## Abordagem

```
Dados brutos (CSV)
      ↓
Limpeza e interpolação de valores ausentes
      ↓
Engenharia de features temporais
(lags, médias móveis, sazonalidade cíclica, tendência)
      ↓
Comparação de modelos com validação temporal (TimeSeriesSplit)
      ↓
Tuning do RandomForest (RandomizedSearchCV)
      ↓
API de predição (Flask + Docker)
```

## Features do modelo

| Feature | Descrição |
|---|---|
| `mes_sin`, `mes_cos` | Sazonalidade mensal com encoding cíclico |
| `qtd_lag1`, `qtd_lag3`, `qtd_lag12` | Quantidade nos meses 1, 3 e 12 meses atrás |
| `mm3`, `mm12` | Média móvel de 3 e 12 meses |
| `roll_min12`, `roll_max12` | Mínimo e máximo dos últimos 12 meses |
| `tendencia_12` | Diferença entre o valor atual e o de 12 meses atrás |

A validação usa **TimeSeriesSplit** (5 folds) com `StandardScaler` ajustado dentro de cada fold, evitando data leaking.

## Resultados

| Modelo | MAE | R² |
|---|---|---|
| Baseline (lag1) | — | — |
| Ridge | — | — |
| RandomForest (tuned) | — | — |

> Preencha com os valores obtidos ao rodar o notebook `03_modeling.ipynb`.

## Estrutura do projeto

```
med_predictions/
├── data/
│   └── 060403.csv              # Dados brutos do DATASUS
├── notebooks/
│   ├── 01_data_preparation.ipynb   # Exploração inicial dos dados
│   └── 03_modeling.ipynb           # Pipeline completo: features → tuning → avaliação
├── api/
│   ├── app.py                  # API Flask para servir o modelo
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
└── README.md
```

## Como reproduzir

**1. Clone o repositório e instale as dependências**
```bash
git clone https://github.com/seu-usuario/med_predictions.git
cd med_predictions
pip install -r requirements.txt
```

**2. Execute o notebook de modelagem**

Abra e rode `notebooks/03_modeling.ipynb`. Ao final, o modelo treinado será salvo em `model/modelo_randomforest.pkl`.

**3. Suba a API com Docker**
```bash
cd api
docker-compose up --build
```

A API ficará disponível em `http://localhost:5000/predict`.

**Exemplo de requisição:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"capital": "São Paulo", "ano": 2025, "mes": 6}'
```

## Tecnologias

- **Python 3.10**
- **scikit-learn** — modelagem e validação
- **pandas / numpy** — manipulação de dados
- **matplotlib / seaborn** — visualização
- **Flask** — API de predição
- **Docker** — containerização
