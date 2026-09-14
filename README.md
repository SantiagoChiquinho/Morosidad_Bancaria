# Predicción de morosidad crediticia

Modelo de *credit scoring* sobre el dataset [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit):
predicción de la probabilidad de que un cliente incurra en morosidad grave (90+ días de atraso)
en los dos años siguientes.

> **Estado:** en desarrollo — notebook 01 (EDA) completo.

---

## El problema

Los equipos de riesgo crediticio necesitan estimar, en el momento de la originación, la
probabilidad de incumplimiento de cada solicitante. La decisión tiene un costo asimétrico:
aprobar a un cliente que no paga implica perder el capital prestado, mientras que rechazar a
un buen pagador implica perder el margen de esa operación. El modelo no busca solo *clasificar
bien*, sino producir probabilidades calibradas que permitan fijar un umbral de aprobación
económicamente óptimo.

**Desafío principal:** solo el ~7% de los clientes incurre en morosidad, por lo que la
precisión global (*accuracy*) no es una métrica informativa.

## Datos

| | |
|---|---|
| Fuente | Kaggle — Give Me Some Credit (2011) |
| Observaciones | 150.000 |
| Predictores | 10 variables numéricas |
| Target | `SeriousDlqin2yrs` (binaria, ~7% positivos) |

Los datos no se versionan en este repositorio. Para reproducir el análisis:

```bash
pip install kaggle
kaggle competitions download -c GiveMeSomeCredit -p data/raw
unzip data/raw/GiveMeSomeCredit.zip -d data/raw
```

## Estructura del repositorio

```
.
├── data/
│   └── raw/                    # CSV originales (no versionados)
├── notebooks/
│   ├── 01_eda.ipynb            # Análisis exploratorio
│   ├── 02_preprocessing_features.ipynb
│   ├── 03_modeling_baseline.ipynb
│   ├── 04_modeling_xgboost.ipynb
│   ├── 05_interpretability_shap.ipynb
│   └── 06_survival_analysis.ipynb
├── src/                        # Funciones reutilizables
├── requirements.txt
└── README.md
```

## Metodología

1. **EDA** — calidad de datos, valores faltantes informativos, códigos centinela, outliers
   y poder predictivo preliminar de cada variable.
2. **Preprocesamiento** — imputación justificada, tratamiento de valores extremos,
   construcción de features derivadas y análisis WoE / Information Value.
3. **Baseline** — regresión logística con validación cruzada estratificada.
4. **Gradient boosting** — XGBoost con optimización de hiperparámetros y análisis de umbral
   basado en una matriz de costos.
5. **Interpretabilidad** — valores SHAP a nivel global e individual.
6. **Análisis de supervivencia** *(extensión)* — modelado del **tiempo hasta** la morosidad
   mediante Kaplan-Meier y regresión de Cox.

## Resultados

<!-- Completar: tabla comparativa de modelos -->

| Modelo | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| Regresión logística | — | — | — |
| XGBoost | — | — | — |

## Hallazgos principales

<!-- Completar con 3-4 conclusiones y los gráficos más representativos -->

## Stack

Python · pandas · scikit-learn · XGBoost · SHAP · lifelines · matplotlib · seaborn

## Autor

Santiago — Licenciatura en Ciencia de Datos, Universidad de Buenos Aires
