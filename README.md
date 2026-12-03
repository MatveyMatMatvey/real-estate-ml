# Real Estate Sales Forecasting

An applied machine learning research project for real estate sales forecasting. The goal is to estimate sale probabilities for individual properties, expected sales for the current portfolio and the risk of no deals for agents.

The original project was developed using CRM data. This repository uses synthetic data so that the workflow can be run without access to the original database.

## Forecasting tasks

| Model | Prediction | Horizon |
| --- | --- | --- |
| A | Sale probability for a newly created property | 90 days |
| B | Sale probability for an active property | 30, 60 and 90 days |
| C | Probability of an agent having no successful deals | 60 days |

## Approach

- Initial model comparison: DummyClassifier, Logistic Regression and CatBoost.
- Feature experiments with property attributes, relative prices and agent history.
- Historical snapshots and temporal splits with target maturity checks for the final models.
- Point-in-time reconstruction of total property prices using `pd.merge_asof()` and prices from days before the forecast date.
- CatBoost with the natural class distribution, feature set comparison and Platt calibration.
- Historical forecast replay and aggregation of individual probabilities into expected portfolio sales.
- Monotonic postprocessing for cumulative 30/60/90-day probabilities.

## Workflow

```mermaid
flowchart TD
    A[Synthetic source tables] --> B[Data preparation]
    B --> C[Historical features and snapshots]
    C --> D[Temporal train / validation / test split]
    D --> E[CatBoost training and calibration]
    E --> F[Model A: new properties]
    E --> G[Model B: active properties]
    E --> H[Model C: agent deal risk]
    G --> I[Expected portfolio sales]
    F --> J[Forecasts and model artifacts]
    G --> J
    H --> J
    I --> J
```

## Repository structure

```text
real-estate-ml/
├── notebooks/
│   ├── 01_model_selection.ipynb
│   └── 03_final_models.ipynb
├── src/
│   ├── generate_demo_data.py
│   ├── generate_final_demo_data.py
│   └── model_utils.py
├── docs/
│   └── experiments.md
├── reports/
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

Run the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
python src/generate_demo_data.py
python src/generate_final_demo_data.py
jupyter notebook
```

Open `notebooks/01_model_selection.ipynb` or `notebooks/03_final_models.ipynb` and run all cells. Each notebook has its own synthetic input data. The final notebook uses a fixed forecast date for the demo.

## Results and evaluation

The model selection notebook compares algorithms using ROC-AUC and Average Precision, with additional threshold and ranking analysis. The final notebook also evaluates probability calibration (Brier score and log loss) and the error in expected portfolio sales.

Historical research experiments and original CRM results, where approved for publication, are documented in [docs/experiments.md](docs/experiments.md). Synthetic demo scores are not evidence of real-world predictive performance and should not be compared directly with the original research metrics.

## Outputs

The final notebook saves files in `data/demo_final/outputs/`:

| File | Description |
| --- | --- |
| `object_predictions.csv` | Current property sale probabilities |
| `agent_forecast.csv` | Agent deal risk and portfolio estimates |
| `budget_forecast.csv` | Expected sales of the current portfolio |
| `budget_history.csv` | Historical portfolio forecasts |
| `test_metrics.csv` | Model evaluation metrics |
| `budget_test.csv` | Historical aggregate forecast errors |
| `*.cbm` | Five trained CatBoost models |
| `realty_model_config.joblib` | Model features, calibrators and configuration |

Generated datasets and model artifacts are excluded from Git.

## Limitations

- Original CRM data is confidential and not included. The synthetic demo reproduces the workflow, not the original results.
- Historical agent assignments, property status and price per square meter may not be fully point-in-time correct in the original dataset.
- The original aggregate sales forecasts showed systematic overestimation and need further validation before operational use. Summed probabilities represent expected sales of the current portfolio, not all agency sales or revenue.
- Agent deal risk is not a measure of employee performance. Employment history is incomplete in the original data.
- The portfolio probability of zero sales assumes independent property outcomes.
- Individual horizon test metrics are calculated before monotonic postprocessing.

## Status

Research prototype with a synthetic demonstration workflow. Airflow orchestration, Power BI dashboards and production deployment are outside the current scope.
