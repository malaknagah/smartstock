# SmartStock: AI-Driven Demand Forecasting and Inventory Optimization for Multi-Branch Retail

SmartStock forecasts daily demand for each product in each branch and turns those forecasts into ordering decisions (safety stock, reorder point and order quantity). It is deployed as a Streamlit web application.

**Live app:** https://[smartstock-puceb8y58x8sqpw88clmkp.streamlit.app](http://smartstock-fehu.streamlit.app/)/

## Key results (test period: 25 April to 22 May 2016)

| Model | Test WAPE (daily) | Test WAPE (weekly) |
|---|---|---|
| XGBoost, Tweedie objective (selected) | 0.545 | 0.326 |
| Hybrid XGBoost + LSTM (per-category weights) | 0.548 | 0.326 |
| XGBoost, squared error | 0.554 | 0.332 |
| Random Forest | 0.559 | 0.340 |
| LSTM | 0.570 | 0.347 |
| GRU | 0.573 | 0.350 |
| Linear Regression | 0.575 | n/a |
| Seasonal naive (4-week same-weekday mean) | 0.594 | 0.354 |

Inventory simulation (same order-up-to policy, only the forecast differs):

- At the same average stock level, SmartStock raises the fill rate from 95.3% to 98.2% and cuts lost sales by 60% compared with ordering from a 28-day average.
- To reach a 95% fill rate, SmartStock needs 25% less average inventory.
- Retraining before each 28-day period is as good as or better than a model trained once, in every period tested. Retraining takes under a minute on CPU.

## Data

M5 Forecasting - Accuracy (Kaggle, Walmart): `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`.

The raw files (about 450 MB) are not included in this folder. Download them from the Kaggle competition page and place them in `data/raw/`.

The project uses a subset of M5: stores CA_1, TX_1 and WI_1; the 300 best-selling items; and the last 730 days (2014-05-24 to 2016-05-22). This gives 900 item-store series.

## Folder structure

```
SmartStock_Code/
├── README.md
├── requirements.txt              # libraries for the notebooks
├── notebooks/
│   ├── 01_data_preparation.ipynb # load M5, select subset, wide -> long, merge calendar and prices
│   ├── 02_eda.ipynb              # trends, seasonality, zero sales, stock-outs, SNAP, events, prices
│   ├── 03_features.ipynb         # lags/rolling (>= 28 days old), calendar, event, price features
│   ├── 04_baselines.ipynb        # seasonal naive, Linear Regression
│   ├── 05_trees.ipynb            # Random Forest, XGBoost (squared error and Tweedie)
│   ├── 06_deep_learning.ipynb    # LSTM and GRU (needs a GPU)
│   ├── 07_hybrid.ipynb           # XGBoost + LSTM/GRU blend, weights chosen on validation
│   ├── 08_evaluation.ipynb       # final comparison, generalization and retraining test
│   ├── 09_inventory.ipynb        # safety stock, reorder point, inventory simulation, app export
│   └── 10_app.ipynb              # writes and test-runs the Streamlit app
├── src/
│   ├── smartstock_utils.py       # shared metrics (MAE, RMSE, WAPE) and results log
│   └── inventory.py              # inventory policy function
├── app/                          # deployed Streamlit application (same content as the GitHub repo)
│   ├── app.py
│   ├── inventory.py
│   ├── requirements.txt
│   ├── data/                     # test-period features and forecasts, history, results tables
│   ├── models/                   # XGBoost_Tweedie.json, feature_spec.json
│   └── assets/                   # figures used in the app
├── results/                      # model_results.csv, final_comparison.csv,
│                                 # generalization_retraining.csv, inventory_simulation.csv
└── reports/figures/              # all EDA and results figures
```

## How to reproduce

The notebooks were run in Google Colab with the project folder at `/content/drive/MyDrive/smartstock/`. If you use another location, change the `ROOT` path in the first cell of each notebook.

1. Place the three M5 CSV files in `data/raw/`.
2. Run the notebooks in numerical order. Each notebook reads the files saved by the earlier ones.
3. Use a GPU runtime (for example, a T4) for `06_deep_learning.ipynb`. The other notebooks run on CPU.

Evaluation protocol:

- Training data ends on d_1885. Validation covers d_1886 to d_1913, and test covers d_1914 to d_1941.
- Each model is first tuned on the validation period, then refit on train plus validation and evaluated once on the test period.
- All lag and rolling features use sales at least 28 days old, so a single model forecasts the whole 28-day window with no leakage.

## How to run the app locally

```
cd app
pip install -r requirements.txt
streamlit run app.py
```

App pages:

- **Inventory dashboard:** stock-out and overstock alerts with recommended order quantities for every item-store.
- **Item forecast & order:** history and model forecasts for one item, with an order recommendation.
- **What-if price simulator:** re-forecasts demand under a price change.
- **Model comparison:** accuracy, retraining test and inventory trade-off.
- **Data insights:** key EDA findings.

## Assumptions and limitations

- **No stock or lead-time data.** M5 contains neither, so the inventory layer assumes a 3-day lead time and weekly review. Both can be changed in the app.
- **Recorded sales are censored demand.** Long runs of zero sales (28 days or more) are treated as likely stock-outs. They are excluded from training but kept in evaluation.
- **Forecasts are made once, at the start of the window.** The inventory simulation uses these same forecasts for all its orders, which makes it a conservative estimate.
- **Price effects were validated for Foods only.** For other categories, treat what-if results as indicative.

## Tools

Python, Pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras, Matplotlib, Seaborn, Plotly, Streamlit, Google Colab and GitHub.
