# Stock Return Forecasting with CARD vs PatchTST

Group 6 project for the Application Development Laboratory, School of Computer Engineering, KIIT Deemed to be University (April 2026), under the guidance of Dr. Ambika Prasad Mishra.

**Full title:** *Stock Return Forecasting Using the Channel Aligned Robust Blend Transformer: A Comparative Analysis with PatchTST*

## Overview

Minute-level stock data is noisy, non-stationary and volatile, which makes short-term forecasting hard. This project tests whether a **channel-dependent** transformer, **CARD** (Channel Aligned Robust Blend Transformer), forecasts high-frequency Indian equity prices better than a **channel-independent** baseline, **PatchTST**.

- **CARD** uses dual attention (across time tokens and across channels) plus a token-blending module, so it can learn relationships between the Open, High, Low and Close series.
- **PatchTST** splits each series into patches and processes every channel independently with shared weights, which makes it robust and computationally cheap.

Both models are trained and evaluated under the same conditions.

## Dataset

- Five years of **1-minute OHLC** data for **25 NIFTY companies**, collected with the **Fyers API**.
- One CSV per company (`<SYMBOL>_5yr_1min.csv`, columns `datetime, symbol, open, high, low, close, volume`). The data is not included in this repo because Fyers' API terms don't allow redistributing it. You can download it yourself with a free Fyers API account.
- Companies: ADANIENT, ASIANPAINT, AXISBANK, BAJFINANCE, BHARTIARTL, COALINDIA, HCLTECH, HDFCBANK, HINDUNILVR, ICICIBANK, INFY, ITC, KOTAKBANK, LT, MARUTI, NTPC, ONGC, POWERGRID, RELIANCE, SBIN, TCS, TECHM, TITAN, ULTRACEMCO, WIPRO.

## Repository layout

```
notebooks/
  patchtst/
    01_patchtst_companies_01-09.ipynb   ADANIENT … HINDUNILVR (9 stocks)
    02_patchtst_companies_10-19.ipynb   INFY … SBIN (10 stocks)
    03_patchtst_companies_20-25.ipynb   ICICIBANK, TCS, TECHM, TITAN, ULTRACEMCO, WIPRO (6 stocks)
results/
  patchtst_metrics.csv                  PatchTST MSE / MAE / RMSE / R² for all 25 stocks (from notebook outputs)
  report_table2_card_vs_patchtst.csv    Table 2 of the report: CARD vs PatchTST per stock
```

The PatchTST runs were split across three Kaggle notebooks because of session time limits. Together they cover all 25 companies.

## How the PatchTST notebooks work

Each notebook runs on Kaggle (GPU) and:

1. Clones the official PatchTST repo ([yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST)) and uses `PatchTST_supervised`.
2. Patches it for current NumPy (`np.Inf` → `np.inf`) and enables saving of `metrics.npy`, `true.npy` and `x.npy`.
3. Converts each company CSV to the `date, open, high, low, close` format expected by the `custom` data loader.
4. Trains one multivariate model per stock with `run_longExp.py`.
5. Loads predictions, inverts the normalization for plotting, computes R², and plots true vs predicted close prices.

Training configuration used in the notebooks:

| Parameter | Value |
|---|---|
| features | `M` (multivariate, 4 channels: OHLC), target `close` |
| seq_len / label_len / pred_len | 240 / 120 / 60 |
| patch_len / stride | 16 / 8 |
| d_model / n_heads / e_layers / d_ff | 512 / 8 / 2 / 2048 |
| batch_size | 64 |
| learning_rate | 1e-4 |
| train_epochs / patience | 4 / 4 |
| loss | MSE |

### Running

```bash
git clone https://github.com/yuqinie98/PatchTST.git
cd PatchTST/PatchTST_supervised
pip install -r requirements.txt
# then follow the cells in notebooks/patchtst/*.ipynb,
# pointing DATASET_PATH at your copy of the company CSVs
```

## Results

Metrics are on normalized prices over the test split. From Table 2 of the report:

| Company | CARD MSE | CARD MAE | PatchTST MSE | PatchTST MAE | PatchTST R² |
|---|---|---|---|---|---|
| ADANIENT | 0.000210 | 0.00884 | 0.000207 | 0.00901 | 0.999578 |
| ASIANPAINT | 0.001290 | 0.02094 | 0.001275 | 0.02086 | 0.999905 |
| AXISBANK | 0.000764 | 0.01655 | 0.000754 | 0.01650 | 0.999900 |
| BAJFINANCE | 0.003042 | 0.03137 | 0.002982 | 0.03107 | 0.999899 |
| BHARTIARTL | 0.000899 | 0.01825 | 0.000878 | 0.01809 | 0.999929 |
| COALINDIA | 0.000222 | 0.00904 | 0.000231 | 0.00932 | 0.999002 |
| HCLTECH | 0.001545 | 0.02133 | 0.001517 | 0.02119 | 0.999872 |
| HDFCBANK | 0.003127 | 0.03521 | 0.003147 | 0.03555 | 0.999887 |
| HINDUNILVR | 0.002760 | 0.03027 | 0.002736 | 0.03012 | 0.999751 |
| ICICIBANK | 0.000617 | 0.01552 | 0.000608 | 0.01544 | 0.999885 |
| INFY | 0.002052 | 0.02540 | 0.002045 | 0.02540 | 0.999902 |
| ITC | 0.000200 | 0.00776 | 0.000201 | 0.00780 | 0.999481 |
| KOTAKBANK | 0.007076 | 0.04623 | 0.006983 | 0.04601 | 0.999796 |
| LT | 0.000363 | 0.01104 | 0.000359 | 0.01106 | 0.999885 |
| MARUTI | 0.000881 | 0.01758 | 0.000884 | 0.01763 | 0.999970 |
| NTPC | 0.000279 | 0.01047 | 0.000292 | 0.01079 | 0.999363 |
| ONGC | 0.000474 | 0.01268 | 0.000486 | 0.01300 | 0.999390 |
| POWERGRID | 0.000509 | 0.01389 | 0.000519 | 0.01423 | 0.999661 |
| RELIANCE | 0.001227 | 0.02107 | 0.001194 | 0.02095 | 0.999929 |
| SBIN | 0.000479 | 0.01379 | 0.000481 | 0.01396 | 0.999948 |
| TCS | 0.001650 | 0.02350 | 0.001666 | 0.02350 | 0.999949 |
| TECHM | 0.001150 | 0.02110 | 0.001168 | 0.02116 | 0.999804 |
| TITAN | 0.000420 | 0.01220 | 0.000426 | 0.01225 | 0.999876 |
| ULTRACEMCO | 0.001000 | 0.01900 | 0.001024 | 0.01947 | 0.999773 |
| WIPRO | 0.000690 | 0.01430 | 0.000700 | 0.01453 | 0.999871 |

CARD's R² is about 1.000 on every stock.

**Key findings**

- Both models track the overall price trend closely, with R² close to 1.0 throughout.
- CARD reacts faster to sharp spikes and drops, and is stronger on volatile banking and finance stocks, because it learns cross-variable dependencies.
- PatchTST gives smoother predictions with a slight lag on sudden moves, but does as well as CARD on stable energy and FMCG stocks, and is cheaper in memory and compute.
- In short, CARD suits dynamic, volatile markets, and PatchTST suits stable, trend-focused forecasting.

## Future scope

Adding news sentiment and macro indicators, hybrid CARD + PatchTST models, real-time forecasting, RL-based trading strategies, hyperparameter tuning, explainability, and testing on other markets and asset classes.

## Team

| Name | Roll No. |
|---|---|
| Saswat Patra | 2305485 |
| Prabhutva Mehta | 23051439 |
| Pratik Kumar | 23052177 |
| Devanshi Mohanty | 23052962 |
| Sanjolee Singh | 23053157 |
| Shreejal Sahu | 23053164 |

**Guide:** Dr. Ambika Prasad Mishra, School of Computer Engineering, KIIT

## References

- Nie et al., *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST), ICLR 2023. Code: https://github.com/yuqinie98/PatchTST
- Wang et al., *CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting*, ICLR 2024.
