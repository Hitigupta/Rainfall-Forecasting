# Rainfall Forecasting

# Next-Day Rainfall Occurrence Forecasting Using TCN-Based Deep Learning Models

This project focuses on next-day binary rainfall occurrence forecasting using long-term multi-station rainfall data. The task is formulated as a binary classification problem where the model predicts whether rainfall will occur on the next day based on historical rainfall observations, temporal features, rainfall-state features, and station/location information.

---

## Project Objective

The objective of this project is to predict next-day rainfall occurrence using machine learning and deep learning models.

The target variable is defined as:

```text
Rainy day = 1 if Rainfall_mm > 0
Non-rainy day = 0 otherwise
```

The main goal is to compare standalone and hybrid temporal models for rainfall occurrence forecasting.

---

## Dataset Description

The dataset contains daily rainfall records from multiple stations.

Expected dataset columns:

```text
Date, FID, Lat, Lon, Rainfall_mm
```

Dataset summary:

| Attribute | Value |
|---|---:|
| Raw rows | 498,201 |
| Number of stations | 11 |
| Time period | 1901–2024 |
| Final feature rows | 497,871 |
| Input features | 66 |
| Target | Binary rainfall occurrence |

The raw dataset is expected at:

```text
data/raw/data.csv
```

If the dataset is not included in this repository due to data-sharing restrictions, place the dataset manually at the above path before running the code.

---

## Methodology

The project workflow includes:

1. Data loading and preprocessing
2. Station-wise chronological sorting
3. Feature engineering
4. Chronological train-validation-test splitting
5. Time-series sequence generation
6. Model training
7. Validation-based threshold tuning
8. Test-set evaluation
9. Comparative model analysis

---

## Train/Validation/Test Split

A chronological split was used because rainfall forecasting is a time-series forecasting task.

| Split | Years |
|---|---|
| Training | Up to 1999 |
| Validation | 2000–2011 |
| Testing | 2012–2024 |

Random splitting was avoided to prevent future information leakage.

---

## Feature Engineering

The following feature groups were created:

| Feature Type | Description |
|---|---|
| Temporal features | year, month, day, day_of_year, day_of_week, week_of_year |
| Cyclical features | doy_sin, doy_cos, month_sin, month_cos, dow_sin, dow_cos |
| Rainfall lag features | lag_1, lag_2, lag_3, lag_5, lag_7, lag_14, lag_30 |
| Rolling rainfall statistics | rolling mean, std, max, and sum over 3, 7, 14, and 30 days |
| Rain occurrence features | rain_today_flag, was_rainy_lag features |
| Rainfall state features | rain frequency, EWM rainfall, wet/dry streaks, days since last rainfall |
| Trend features | rain_change, rain_trend, rain_ratio |
| Seasonal feature | is_monsoon |
| Station/location features | latitude, longitude, station one-hot encoding |

The improved feature set contains 66 input features.

---

## Sequence Window

The main deep learning experiments use a 60-day input sequence.

```text
Previous 60 days of features → Predict rainfall occurrence on the next day
```

This means the model only uses past information and does not use future rainfall values.

---

## Models Implemented

The following models were implemented and evaluated:

1. Random Forest
2. LSTM
3. Original TCN
4. Improved TCN
5. Gated TCN-GRU
6. Stacked TCN-GRU
7. Specialized Gated TCN-GRU
8. Specialized Gated TCN-BiGRU
9. Weighted ensemble model

The specialized gated hybrid models use separate branches:

```text
TCN branch → rainfall-pattern features
GRU/BiGRU branch → seasonal and rainfall-state features
Context branch → station/location features
Gate → combines branch outputs for final prediction
```

---

## Evaluation Metrics

The models were evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | Correctness among predicted rainy days |
| Recall | Ability to detect actual rainy days |
| F1-score | Balance between precision and recall |
| ROC-AUC | Probability ranking ability |
| CSI | Rainfall-event detection performance |
| RMSE | Probability error |
| MAE | Average absolute probability error |
| BSS | Probabilistic skill score |

---

## Final Rainfall Forecasting Results

Test-set results are shown below.
## Final Rainfall Forecasting Results

| S. No. | Model | Window | Threshold | Accuracy | ROC-AUC | Precision | Recall | F1-Score | CSI | BSS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Random Forest | — | 0.50 | 0.8308 | 0.9018 | 0.8697 | 0.8422 | 0.8558 | 0.7479 | 0.4890 |
| 2 | LSTM | 30 days | 0.50 | 0.8351 | 0.9055 | 0.8498 | 0.8654 | 0.8576 | 0.7506 | 0.5046 |
| 3 | Original TCN | 30 days | 0.50 | 0.8385 | 0.9075 | 0.8526 | 0.8686 | 0.8605 | 0.7552 | 0.5115 |
| 4 | Improved TCN | 60 days | 0.50 | **0.8420** | 0.9102 | 0.8574 | 0.8680 | 0.8627 | 0.7585 | 0.5233 |
| 5 | Improved TCN | 60 days | 0.44 tuned | 0.8412 | 0.9102 | 0.8445 | 0.8854 | **0.8645** | **0.7613** | 0.5233 |
| 6 | Gated TCN-GRU | 60 days | 0.50 | 0.8412 | 0.9090 | **0.8588** | 0.8644 | 0.8616 | 0.7569 | 0.5149 |
| 7 | Stacked TCN-GRU | 60 days | 0.50 | 0.8400 | **0.9107** | 0.8548 | 0.8678 | 0.8612 | 0.7562 | **0.5235** |
| 8 | Ensemble Model | 60 days | 0.455 tuned | 0.8403 | **0.9107** | 0.8465 | 0.8804 | 0.8631 | 0.7592 | 0.5225 |
| 9 | Specialized Gated TCN-GRU | 60 days | 0.50 | 0.8417 | 0.9095 | 0.8529 | 0.8739 | 0.8633 | 0.7595 | 0.5180 |
| 10 | Specialized Gated TCN-BiGRU | 60 days | 0.43 tuned | 0.8397 | 0.9093 | 0.8378 | **0.8926** | 0.8643 | 0.7611 | 0.5189 |
---

## Key Findings

The Improved TCN with a 60-day input window achieved the highest overall test accuracy of 84.20%.

After validation-based threshold tuning, the Improved TCN achieved the best F1-score and CSI.

The Stacked TCN-GRU achieved the highest ROC-AUC and BSS, indicating strong probabilistic ranking and skill.

The Specialized Gated TCN-BiGRU achieved the highest recall of 89.26%, making it the most effective model for reducing missed rainy-day events.

Overall, the Improved TCN is the best model for overall accuracy, while specialized gated hybrid models are useful for improving rainfall-event detection.

---

## Project Structure

```text
rainfall_forecasting/
│
├── config/
│   └── configuration files
│
├── data/
│   └── raw/
│       └── data.csv
│
├── notebooks/
│   └── exploratory notebooks
│
├── outputs/
│   ├── logs/
│   └── models/
│
├── src/
│   ├── core/
│   │   └── feature engineering and preprocessing
│   │
│   ├── models/
│   │   └── machine learning and deep learning models
│   │
│   ├── utils/
│   │   └── utility and dataset classes
│   │
│   └── evaluation/
│       └── evaluation metrics
│
├── tests/
│   └── test files
│
├── main.py
├── prepare.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Python 3.11 is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

Place the rainfall dataset at:

```text
data/raw/data.csv
```

Then run:

```bash
python main.py
```

The script performs feature engineering, creates time-series sequences, trains/evaluates the model, and saves logs/results in the `outputs/` directory.

---

## Output Files

The project may generate:

```text
outputs/models/
outputs/logs/
```

These folders contain trained model checkpoints, training logs, threshold search results, evaluation results, and confusion matrices.

Large model checkpoint files are not required to be uploaded to GitHub unless specifically needed.

---

## Notes

The raw dataset and trained model checkpoints may be excluded from the repository due to size or data-sharing restrictions.

If the dataset is not included, the code can still be run by placing the required CSV file at:

```text
data/raw/data.csv
```

---

## Conclusion

This project demonstrates a complete rainfall occurrence forecasting pipeline using long-term multi-station rainfall data. The work includes preprocessing, feature engineering, chronological splitting, deep learning model development, hybrid temporal modeling, threshold tuning, and final comparative evaluation.

The Improved TCN achieved the strongest overall accuracy, while specialized gated hybrid models improved rainy-day detection metrics such as recall, F1-score, and CSI.