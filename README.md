# 🌍 Does Climate Information Improve Global Food-Insecurity Forecasting?

### A Leakage-Aware, Multi-Horizon Evaluation of Statistical, Machine Learning and Deep Learning Models

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)](https://scikit-learn.org/)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch-red?logo=pytorch)](https://pytorch.org/)
[![Geospatial](https://img.shields.io/badge/Geospatial-Google%20Earth%20Engine-green)](https://earthengine.google.com/)
[![Research](https://img.shields.io/badge/Project-Academic%20Research-purple)]()

**Can climate data, satellite observations and machine learning improve our ability to forecast global food insecurity?**

This project investigates that question through a reproducible, leakage-aware forecasting framework that combines socioeconomic indicators, agricultural information, climate variables and satellite-derived vegetation indicators.

The study evaluates statistical, classical machine learning and deep learning models across multiple forecasting horizons, with particular attention to temporal data leakage, geographic generalisation, statistical uncertainty and the incremental predictive value of climate information.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Research Objectives](#-research-objectives)
- [Research Questions](#-research-questions)
- [Key Findings](#-key-findings)
- [Dataset and Data Sources](#-dataset-and-data-sources)
- [System Architecture](#-system-architecture)
- [Methodology](#-methodology)
- [Machine Learning Models](#-machine-learning-models)
- [Evaluation Framework](#-evaluation-framework)
- [Explainability and Uncertainty](#-explainability-and-uncertainty)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [Reproducibility](#-reproducibility)
- [Limitations](#-limitations)
- [Future Work](#-future-work)
- [Sustainable Development Goals](#-sustainable-development-goals)
- [Author](#-author)
- [Citation](#-citation)

---

## 🔍 Overview

Food insecurity is a complex global challenge influenced by economic conditions, agricultural productivity, environmental changes and climate variability.

Although climate indicators are widely considered useful for anticipating food-security challenges, their actual incremental predictive value over historical food-security and socioeconomic indicators requires careful empirical evaluation.

This research develops a country-panel forecasting pipeline using data from:

- World Bank World Development Indicators (WDI).
- Google Earth Engine.
- CHIRPS rainfall estimates.
- ERA5-Land climate and soil-water data.
- MODIS vegetation indices.

The framework evaluates two major food-security indicators:

1. **Prevalence of Undernourishment (PoU)** — SDG Indicator 2.1.1.
2. **Food Insecurity Experience Scale (FIES)** — SDG Indicator 2.1.2.

The research covers 153 countries in the source records, with 115 countries retained for the primary PoU analysis after coverage filtering and 97 for FIES.

The central contribution is a controlled evaluation of whether adding climate information improves forecasting accuracy when compared with models using historical food-security and socioeconomic information.

---

## 🎯 Research Objectives

1. Develop a reproducible, leakage-aware global food-insecurity forecasting pipeline.
2. Integrate socioeconomic, agricultural, climate, market and satellite-derived indicators.
3. Compare statistical, machine learning and deep learning forecasting approaches.
4. Evaluate the incremental predictive contribution of climate information.
5. Assess model performance across multiple forecast horizons.
6. Investigate geographic generalisation and historical robustness.
7. Quantify uncertainty and interpret model predictions using explainability techniques.

---

## ❓ Research Questions

| ID | Research question |
|---|---|
| RQ1 | Does climate information improve one-year-ahead food-insecurity forecasting beyond historical and socioeconomic indicators? |
| RQ2 | Do vegetation, agricultural and market indicators provide additional predictive value? |
| RQ3 | Do the findings generalise across geographic regions and historical periods? |
| RQ4 | How do statistical, machine learning and deep learning models compare in forecasting performance? |
| RQ5 | How reliable are the resulting predictions and their uncertainty intervals? |

---

## 📊 Key Findings

The research produced several important findings.

### 1. Machine learning improved forecasting performance

Learned models reduced one-year forecasting error by approximately **20–30% compared with the persistence baseline**.

| Model / Baseline | One-year PoU MAE |
|---|---:|
| Persistence | 0.461 percentage points |
| Best history-based learned model (Ridge) | **0.329 percentage points** |

### 2. Climate variables did not improve the primary forecast

The prespecified confirmatory experiment compared a model using historical food-security and socioeconomic indicators against the same information set augmented with climate variables.

| Statistical measure | Result |
|---|---:|
| ΔMAE | −0.000 percentage points |
| 95% confidence interval | −0.003 to +0.003 |
| p-value | 0.934 |
| Conclusion | No statistically supported improvement |

### 3. Secondary experiments

- None of the 99 secondary tests of climate, vegetation or market/trade information showed a statistically supported improvement after Holm correction.
- Climate-augmented models performed worse at two- and three-year horizons.
- Climate augmentation also degraded performance in geographic hold-out and historical back-tests.
- Simple history-based linear models performed competitively with the deep learning approach.

### 4. Model interpretation

The SHAP analysis of the full XGBoost model reported the following feature-group contributions:

| Feature group | SHAP contribution |
|---|---:|
| Target history | 71.8% |
| Socioeconomic | 11.3% |
| Climate | 7.0% |
| Market and trade | 5.0% |
| Agriculture | 2.5% |
| Vegetation | 2.4% |

### 5. Prediction uncertainty

At the one-year PoU horizon, the conformal prediction intervals achieved approximately **90.1% empirical coverage**, close to the nominal 90% level.

**Main research conclusion:** For national annual forecasting in this study, historical food-security indicators were highly informative, and adding climate information did not demonstrate additional predictive value.

---

## 🌐 Dataset and Data Sources

The project integrates multiple datasets into a country-year forecasting panel.

| Data source | Variables / Purpose |
|---|---|
| World Bank WDI | Food insecurity, GDP, inflation, unemployment, population and agricultural indicators |
| CHIRPS | Precipitation and rainfall estimates |
| ERA5-Land | Temperature and soil-water variables |
| MODIS | NDVI and EVI vegetation indicators |
| Google Earth Engine | Geospatial processing and country-level aggregation |
| SPEI | Standardized drought and climatic water-balance indicators |

### Dataset statistics

| Metric | Coverage |
|---|---:|
| Countries in source records | 153 |
| Countries retained for PoU | 115 |
| Countries retained for FIES | 97 |
| WDI country-year records | 4,743 |
| Monthly climate country records | 82,620 |
| PoU observations | 3,649 |
| PoU observation period | 2001–2024 |
| Climate observation period | 1981–2025 |

### Feature engineering

The predictor variables are organised into six groups:

- **A — Target history:** Historical values, lags, changes and trends.
- **B — Socioeconomic:** GDP per capita, inflation, unemployment, population and related indicators.
- **C — Climate:** Rainfall, temperature, SPEI and soil moisture.
- **D — Agriculture:** Agricultural production, yield and land indicators.
- **E — Vegetation:** NDVI and EVI.
- **F — Market and trade:** Food prices, commodity indices and trade exposure.

Climate and vegetation indicators are aggregated using cropland-weighted country-level measurements to better represent agricultural land.

---

## 🏗️ System Architecture

The research follows a multi-stage data and forecasting pipeline.

```text
       DATA ACQUISITION
              |
      +-------+--------+
      |       |        |
   World    Google    Other
   Bank     Earth     Sources
   WDI      Engine
      |       |
      +-------+
              |
       DATA PROCESSING
              |
     Country-Year Panel
              |
       FEATURE ENGINEERING
              |
   +----------+-----------+
   |          |           |
  Target   Socioeconomic  Climate
  History  Indicators    Indicators
   |          |           |
   +----------+-----------+
              |
       LEAKAGE AUDIT
              |
       MODEL TRAINING
              |
   +----------+-----------+
   |          |           |
 Statistical  Classical   Deep
   Models       ML        Learning
   |          |           |
   +----------+-----------+
              |
       MODEL EVALUATION
              |
   +----------+-----------+
   |          |           |
   MAE/RMSE  Statistical  Explainability
             Testing      & Calibration
   |          |           |
   +----------+-----------+
              |
        RESEARCH RESULTS
```

---

## ⚙️ Methodology

### 1. Data acquisition and integration

Data are collected from World Bank indicators and geospatial climate and vegetation sources.

Country identifiers are standardised, regional aggregates are removed, and datasets are combined into a country-year panel.

### 2. Climate processing

The climate processing pipeline includes:

- Cropland-weighted rainfall aggregation.
- Temperature and soil-moisture aggregation.
- NDVI and EVI vegetation indicators.
- Rainfall anomalies and dry-period indicators.
- SPEI computation at 3-, 6- and 12-month scales.

SPEI calibration uses the 1981–2000 reference period to avoid using future information relative to forecast origins.

### 3. Information-set comparison

The experiments compare progressively richer predictor groups:

| Information set | Included features |
|---|---|
| M1 | Target history |
| M2 | Target history + socioeconomic |
| M2+C | M2 + climate |
| M2+V | M2 + vegetation |
| M2+F | M2 + market/trade |
| M4 | All feature groups |

The primary confirmatory comparison is M2 versus M2+C.

### 4. Temporal evaluation

For the primary one-year PoU experiment:

- Training: Target years up to 2016.
- Validation: 2017–2020.
- Testing: 2021–2024.

A rolling-origin evaluation is used, with models refitted using only information available before each test year.

---

## 🤖 Machine Learning Models

The project compares several classes of forecasting models.

| Category | Models |
|---|---|
| Baselines | Persistence, Linear Trend |
| Panel models | Panel Autoregression with Fixed Effects |
| Regularised linear models | Ridge, ElasticNet |
| Ensemble learning | Random Forest |
| Gradient boosting | XGBoost, LightGBM |
| Deep learning | Temporal Fusion Transformer-style architecture |

### Temporal Fusion Transformer

A compact TFT-style architecture is implemented using PyTorch.

Its components include:

- Gated Residual Networks.
- Variable Selection Networks.
- LSTM encoder.
- Static covariate enrichment.
- Causal multi-head self-attention.
- Gated skip connections.

The implementation uses a four-year look-back window and is described as a compact TFT-style architecture rather than a full reproduction of every component of the original architecture.

---

## 🧪 Evaluation Framework

The project emphasises rigorous experimental validation.

| Technique | Purpose |
|---|---|
| Chronological train-validation-test split | Prevent temporal leakage |
| Rolling-origin evaluation | Simulate repeated forecasting |
| MAE | Measure average absolute forecasting error |
| RMSE | Penalise larger forecasting errors |
| R² | Evaluate explained variation |
| Country-cluster bootstrap | Estimate uncertainty while respecting within-country dependence |
| Holm correction | Control multiple-testing errors |
| Diebold–Mariano tests | Compare forecasting performance |
| Geographic hold-out | Examine regional generalisation |
| Historical back-tests | Test robustness across historical periods |

The primary paired country-cluster bootstrap uses 5,000 resamples and 95% confidence intervals.

---

## 🔎 Explainability and Uncertainty

Model interpretability and prediction reliability are evaluated through:

**SHAP Analysis**
- Investigates the contribution of individual features to model predictions.
- Helps identify which information groups influence forecasts.

**Group Permutation Importance**
- Measures changes in test MAE when a feature group is shuffled.

**Conformal Prediction**
- Generates prediction intervals using validation residuals.
- Evaluates empirical coverage at a nominal 90% level.
- Examines coverage across forecasting horizons and regions.

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python 3.13 | Main programming language |
| Google Colab | Development and execution environment |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| SciPy | Statistical computation |
| Scikit-learn | Machine learning and preprocessing |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| PyTorch | Deep learning and TFT-style architecture |
| SHAP | Model explainability |
| Matplotlib | Visualisation |
| Google Earth Engine | Geospatial data processing |
| World Bank API | Socioeconomic and food-security data acquisition |

---

## 📁 Project Structure

The following is a suggested repository organisation. Adjust filenames to match the actual files uploaded to GitHub.

```text
food-insecurity-forecasting/
│
├── README.md
│
├── notebooks/
│   └── food_insecurity_forecasting.ipynb
│
├── data/
│   ├── README.md
│   └── sample/
│
├── src/
│   ├── data_acquisition/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── models/
│   ├── evaluation/
│   └── explainability/
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── reports/
│
├── docs/
│   ├── methodology.md
│   └── research_report.pdf
│
├── requirements.txt
│
└── LICENSE
```

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or newer (the reported experiments used Python 3.13).
- Google account for Google Colab.
- Google Earth Engine account and an authorised Cloud project for Earth Engine extraction.
- Internet connection for external data acquisition.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/food-insecurity-forecasting.git

cd food-insecurity-forecasting
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The requirements file should contain the dependencies used by the actual notebook and scripts.

### 4. Configure Google Earth Engine

If running the geospatial extraction pipeline locally:

1. Set up an authorised Google Earth Engine project.
2. Authenticate using the Earth Engine Python API.
3. Configure the project ID in the notebook or project configuration.
4. Verify access to the required datasets.

Do not commit private credentials, access tokens or API secrets.

### 5. Run the notebook

Open the notebook in Google Colab or Jupyter Notebook and execute the sections in order.

**Important:** Full reproduction requires access to the original data sources, Earth Engine permissions and sufficient execution time. If preprocessed data are supplied, the modelling and evaluation stages can be run without repeating the entire geospatial extraction process.

---

## 🔁 Reproducibility

Reproducibility is an important part of this research.

The implementation includes:

- A prespecified analysis plan.
- Fixed random seed (42).
- Chronological data splits.
- Training-only imputation and scaling.
- Automated temporal leakage checks.
- Cached data acquisition.
- Source manifests and SHA-256 hashes.
- Saved model configurations and experiment outputs.
- Statistical uncertainty estimation.

The complete reported experiments were executed using the full configuration.

---

## ⚠️ Limitations

The results should be interpreted within the scope of the study.

- The analysis operates at national annual resolution.
- Countries with insufficient data coverage were excluded.
- The test period is relatively short.
- Subnational IPC validation could not be performed because no IPC dataset was supplied.
- Extreme-event-specific variables were not included in the executed run.
- The TFT is a compact TFT-style implementation.
- Predictive associations should not be interpreted as causal relationships.

These limitations provide opportunities for further research rather than invalidating the reported experiments.

---

## 🔮 Future Work

Potential extensions include:

- Subnational food-insecurity forecasting.
- Integration of IPC observations.
- Higher-frequency climate and food-security analysis.
- Explicit extreme-weather and drought-event modelling.
- Improved geographic generalisation.
- Independent external validation.
- Further evaluation of climate information during extreme events.
- Investigation of model uncertainty and regional prediction reliability.

---

## 🌱 Sustainable Development Goals

This research aligns with the following United Nations Sustainable Development Goals:

| SDG | Relevance |
|---|---|
| SDG 2 – Zero Hunger | Improving food-insecurity monitoring and forecasting |
| SDG 13 – Climate Action | Investigating climate-related information in food-security prediction |
| SDG 17 – Partnerships for the Goals | Integrating data from multiple international sources |

---

## 👨‍💻 Author

**Mayank**

B.Tech Computer Science Student | AI/ML Research Enthusiast

Research interests:
- Artificial Intelligence
- Machine Learning
- Predictive Analytics
- Geospatial AI
- Climate Intelligence
- Data Science

🔗 GitHub: [Your GitHub Profile](https://github.com/YOUR-USERNAME)

🔗 LinkedIn: [Your LinkedIn Profile](YOUR-LINKEDIN-URL)

---

## 📚 Citation

If you use this research framework or refer to this project, please cite it as:

```text
Mayank.
Does Climate Information Improve Global Food-Insecurity Forecasting?
A Leakage-Aware, Multi-Horizon Country-Panel Evaluation of
Statistical, Machine-Learning and Deep-Learning Models.
B.Tech Computer Science Capstone Project, 2026.
```

---

## ⭐ Support

If you find this research interesting, consider giving the repository a star ⭐.

Feedback, research discussions, suggestions and collaboration opportunities are welcome.

**The goal of this project is not simply to build a more complex forecasting model, but to understand whether additional information genuinely improves predictive performance.**
