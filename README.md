# Aircraft Engine Remaining Useful Life (RUL) Prediction

## Research Project Overview

**Research title:** Predicting the Remaining Useful Life of Aircraft Engines Using Machine Learning and Deep Learning

This repository documents a quantitative experimental study that investigates how effectively machine learning (ML) and deep learning (DL) regression models can estimate the Remaining Useful Life (RUL) of simulated aircraft turbofan engines. The experiments use the four NASA C-MAPSS subsets (FD001–FD004), made available in a modified, CSV-based form through Hugging Face.

The project compares conventional regression and ensemble methods with recurrent neural networks. It focuses on predictive accuracy and consistency across different simulated operating conditions and degradation modes. The work is a benchmark-based research investigation; it does not develop a certified aircraft maintenance system or claim that the models are ready for operational aircraft deployment.

## 1. Research Background and Problem

Aircraft turbofan engines gradually degrade during operation. Their sensor measurements and operating settings provide information about engine condition, and Remaining Useful Life is the estimated number of operating cycles before failure.

Accurate RUL estimation can support condition-based and predictive maintenance planning. However, the task is challenging because degradation can be nonlinear, sensor measurements can be noisy or correlated, and engines may operate under different conditions and fault modes. A model that performs well under a single operating condition may not perform equally well under more complex conditions.

A further research issue is that published model results can be difficult to compare when studies use different preprocessing, feature representations, data splits, tuning budgets and evaluation metrics. This project therefore applies a documented experimental workflow across FD001–FD004 and compares the selected models using a consistent evaluation protocol as far as their input representations permit.

## 2. Research Aim

The aim of this study is to develop and comparatively evaluate machine learning and deep learning models for predicting the Remaining Useful Life (RUL) of aircraft engines using the NASA C-MAPSS dataset, and to analyse their predictive performance under different simulated operating conditions and degradation scenarios.

## 3. Research Objectives

1. Critically review existing research on machine learning and deep learning approaches to aircraft-engine RUL prediction.
2. Inspect, preprocess and analyse the four C-MAPSS subsets (FD001–FD004), preparing operating-cycle and sensor data for RUL modelling.
3. Develop and evaluate the selected machine learning models: Random Forest, XGBoost and Support Vector Regression (SVR).
4. Develop and evaluate the selected deep learning models: Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU).
5. Compare predictive performance using Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), the coefficient of determination (R²), and the NASA asymmetric score.
6. Examine how model performance changes across the four subsets and identify the strengths and limitations of the evaluated approaches.

**Implementation note:** The supplied notebook also includes Ridge Regression as a baseline model. It is an additional benchmark and is not one of the five principal models named in the dissertation objectives.

## 4. Research Questions

**RQ1.** To what extent can machine learning and deep learning models predict the Remaining Useful Life of aircraft engines using the NASA C-MAPSS dataset?

**RQ2.** How does the predictive performance of Random Forest, XGBoost and Support Vector Regression compare with that of LSTM and GRU models under a consistent evaluation framework?

**RQ3.** How does the predictive performance of the selected models vary across the four C-MAPSS subsets (FD001–FD004), which represent different operating conditions and degradation scenarios?

Google colab url : https://colab.research.google.com/drive/18XtSuZXJ2Hb5XrlU8AHQSyQME9LhF2nX?usp=sharing

## 5. Dataset Description

**Dataset name:** Modified CMAPSS Dataset (Turbofan Engine Degradation)  
**Hugging Face repository:** https://huggingface.co/datasets/penikmatrumput/nasa-cmapss-rul  
**Dataset format:** CSV  
**Hugging Face task tags:** Time-series forecasting and tabular regression  
**Licence displayed on the dataset page:** CC0-1.0

The dataset is a modified version of NASA's Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) turbofan engine degradation dataset. The Hugging Face dataset card states that the modified version was prepared for the RISTEK UI Datathon 2025. It adds descriptive column headers, converts the original space-delimited data into CSV files, and provides an RUL column for the training data.

Each observation represents one engine at one operating cycle. The data contain an engine identifier, cycle number, three operating-setting variables, 21 sensor measurements and an RUL target (27 columns in total).

### C-MAPSS subsets

| Subset | Training engines | Test engines | Operating conditions | Fault modes |
|---|---:|---:|---:|---:|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 248 | 249 | 6 | 2 |

FD001 and FD003 represent a single operating condition. FD002 and FD004 contain six operating conditions. FD001 and FD002 represent one fault mode, while FD003 and FD004 represent two fault modes. This structure enables the study to examine performance under different levels of operating and degradation complexity.

### Variables

| Variable group | Fields | Description |
|---|---|---|
| Engine identifier | `unit_number` | Identifies an individual engine |
| Time index | `time_in_cycles` | Operating cycle for the engine |
| Operating settings | `op_setting_1`–`op_setting_3` | Operating-condition measurements |
| Sensor measurements | `sensor_1`–`sensor_21` | Multivariate engine-condition measurements |
| Target | `RUL` | Remaining useful life, expressed in operating cycles |

The identifier and cycle index are used to organise each engine's time series. They should not automatically be treated as ordinary predictive sensor features.

## 6. Research Methodology and Experimental Workflow

The study follows a quantitative experimental approach using secondary, simulated run-to-failure data. The workflow implemented in the supplied notebook is summarised below.

1. **Data acquisition:** Load the four subsets and their training, test and RUL files.
2. **Data inspection:** Examine dimensions, data types, descriptive statistics, engine counts and RUL distributions.
3. **Data-quality assessment:** Check missing values, duplicate rows, cycle ordering, cycle continuity, negative RUL values and zero-variance features.
4. **Engine-level split:** Separate training engines into training and validation groups using an 80:20 `GroupShuffleSplit` with seed 42. This is intended to prevent the same engine appearing in both groups.
5. **Operating-regime identification:** Treat FD001 and FD003 as single-regime subsets. For FD002 and FD004, use K-means with six clusters on the operating settings.
6. **Preprocessing:** Fit feature selection and regime-wise sensor standardisation using training engines only, then apply the fitted transformations to validation and test data.
7. **RUL preparation:** Retain the uncapped RUL and create a training target capped at 125 cycles.
8. **Sequence construction:** Create 30-cycle sliding windows for the recurrent models.
9. **Feature engineering:** For the tabular models, calculate the last value, mean, standard deviation and slope for each selected sensor within each window.
10. **Model training and tuning:** Train the candidate models, select configurations using validation RMSE, and repeat the selected configurations across three random seeds (42, 43 and 44).
11. **Final evaluation:** Generate one prediction for each official test engine using its last observed 30-cycle window and compare predictions with the official test RUL.
12. **Statistical comparison and reporting:** Summarise results and compare the best ML and DL models using paired error analysis, bootstrap confidence intervals and Holm-adjusted significance tests.

### Models included in the notebook

| Model | Role |
|---|---|
| Ridge Regression | Regularised linear baseline |
| Random Forest | Tree-ensemble regression |
| XGBoost | Gradient-boosted tree regression |
| Support Vector Regression (SVR) | Kernel-based regression |
| LSTM | Recurrent deep learning for sequential sensor data |
| GRU | Recurrent deep learning with update and reset gates |

The three principal ML models are Random Forest, XGBoost and SVR. LSTM and GRU are the two principal deep learning models. Ridge is included as an additional baseline.

### Evaluation metrics

- **RMSE:** Measures the square root of the mean squared prediction error and gives greater weight to large errors. Lower is better.
- **MAE:** Measures the mean absolute prediction error in operating cycles. Lower is better.
- **R²:** Measures the proportion of variance explained by the predictions. Higher is generally better.
- **NASA asymmetric score:** Applies asymmetric penalties to prediction errors, with late RUL predictions (overestimation) penalised more heavily than early predictions. Lower is better.

The notebook also includes a supplementary comparison against capped test targets. The principal test evaluation uses the official, uncapped RUL values at the last observed cycle for each test engine.

## 7. Scope and Boundaries

The project is limited to offline experimentation with the four supplied C-MAPSS subsets. It evaluates predictive performance under simulated degradation and operating conditions.

The project does **not** include:
- Live aircraft-engine data collection or real-time monitoring.
- Integration with aircraft systems or maintenance-management platforms.
- Physical engine experiments.
- Certification or regulatory approval of a maintenance decision system.
- Evidence that benchmark performance will transfer directly to real aircraft operations.

Consequently, results should be interpreted as comparative evidence on a simulated benchmark, not as proof of operational safety or deployment readiness.

## 8. Limitations and Research Considerations

- C-MAPSS is simulated data and cannot represent every feature of real aircraft-engine operation.
- The dataset card identifies only two fault modes.
- Results may be affected by preprocessing choices, sensor selection, RUL capping, window length and hyperparameter-search budget.
- The notebook uses different input representations for the model families: tabular window statistics for ML models and ordered sensor sequences for LSTM/GRU. This is a practical comparison of model pipelines, but it means the architectures do not receive identical representations.
- The notebook uses a single engine-level validation split and a limited number of candidate configurations. Results should therefore be interpreted with these constraints in mind.
- Test-set results should not be used to tune or select models. The documented protocol selects hyperparameters using validation RMSE and uses the official test engines for final evaluation.

## 9. Reproducibility and Software

The notebook is implemented in Python and uses the following main libraries:

- NumPy and Pandas for numerical operations and data handling.
- Matplotlib and Seaborn for visualisation.
- scikit-learn for preprocessing, data splitting, clustering, regression models and evaluation.
- XGBoost for gradient-boosted trees.
- TensorFlow/Keras for LSTM and GRU networks.
- SciPy for statistical testing.

Key experiment settings in the notebook include:

| Setting | Value |
|---|---|
| Subsets | FD001, FD002, FD003, FD004 |
| Random seed for data preparation | 42 |
| Validation proportion | 20% of training engines |
| Training RUL cap | 125 cycles |
| Sliding-window length | 30 cycles |
| Main model seeds | 42, 43, 44 |
| Candidate configurations per tuned model | 4 |
| Deep-learning maximum epochs | 25 |
| Deep-learning batch size | 128 |
| Early-stopping patience | 4 |

The notebook expects the source data to be available as files named `train_FD001.csv`, `test_FD001.csv`, `RUL_FD001.csv`, and the corresponding files for FD002, FD003 and FD004. Confirm that the downloaded Hugging Face files have been arranged or converted into this expected layout before running the notebook. The dataset card describes the repository-level CSV structure, while the notebook uses separate train, test and official RUL files; do not assume these layouts are interchangeable without checking the downloaded files.

## 10. Expected Research Contribution

The intended contribution is a reproducible comparative evaluation of selected ML and DL approaches across four C-MAPSS subsets. The study aims to identify which approaches provide lower prediction errors under different simulated operating conditions, assess the consistency of their performance, and discuss the implications and limitations of using benchmark results for predictive-maintenance research.

The project is not intended to propose a new learning algorithm. Its contribution is the controlled implementation, comparison and critical interpretation of established predictive models.

## 11. Repository Structure

```text
aircraft-engine-rul/
├── README.md
├── CMAPSS_Complete_Pipeline_colob.ipynb
├── data/
│   ├── train_FD001.csv
│   ├── test_FD001.csv
│   ├── RUL_FD001.csv
│   ├── train_FD002.csv
│   ├── test_FD002.csv
│   ├── RUL_FD002.csv
│   ├── train_FD003.csv
│   ├── test_FD003.csv
│   ├── RUL_FD003.csv
│   ├── train_FD004.csv
│   ├── test_FD004.csv
│   └── RUL_FD004.csv
```
