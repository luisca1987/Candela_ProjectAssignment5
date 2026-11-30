# Predictive Analytics of Near-Bottom Temperature at CB1

**Author:** Luis Candela

**Institution:** Unity Environmental University

**Program:** M.S. Environmental Data Analytics

**Course:** ENV 620 - Big Data in Environmental Science

**Assignment:** Week 5 Course Project - Predictive Analytics

## 1. Introduction

Understanding temperature variability in the Gulf of Alaska
is important for evaluating marine ecosystem conditions.
Long-term oceanographic moorings provide valuable
subsurface observations, but instrument failures and
deployment gaps can interrupt these records.

This project investigates whether satellite-derived sea
surface temperature (SST) can be used to estimate daily
near-bottom temperature at the CB1 mooring, located at
the head of Chiniak Trough near Kodiak Island, Alaska.

## 2. Research Question

How accurately can sea surface temperature, seasonality,
and thermal lag estimate daily near-bottom temperature
at CB1, and how consistent is model performance across
historical periods?

## 3. Data Sources

### Sea Surface Temperature

- Source: Copernicus Marine Service
- Product: OSTIA historical sea surface temperature
- Temporal resolution: Daily
- Spatial resolution: 0.05 degrees
- Variable: analysed_sst
- Study period: 1999-2026
- Units: Degrees Celsius after conversion from Kelvin

### Near-Bottom Temperature

- Source: NOAA PMEL / EcoFOCI CB1 mooring observations
- Location: Chiniak Trough, Gulf of Alaska
- Study period: 1999-2026
- Instrument sources: SBE37, RCM, and MT
- Temporal resolution: Daily averages
- Units: Degrees Celsius

### Integrated Dataset

The integrated dataset contains 10,043 daily records,
including 8,795 valid paired surface and near-bottom
temperature observations.

| Variable | Description |
|---|---|
| date | Observation date |
| SST_C | Daily sea surface temperature |
| bottom_temperature_C | Daily near-bottom temperature |
| source | Near-bottom temperature data source |

Missing bottom temperature observations were retained
in the dataset but excluded from model fitting and
validation. No interpolation was applied.

## 4. Methodology

Four ordinary least-squares regression models were
developed to evaluate the contributions of SST,
seasonality, and lagged SST.

| Model | Predictors |
|---|---|
| M0 | Seasonality |
| M1 | SST |
| M2 | SST and seasonality |
| M3 | SST, seasonality, and lagged SST |

Seasonality was represented using sine and cosine
transformations of the day of year.

Feature scaling was not required for ordinary
least-squares regression. Instrument source was used
for performance assessment rather than as a predictor,
so categorical encoding was not required.

SST lags between 0 and 90 days were evaluated using
Pearson correlation within the training data only.

## 5. Model Validation

### Chronological Validation

The dataset was divided chronologically into:

- Training: 7,036 daily observations (80%)
- Testing: 1,759 daily observations (20%)
- Testing period begins: April 3, 2019

This approach preserves temporal ordering and evaluates
the model using more recent observations.

### Blocked Validation by Year

Five-fold grouped validation was performed using entire
calendar years as testing groups.

A 90-day exclusion buffer was applied around held-out
years to reduce temporal dependence between training
and testing observations.

The optimal SST lag was recalculated independently
within each training fold.

Model performance was evaluated using:

- Coefficient of determination (R2)
- Root mean squared error (RMSE)
- Mean absolute error (MAE)
- Mean signed prediction error (bias)

## 6. Results

### Chronological Validation

| Model | R2 | RMSE (C) | MAE (C) |
|---|---:|---:|---:|
| M0 | 0.8107 | 0.6993 | 0.5306 |
| M1 | 0.7129 | 0.8611 | 0.7014 |
| M2 | 0.8548 | 0.6124 | 0.4791 |
| M3 | 0.8734 | 0.5719 | 0.4665 |

### Blocked Validation

| Model | R2 | RMSE (C) | MAE (C) |
|---|---:|---:|---:|
| M0 | 0.7603 | 0.7976 | 0.6231 |
| M1 | 0.7138 | 0.8716 | 0.7179 |
| M2 | 0.8561 | 0.6181 | 0.4842 |
| M3 | 0.8758 | 0.5741 | 0.4524 |

### Optimal SST Lag

The chronological training dataset produced an optimal
SST lag of 25 days.

Optimal lags across the five blocked validation folds
ranged from 23 to 25 days.

![Optimal SST Lag](figures/CB1_regression_optimal_lag.png)

### Historical Temperature Estimation

![Historical Regression](figures/CB1_full_historical_regression.png)

### Model Validation

![Observed vs Predicted](figures/CB1_regression_observed_vs_predicted.png)

![Validation Comparison](figures/CB1_validation_strategy_comparison.png)

## 7. Potential Observational Bias

Because the dataset spans multiple decades and includes
different instrument sources, model performance was
evaluated across historical periods and instrument
sources.

| Source | Observations | RMSE (C) | Bias (C) |
|---|---:|---:|---:|
| SBE37 | 7129 | 0.5749 | -0.0235 |
| RCM | 1571 | 0.5756 | 0.0351 |
| MT | 95 | 0.4863 | -0.3814 |

SBE37 and RCM observations produced nearly identical
aggregate prediction errors. However, differences in
instrument accuracy, deployment depth, sampling
frequency, and environmental conditions cannot be
isolated using these results alone.

The smaller MT sample limits meaningful comparison.

![Data Availability](figures/CB1_annual_data_availability.png)

![Annual Validation](figures/CB1_annual_validation_RMSE.png)

![Instrument Comparison](figures/CB1_validation_by_source.png)

## 8. Interpretation

Multiple linear regression was applied to daily temperature
observations from 1999-2026 to evaluate whether sea surface
temperature (SST) could estimate near-bottom temperature
at CB1 in Chiniak Trough. The best-performing model
combined SST, seasonality, and a 25-day SST lag, achieving
an R2 of 0.873, RMSE of 0.572°C, and MAE of 0.467°C using
a chronological 80/20 split. Blocked validation by year
produced comparable results (R2 = 0.876; RMSE = 0.574°C),
supporting model reliability across historical periods.
Optimal lags remained between 23 and 25 days, suggesting
a consistent delayed thermal relationship. Similar
prediction errors between SBE37 and RCM observations
suggest comparable predictive performance across
instrument sources. However, uneven data availability,
potential instrumentation differences, temporal
autocorrelation, and unmodeled processes such as
stratification, mixing, and circulation limit
interpretation. Overall, incorporating seasonality and
lagged SST improved near-bottom temperature estimation
compared with SST alone.

## 9. Limitations

- Uneven historical data availability.
- Potential differences between instrument sources.
- Temporal autocorrelation in daily temperature data.
- Shared seasonality may contribute to lag correlations.
- Linear regression may not capture nonlinear processes.
- Wind, circulation, mixing, and stratification were
  not included as predictors.
- The model estimates bottom temperature using available
  SST rather than forecasting future SST conditions.
- The 90-day validation buffer is a methodological
  choice, not an established decorrelation timescale.
- Blocked validation evaluates historical generalization
  rather than strictly forward-in-time forecasting.
- Data availability in 2026 refers only to the portion
  of the year included in the study.

## 10. Reproducing the Analysis

Install the required Python libraries:

    pip install -r requirements.txt

Run the primary regression analysis:

    python scripts/CB1_predictive_regression.py

Run the historical validation and bias assessment:

    python scripts/CB1_historical_validation.py

Figures are saved in the figures directory.
Numerical outputs are saved in the results directory.

The analysis is reproducible from the included
integrated daily temperature dataset.

## 11. References and Data Attribution

Copernicus Marine Service. OSTIA historical sea surface
temperature dataset.
https://marine.copernicus.eu/

NOAA Pacific Marine Environmental Laboratory.
Ecosystems and Fisheries-Oceanography Coordinated
Investigations (EcoFOCI).
https://www.pmel.noaa.gov/foci/

Exact dataset identifiers, versions, and formal
data citations should be confirmed before submission.

