from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

(ROOT / "figures").mkdir(exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(
    ROOT / "data" / "Candela_ProjectAssignment3.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").set_index("date").asfreq("D")

target = "bottom_temperature_C"

df["year"] = df.index.year

day = df.index.dayofyear

df["sin_doy"] = np.sin(
    2 * np.pi * (day - 1) / 365.25
)

df["cos_doy"] = np.cos(
    2 * np.pi * (day - 1) / 365.25
)

# ============================================================
# 2. PREPARE ALL POSSIBLE SST LAGS
# ============================================================

lags = pd.DataFrame({
    f"lag_{lag}": df["SST_C"].shift(lag)
    for lag in range(91)
})

df = pd.concat([df, lags], axis=1)

lag_columns = list(lags.columns)

valid = df.dropna(
    subset=[target, "SST_C"]
).copy()

cutoff = valid.index[int(len(valid) * 0.8)]

# Common observations for fair model comparison

data = valid.dropna(
    subset=lag_columns
).copy()

print("\n========== DATA SUMMARY ==========")

print("Original valid days:", len(valid))
print("Common modeling days:", len(data))
print("Chronological cutoff:", cutoff.date())

# ============================================================
# 3. MODEL FUNCTIONS
# ============================================================

def select_lag(train):

    correlations = train[lag_columns].corrwith(
        train[target]
    )

    best_column = correlations.idxmax()

    return int(best_column.split("_")[1])


def get_models(lag):

    return {

        "M0_Seasonality": [
            "sin_doy",
            "cos_doy"
        ],

        "M1_SST": [
            "SST_C"
        ],

        "M2_SST_Seasonality": [
            "SST_C",
            "sin_doy",
            "cos_doy"
        ],

        "M3_SST_Seasonality_Lag": [
            "SST_C",
            "sin_doy",
            "cos_doy",
            f"lag_{lag}"
        ]
    }


def metrics(observed, predicted):

    return {

        "N": len(observed),

        "R2": r2_score(
            observed, predicted
        ),

        "RMSE_C": np.sqrt(
            mean_squared_error(
                observed, predicted
            )
        ),

        "MAE_C": mean_absolute_error(
            observed, predicted
        ),

        "Bias_C": np.mean(
            predicted - observed
        )
    }

# ============================================================
# 4. CHRONOLOGICAL VALIDATION
# ============================================================

train = data.loc[data.index < cutoff].copy()
test = data.loc[data.index >= cutoff].copy()

best_lag = select_lag(train)

models = get_models(best_lag)

chronological_results = []

full = data[
    [target, "SST_C", "source"]
].copy()

full["period"] = np.where(
    full.index < cutoff,
    "Training",
    "Testing"
)

for name, features in models.items():

    model = LinearRegression()

    model.fit(
        train[features],
        train[target]
    )

    full[name] = model.predict(
        data[features]
    )

    predicted = model.predict(
        test[features]
    )

    chronological_results.append({

        "Model": name,
        "Lag_days": best_lag,

        **metrics(
            test[target],
            predicted
        )
    })

chronological = pd.DataFrame(
    chronological_results
)

print("\n========== CHRONOLOGICAL VALIDATION ==========")

print(chronological.round(4).to_string(index=False))

# ============================================================
# 5. FULL HISTORICAL TIME SERIES
# ============================================================

model_name = "M3_SST_Seasonality_Lag"

fig, ax = plt.subplots(figsize=(18, 6))

ax.plot(
    df.index,
    df[target],
    color="black",
    linewidth=0.8,
    label="Observed bottom temperature"
)

fitted = full[model_name].where(
    full["period"] == "Training"
).reindex(df.index)

predicted = full[model_name].where(
    full["period"] == "Testing"
).reindex(df.index)

ax.plot(
    fitted.index,
    fitted,
    color="blue",
    linewidth=0.8,
    alpha=0.8,
    label="Training fitted temperature"
)

ax.plot(
    predicted.index,
    predicted,
    color="darkorange",
    linewidth=0.9,
    label="Independent test prediction"
)

ax.axvline(
    cutoff,
    color="red",
    linestyle="--",
    label="80/20 split"
)

ax.set_title(
    "CB1 Observed and Modeled Near-Bottom Temperature (1999–2026)"
)

ax.set_xlabel("Year")
ax.set_ylabel("Temperature (°C)")
ax.legend(loc="upper left")
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    ROOT / "figures" / "CB1_full_historical_regression.png",
    dpi=300
)

plt.close()

# ============================================================
# 6. ANNUAL DATA AVAILABILITY
# ============================================================

availability = df.groupby("year").agg(

    calendar_days=(target, "size"),

    valid_days=(target, "count")

)

availability["availability_percent"] = (
    100 * availability["valid_days"]
    / availability["calendar_days"]
)

fig, ax = plt.subplots(figsize=(15, 5))

ax.bar(
    availability.index,
    availability["availability_percent"],
    color="steelblue"
)

ax.set_ylim(0, 105)

ax.set_title(
    "CB1 Annual Near-Bottom Temperature Data Availability"
)

ax.set_ylabel("Available observations (%)")
ax.set_xlabel("Year")
ax.set_xticks(availability.index)
ax.tick_params(axis="x", rotation=90)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    ROOT / "figures" / "CB1_annual_data_availability.png",
    dpi=300
)

plt.close()

# ============================================================
# 7. FIVE-FOLD BLOCKED VALIDATION BY YEAR
# ============================================================

cv = GroupKFold(n_splits=5)

fold_results = []
all_predictions = []

buffer_days = 90

for fold, (train_idx, test_idx) in enumerate(

    cv.split(
        data,
        groups=data["year"]
    ),

    start=1

):

    fold_train = data.iloc[train_idx].copy()
    fold_test = data.iloc[test_idx].copy()

    test_years = sorted(
        fold_test["year"].unique()
    )

    # Exclude training observations within
    # 90 days of each held-out calendar year

    keep = np.ones(
        len(fold_train),
        dtype=bool
    )

    for year in test_years:

        start = (
            pd.Timestamp(f"{year}-01-01")
            - pd.Timedelta(days=buffer_days)
        )

        end = (
            pd.Timestamp(f"{year}-12-31")
            + pd.Timedelta(days=buffer_days)
        )

        keep &= ~(
            (fold_train.index >= start)
            & (fold_train.index <= end)
        )

    fold_train = fold_train.loc[keep]

    lag = select_lag(fold_train)

    fold_models = get_models(lag)

    print(f"\n========== FOLD {fold} ==========")

    print("Held-out years:", test_years)
    print("Training days:", len(fold_train))
    print("Testing days:", len(fold_test))
    print("Optimal lag:", lag)

    for name, features in fold_models.items():

        model = LinearRegression()

        model.fit(
            fold_train[features],
            fold_train[target]
        )

        predicted = model.predict(
            fold_test[features]
        )

        fold_results.append({

            "Fold": fold,
            "Model": name,
            "Lag_days": lag,
            "Training_days": len(fold_train),
            "Test_years": str(test_years),

            **metrics(
                fold_test[target],
                predicted
            )
        })

        temp = fold_test[
            [target, "source", "year"]
        ].copy()

        temp["Fold"] = fold
        temp["Model"] = name
        temp["Predicted_C"] = predicted

        temp["Error_C"] = (
            predicted - temp[target]
        )

        all_predictions.append(temp)

fold_results = pd.DataFrame(fold_results)

cv_predictions = pd.concat(
    all_predictions
).sort_index()

# ============================================================
# 8. OVERALL BLOCKED VALIDATION PERFORMANCE
# ============================================================

summary = []

for name, group in cv_predictions.groupby("Model"):

    summary.append({

        "Model": name,

        **metrics(
            group[target],
            group["Predicted_C"]
        )
    })

cv_summary = pd.DataFrame(summary)

print("\n========== BLOCKED VALIDATION ==========")

print(
    cv_summary.round(4).to_string(index=False)
)

# ============================================================
# 9. ANNUAL PREDICTION ERRORS
# ============================================================

selected = cv_predictions.loc[
    cv_predictions["Model"] == model_name
].copy()

annual = []

for year, group in selected.groupby("year"):

    annual.append({

        "Year": year,
        "N": len(group),

        "RMSE_C": np.sqrt(
            np.mean(group["Error_C"] ** 2)
        ),

        "MAE_C": np.mean(
            np.abs(group["Error_C"])
        ),

        "Bias_C": group["Error_C"].mean()
    })

annual = pd.DataFrame(annual)

fig, ax = plt.subplots(figsize=(15, 5))

ax.bar(
    annual["Year"],
    annual["RMSE_C"],
    color="darkorange"
)

ax.set_title(
    "CB1 Annual RMSE — Held-Out Year Validation"
)

ax.set_xlabel("Year")
ax.set_ylabel("RMSE (°C)")
ax.set_xticks(availability.index)
ax.tick_params(axis="x", rotation=90)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    ROOT / "figures" / "CB1_annual_validation_RMSE.png",
    dpi=300
)

plt.close()

# ============================================================
# 10. PERFORMANCE BY DATA SOURCE
# ============================================================

source_results = []

for source, group in selected.groupby("source"):

    source_results.append({

        "Source": source,
        "N": len(group),

        "Years": group["year"].nunique(),

        "RMSE_C": np.sqrt(
            np.mean(group["Error_C"] ** 2)
        ),

        "MAE_C": np.mean(
            np.abs(group["Error_C"])
        ),

        "Bias_C": group["Error_C"].mean()
    })

source_results = pd.DataFrame(source_results)

source_results = source_results.sort_values(
    "N",
    ascending=False
)

print("\n========== PERFORMANCE BY SOURCE ==========")

print(
    source_results.round(4).to_string(index=False)
)

# Plot sources with at least 100 observations

source_plot = source_results.loc[
    source_results["N"] >= 100
]

if not source_plot.empty:

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.barh(
        source_plot["Source"].astype(str),
        source_plot["RMSE_C"],
        color="teal"
    )

    ax.set_xlabel("RMSE (°C)")

    ax.set_title(
        "CB1 Prediction Error by Data Source"
    )

    ax.grid(axis="x", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        ROOT / "figures" / "CB1_validation_by_source.png",
        dpi=300
    )

    plt.close()

# ============================================================
# 11. COMPARE VALIDATION STRATEGIES
# ============================================================

comparison = chronological[
    ["Model", "R2", "RMSE_C", "MAE_C"]
].merge(

    cv_summary[
        ["Model", "R2", "RMSE_C", "MAE_C"]
    ],

    on="Model",

    suffixes=(
        "_chronological",
        "_blocked"
    )
)

x = np.arange(len(comparison))

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - 0.18,
    comparison["RMSE_C_chronological"],
    width=0.36,
    color="steelblue",
    label="Chronological"
)

ax.bar(
    x + 0.18,
    comparison["RMSE_C_blocked"],
    width=0.36,
    color="darkorange",
    label="Blocked by year"
)

ax.set_xticks(x)
ax.set_xticklabels(
    comparison["Model"],
    rotation=15
)

ax.set_ylabel("RMSE (°C)")

ax.set_title(
    "CB1 Comparison of Validation Strategies"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    ROOT / "figures" / "CB1_validation_strategy_comparison.png",
    dpi=300
)

plt.close()

# ============================================================
# 12. SAVE RESULTS
# ============================================================

full.to_csv(
    ROOT / "results" / "CB1_full_historical_predictions.csv"
)

availability.to_csv(
    ROOT / "results" / "CB1_annual_data_availability.csv"
)

chronological.to_csv(
    ROOT / "results" / "CB1_historical_chronological_metrics.csv",
    index=False
)

fold_results.to_csv(
    ROOT / "results" / "CB1_blocked_fold_metrics.csv",
    index=False
)

cv_summary.to_csv(
    ROOT / "results" / "CB1_blocked_validation_summary.csv",
    index=False
)

cv_predictions.to_csv(
    ROOT / "results" / "CB1_blocked_validation_predictions.csv"
)

annual.to_csv(
    ROOT / "results" / "CB1_annual_validation_errors.csv",
    index=False
)

source_results.to_csv(
    ROOT / "results" / "CB1_validation_by_source.csv",
    index=False
)

comparison.to_csv(
    ROOT / "results" / "CB1_validation_strategy_comparison.csv",
    index=False
)

print("\n========== VALIDATION COMPARISON ==========")

print(
    comparison.round(4).to_string(index=False)
)

print("\n========== ANALYSIS COMPLETE ==========")

