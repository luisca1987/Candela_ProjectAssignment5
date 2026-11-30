from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

(ROOT / "figures").mkdir(exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# ============================================================
# 1. LOAD DAILY TEMPERATURE DATA
# ============================================================

df = pd.read_csv(
    ROOT / "data" / "Candela_ProjectAssignment3.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").set_index("date")

# Ensure that each row represents one calendar day
df = df.asfreq("D")

# ============================================================
# 2. CREATE SEASONAL PREDICTORS
# ============================================================

day = df.index.dayofyear

df["sin_doy"] = np.sin(
    2 * np.pi * (day - 1) / 365.25
)

df["cos_doy"] = np.cos(
    2 * np.pi * (day - 1) / 365.25
)

# ============================================================
# 3. CHRONOLOGICAL 80/20 SPLIT
# ============================================================

valid = df.dropna(
    subset=["SST_C", "bottom_temperature_C"]
)

split = int(len(valid) * 0.8)
cutoff = valid.index[split]

print("\n========== DATA SPLIT ==========")

print("Valid observations:", len(valid))
print("Training observations:", split)
print("Testing observations:", len(valid) - split)
print("Test period begins:", cutoff.date())

# ============================================================
# 4. SELECT OPTIMAL SST LAG
#    USING TRAINING DATA ONLY
# ============================================================

lag_results = []

for lag in range(91):

    lagged = df["SST_C"].shift(lag)

    temp = pd.DataFrame({
        "SST_lag": lagged,
        "bottom": df["bottom_temperature_C"]
    })

    temp = temp.loc[temp.index < cutoff].dropna()

    correlation = temp["SST_lag"].corr(
        temp["bottom"]
    )

    lag_results.append({
        "lag_days": lag,
        "correlation": correlation,
        "paired_days": len(temp)
    })

lag_df = pd.DataFrame(lag_results)

best = lag_df.loc[
    lag_df["correlation"].idxmax()
]

best_lag = int(best["lag_days"])

print("\n========== OPTIMAL LAG ==========")

print("Best lag:", best_lag, "days")
print("Correlation:", round(best["correlation"], 4))

df["SST_lag"] = df["SST_C"].shift(best_lag)

lag_df.to_csv(
    ROOT / "results" / "CB1_training_lag_correlations.csv",
    index=False
)

# ============================================================
# 5. PREPARE COMMON MODEL DATASET
# ============================================================

data = df.dropna(
    subset=[
        "SST_C",
        "bottom_temperature_C",
        "sin_doy",
        "cos_doy",
        "SST_lag"
    ]
).copy()

train = data.loc[data.index < cutoff].copy()
test = data.loc[data.index >= cutoff].copy()

target = "bottom_temperature_C"

print("\n========== FINAL MODEL DATA ==========")
print("Training days:", len(train))
print("Testing days:", len(test))
print("Training start:", train.index.min().date())
print("Training end:", train.index.max().date())
print("Testing start:", test.index.min().date())
print("Testing end:", test.index.max().date())

# ============================================================
# 6. DEFINE REGRESSION MODELS
# ============================================================

models = {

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
        "SST_lag"
    ]
}

# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

results = []
coefficients = []

predictions = test[
    ["SST_C", "bottom_temperature_C"]
].copy()

for name, features in models.items():

    X_train = train[features]
    y_train = train[target]

    X_test = test[features]
    y_test = test[target]

    model = LinearRegression()
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    predictions[name] = test_pred

    results.append({

        "Model": name,

        "Train_R2": r2_score(
            y_train, train_pred
        ),

        "Test_R2": r2_score(
            y_test, test_pred
        ),

        "Test_RMSE_C": np.sqrt(
            mean_squared_error(y_test, test_pred)
        ),

        "Test_MAE_C": mean_absolute_error(
            y_test, test_pred
        )
    })

    coefficients.append({
        "Model": name,
        "Predictor": "Intercept",
        "Coefficient": model.intercept_
    })

    for feature, coef in zip(
        features, model.coef_
    ):

        coefficients.append({
            "Model": name,
            "Predictor": feature,
            "Coefficient": coef
        })

results = pd.DataFrame(results)

print("\n========== MODEL PERFORMANCE ==========")

print(
    results.round(4).to_string(index=False)
)

best_model = results.loc[
    results["Test_RMSE_C"].idxmin(),
    "Model"
]

print("\nLowest test RMSE:", best_model)

# ============================================================
# 8. EXPORT RESULTS
# ============================================================

results.to_csv(
    ROOT / "results" / "CB1_regression_model_performance.csv",
    index=False
)

predictions.to_csv(
    ROOT / "results" / "CB1_regression_test_predictions.csv"
)

pd.DataFrame(coefficients).to_csv(
    ROOT / "results" / "CB1_regression_coefficients.csv",
    index=False
)

# ============================================================
# 9. FIGURE 1: TRAINING LAG CORRELATION
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    lag_df["lag_days"],
    lag_df["correlation"],
    color="black"
)

ax.axvline(
    best_lag,
    color="red",
    linestyle="--",
    label=f"Optimal lag: {best_lag} days"
)

ax.set_xlabel("SST lag (days)")
ax.set_ylabel("Pearson correlation")
ax.set_title("CB1 Training Period: SST–Bottom Temperature Lag")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    ROOT / "figures" / "CB1_regression_optimal_lag.png",
    dpi=300
)
plt.close()

# ============================================================
# 10. FIGURE 2: OBSERVED VS PREDICTED TIME SERIES
# ============================================================

fig, ax = plt.subplots(figsize=(15, 6))

plot_data = predictions.asfreq("D")

ax.plot(
    plot_data.index,
    plot_data[target],
    color="black",
    linewidth=1.2,
    label="Observed"
)

colors = ["gray", "orange", "green", "blue"]

for (name, features), color in zip(
    models.items(), colors
):

    ax.plot(
        plot_data.index,
        plot_data[name],
        color=color,
        linewidth=0.8,
        alpha=0.8,
        label=name
    )

ax.set_title(
    "CB1 Near-Bottom Temperature: Independent Test Period"
)

ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    ROOT / "figures" / "CB1_regression_test_timeseries.png",
    dpi=300
)
plt.close()

# ============================================================
# 11. FIGURE 3: OBSERVED VS PREDICTED SCATTER
# ============================================================

fig, axes = plt.subplots(
    2, 2, figsize=(11, 10)
)

observed = predictions[target]

values = predictions[
    [target] + list(models)
].to_numpy()

low = np.nanmin(values)
high = np.nanmax(values)

for ax, name in zip(
    axes.flatten(), models
):

    predicted = predictions[name]

    r2 = r2_score(observed, predicted)

    rmse = np.sqrt(
        mean_squared_error(observed, predicted)
    )

    ax.scatter(
        observed,
        predicted,
        s=8,
        alpha=0.25
    )

    ax.plot(
        [low, high],
        [low, high],
        "k--"
    )

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")

    ax.set_title(
        f"{name}\nR² = {r2:.3f}, RMSE = {rmse:.3f} °C"
    )

    ax.set_xlabel("Observed temperature (°C)")
    ax.set_ylabel("Predicted temperature (°C)")
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    ROOT / "figures" / "CB1_regression_observed_vs_predicted.png",
    dpi=300
)
plt.close()

# ============================================================
# 12. FIGURE 4: MODEL PERFORMANCE COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    results["Model"],
    results["Test_RMSE_C"]
)

ax.set_ylabel("Test RMSE (°C)")
ax.set_title("CB1 Regression Model Comparison")
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(
    ROOT / "figures" / "CB1_regression_model_comparison.png",
    dpi=300
)
plt.close()

print("\n========== ANALYSIS COMPLETE ==========")
print("All results and figures saved.")

