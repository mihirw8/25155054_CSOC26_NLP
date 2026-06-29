import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# Create plots folder
# ==========================================================

os.makedirs("plots", exist_ok=True)


# ==========================================================
# Read CSV Files
# ==========================================================

tiny = pd.read_csv("results/tiny_results.csv")
small = pd.read_csv("results/small_results.csv")
medium = pd.read_csv("results/medium_results.csv")

small10 = pd.read_csv("results/small_10.csv")
small25 = pd.read_csv("results/small_25.csv")
small50 = pd.read_csv("results/small_50.csv")
small100 = pd.read_csv("results/small_100.csv")


# ==========================================================
# Helper Function
# ==========================================================

def extract_best_result(df):
    """
    Returns:
        best validation loss
        non-embedding parameters
    """

    best_val_loss = df["best_val_loss"].iloc[-1]
    params = df["non_embedding_params"].iloc[0]

    return best_val_loss, params


# ==========================================================
# Extract Parameter Sweep Results
# ==========================================================

tiny_loss, tiny_params = extract_best_result(tiny)
small_loss, small_params = extract_best_result(small)
medium_loss, medium_params = extract_best_result(medium)

parameter_counts = np.array([
    tiny_params,
    small_params,
    medium_params
])

parameter_losses = np.array([
    tiny_loss,
    small_loss,
    medium_loss
])


# ==========================================================
# Extract Data Sweep Results
# ==========================================================

data_losses = np.array([
    extract_best_result(small10)[0],
    extract_best_result(small25)[0],
    extract_best_result(small50)[0],
    extract_best_result(small100)[0]
])

# Total number of training tokens
total_train_tokens = 215617

data_sizes = np.array([
    int(total_train_tokens * 0.10),
    int(total_train_tokens * 0.25),
    int(total_train_tokens * 0.50),
    total_train_tokens
])


# ==========================================================
# Scaling Law Fitting
# ==========================================================

def fit_scaling_law(x, y):

    log_x = np.log(x)
    log_y = np.log(y)

    slope, intercept = np.polyfit(
        log_x,
        log_y,
        1
    )

    exponent = -slope

    return exponent, slope, intercept


alpha, parameter_slope, parameter_intercept = fit_scaling_law(
    parameter_counts,
    parameter_losses
)

beta, data_slope, data_intercept = fit_scaling_law(
    data_sizes,
    data_losses
)

gamma = alpha / beta


# ==========================================================
# Print Results
# ==========================================================

print("=" * 60)
print("Scaling Law Results")
print("=" * 60)

print(f"Alpha (Parameter Scaling): {alpha:.4f}")
print(f"Beta  (Data Scaling):      {beta:.4f}")
print(f"Gamma (α / β):             {gamma:.4f}")

print("=" * 60)


# ==========================================================
# Plot
# ==========================================================

plt.figure(figsize=(12,5))


# ---------------- Parameter Scaling ---------------- #

plt.subplot(1,2,1)

plt.scatter(
    parameter_counts,
    parameter_losses,
    s=70,
    label="Observed"
)

x = np.linspace(
    parameter_counts.min(),
    parameter_counts.max(),
    100
)

predicted = np.exp(
    parameter_slope * np.log(x) +
    parameter_intercept
)

plt.plot(
    x,
    predicted,
    linewidth=2,
    label="Scaling Law Fit"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Non-Embedding Parameters")
plt.ylabel("Best Validation Loss")
plt.title("Parameter Scaling")

plt.grid(True)
plt.legend()


# ---------------- Data Scaling ---------------- #

plt.subplot(1,2,2)

plt.scatter(
    data_sizes,
    data_losses,
    s=70,
    label="Observed"
)

x = np.linspace(
    data_sizes.min(),
    data_sizes.max(),
    100
)

predicted = np.exp(
    data_slope * np.log(x) +
    data_intercept
)

plt.plot(
    x,
    predicted,
    linewidth=2,
    label="Scaling Law Fit"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Training Tokens")
plt.ylabel("Best Validation Loss")
plt.title("Data Scaling")

plt.grid(True)
plt.legend()


# ==========================================================
# Save Plot
# ==========================================================

plt.tight_layout()

plt.savefig(
    "plots/scaling_laws.png",
    dpi=300,
    bbox_inches = "tight"
)

plt.show()