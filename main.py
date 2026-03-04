from typing import Callable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm
from sklearn.base import BaseEstimator


class NadarayaWatsonKernelRegressorUnivariate(BaseEstimator):
    """Univariate Nadaraya-Watson Kernel Regressor."""

    def __init__(self, *, kernel: Callable = norm.pdf, bandwidth: float):
        self.kernel = kernel
        self.bandwidth = bandwidth

    def fit(self, X: np.ndarray | pd.Series, y: np.ndarray | pd.Series):
        self.X = X
        self.y = y

    def predict(self, X: np.ndarray):
        # To parrelize the computation of the predictions we use numpy broadcasting
        # `X - np.array([self.X])` will return a weight matrix of size (training_n X test_n)
        weights = self.kernel((np.array([self.X]).T - X) / self.bandwidth)
        denom = weights.sum(axis=0)
        numer = (weights.T * self.y).sum(axis=1)

        return numer / denom


def load_data():
    cdc_health = pd.read_csv("CDC_data_males.csv")
    cdc_health["bmi"] = cdc_health["weight"] / np.power(cdc_health["height"], 2)
    return cdc_health


def plot_estimators(
    x: np.ndarray, y: np.ndarray, series: List[dict], out_fp: str, title: str
):
    """Plots a scatterplot of the data and results from different estimators.
    Returns nothing, simply saves the plot to specified path.

    Parameters
    ----------
    x: np.ndarray
        array of data points to plot (xs)

    y: np.ndarray
        array of data points to plot (ys), must be same shape as x

    series: dict
        structured dictionary of dictionaries describing series to plot, each sub-dict
        must have fields `x`, `y`, `label`

    out_fp: str
        filepath to save to
    """
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.rcParams["figure.dpi"] = 200
    plt.rcParams["text.usetex"] = True
    fig, ax = plt.subplots()

    ax.scatter(x, y, s=8, color="gray", alpha=0.1)
    for s in series:
        ax.plot(s["x"], s["y"], label=s["label"])

    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_xlabel("Age")
    ax.set_ylabel("BMI")

    plt.savefig(out_fp)


def plot_ci(x, y, se, out_fp="c_kernel_regression_ci.png"):
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.rcParams["figure.dpi"] = 200
    plt.rcParams["text.usetex"] = True
    fig, ax = plt.subplots()

    ax.plot(x, y, color="black")
    ax.plot(x, y + se, color="red", linestyle="--")
    ax.plot(x, y - se, color="red", linestyle="--")

    ax.set_ylabel("BMI")
    ax.set_xlabel("Age")
    ax.set_title(r"(b) \& (c) Confidence Intervals for Kernal Regression")

    plt.savefig(out_fp)


def calculate_loo_bandwidth(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    n = x.shape[0]

    # Search around a rule-of-thumb scale.
    rot_bandwidth = np.std(x) * np.power(n, -1 / 5)
    bandwidth_grid = np.linspace(0.2 * rot_bandwidth, 2.5 * rot_bandwidth, 80)
    loo_mse = np.empty_like(bandwidth_grid)

    for i, bandwidth in enumerate(bandwidth_grid):
        weights = norm.pdf((x[:, None] - x[None, :]) / bandwidth)
        np.fill_diagonal(weights, 0.0)  # LOO: drop each point's self-weight.

        denom = weights.sum(axis=1)
        numer = weights @ y
        y_hat_loo = np.divide(
            numer, denom, out=np.full(n, np.nan, dtype=float), where=denom > 0
        )
        loo_mse[i] = np.nanmean((y - y_hat_loo) ** 2)

    return bandwidth_grid[np.nanargmin(loo_mse)]


def main():
    cdc_health = load_data()
    cdc_health.head()

    x = np.array(cdc_health["age"])
    y = np.array(cdc_health["bmi"])
    x_test = np.arange(20, 71)

    # Part (a)
    # rule-of-thumb bandwidth with c = 1, based on normal density
    rot_bandwidth = np.std(x) * np.power(x.shape[0], -1 / 5)
    rot_kernel_regressor = NadarayaWatsonKernelRegressorUnivariate(
        bandwidth=rot_bandwidth
    )

    rot_kernel_regressor.fit(x, y)
    y_rot = rot_kernel_regressor.predict(x_test)

    loo_bandwidth = calculate_loo_bandwidth(x, y)
    loo_kernel_regressor = NadarayaWatsonKernelRegressorUnivariate(
        bandwidth=loo_bandwidth
    )
    loo_kernel_regressor.fit(x, y)
    y_loo = loo_kernel_regressor.predict(x_test)

    series_to_plot = [
        {"x": x_test, "y": y_rot, "label": "Kernel Regression (ROT)"},
        {"x": x_test, "y": y_loo, "label": "Kernel Regression (LOO)"},
    ]

    plot_estimators(
        x,
        y,
        series_to_plot,
        "nw_regression.png",
        "(a) Kernel Regression with Different Bandwidths",
    )
    # Parts (b) & (c) CI's with an undersmoothed estimator
    undersmooth_bandwidth = 1.05 * np.std(x) * np.power(x.shape[0], -2 / 5)
    us_kernel_regressor = NadarayaWatsonKernelRegressorUnivariate(
        bandwidth=undersmooth_bandwidth
    )
    us_kernel_regressor.fit(x, y)
    y_us = us_kernel_regressor.predict(x_test)

    # estimate sigma^2(x)
    var_regressor = NadarayaWatsonKernelRegressorUnivariate(
        bandwidth=undersmooth_bandwidth
    )
    var_regressor.fit(x, np.power(y, 2))
    y_squared = var_regressor.predict(x_test)

    # auxillary estimations needed for calculating valid CI
    sigma_x = y_squared - (y_us**2)
    B = 1 / (2 * np.sqrt(np.pi))
    f_x = gaussian_kde(x).pdf(x_test)

    critical_value = np.abs(norm.ppf(0.05))
    n = x.shape[0]

    se = critical_value * np.sqrt((sigma_x * B) / (f_x * undersmooth_bandwidth * n))

    plot_ci(x_test, y_us, se)


if __name__ == "__main__":
    main()
