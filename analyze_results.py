"""Post-experiment analysis using mlxp.Reader.

Reads logged results from ./logs/, builds a pandas DataFrame,
and produces summary plots of posterior mean error vs hyperparameters.
"""

import matplotlib.pyplot as plt
import pandas as pd
from mlxp import Reader


def build_dataframe(reader: Reader) -> pd.DataFrame:
    """Query all completed runs and return a flat DataFrame."""
    results = reader.filter(
        query_string="info.status == COMPLETE",
        result_format="pandas",
    )
    return results


def plot_error_vs_lr(df: pd.DataFrame, ax: plt.Axes) -> None:
    """Plot posterior mean error vs learning rate, averaged over seeds."""
    grouped = (
        df.groupby("config.optimizer.lr")["eval.posterior_mean_error"]
        .agg(["mean", "std"])
        .reset_index()
    )
    ax.errorbar(
        grouped["config.optimizer.lr"],
        grouped["mean"],
        yerr=grouped["std"],
        marker="o",
        capsize=4,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Posterior mean error")
    ax.set_title("Error vs Learning Rate")


def plot_error_vs_nsim(df: pd.DataFrame, ax: plt.Axes) -> None:
    """Plot posterior mean error vs number of simulations, averaged over seeds."""
    grouped = (
        df.groupby("config.num_simulations")["eval.posterior_mean_error"]
        .agg(["mean", "std"])
        .reset_index()
    )
    ax.errorbar(
        grouped["config.num_simulations"],
        grouped["mean"],
        yerr=grouped["std"],
        marker="s",
        capsize=4,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulations")
    ax.set_ylabel("Posterior mean error")
    ax.set_title("Error vs Number of Simulations")


def main():
    reader = Reader(src_dir="./logs", refresh=True)

    # Show available fields
    print("Searchable fields:")
    print(reader.searchable)
    print()

    df = build_dataframe(reader)
    print(f"Found {len(df)} completed runs.")
    print()

    # Summary table: group by (lr, num_simulations, hidden_features)
    group_cols = [
        "config.optimizer.lr",
        "config.num_simulations",
        "config.model.hidden_features",
    ]
    summary = (
        df.groupby(group_cols)["eval.posterior_mean_error"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    print("Summary (averaged over seeds):")
    print(summary.to_string(index=False))

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_error_vs_lr(df, axes[0])
    plot_error_vs_nsim(df, axes[1])
    fig.tight_layout()
    fig.savefig("results_summary.png", dpi=150)
    print("\nSaved results_summary.png")


if __name__ == "__main__":
    main()
