"""Post-experiment analysis: compute C2ST and aggregate over seeds.

Loads posteriors from completed runs via mlxp.Reader, evaluates them
against sbibm reference samples using C2ST, and produces summary plots.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sbibm
from sbibm.metrics import c2st
from mlxp import Reader


def main():
    reader = Reader(src_dir="./logs", refresh=True)

    print("Searchable fields:")
    print(reader.searchable)
    print()

    results = reader.filter(
        query_string="info.status == 'COMPLETE' & config.num_observation == 1",
    )
    print(f"Found {len(results)} completed runs.")
    if len(results) == 0:
        return

    print(
        "Config difference between runs : ",
        results.diff(),
    )

    # --- Compute C2ST for each run ---
    task = sbibm.get_task("two_moons")

    rows = []
    for run in results:
        num_obs = run["config.num_observation"]
        observation = task.get_observation(num_observation=num_obs)
        reference_samples = task.get_reference_posterior_samples(
            num_observation=num_obs
        )

        artifact_dict = run["artifact.pickle."]
        posterior = artifact_dict["posterior"].load()

        # --- Get num posterior sample for eval ---
        num_posterior_samples = run["config.eval.num_posterior_samples"]

        posterior_samples = posterior.sample((num_posterior_samples,), x=observation)

        score = float(
            c2st(reference_samples[:num_posterior_samples], posterior_samples)
        )
        rows.append(
            {
                "estimator": run["config.estimator.name"],
                "arch": run["config.model.arch"],
                "num_simulations": run["config.num_simulations"],
                "seed": run["config.seed"],
                "c2st": score,
            }
        )
        print(
            f"  Run {run['info.logger.log_id']}: "
            f"estimator={rows[-1]['estimator']}, "
            f"n_sim={rows[-1]['num_simulations']}, "
            f"seed={rows[-1]['seed']}, "
            f"C2ST={score:.3f}"
        )

    df = pd.DataFrame(rows)

    # --- Summary table ---
    group_cols = ["estimator", "arch", "num_simulations"]
    summary = df.groupby(group_cols)["c2st"].agg(["mean", "std", "count"]).reset_index()

    print("\nC2ST Summary (mean ± std over seeds):")
    for _, row in summary.iterrows():
        std_str = f" ± {row['std']:.3f}" if row["count"] > 1 else ""
        print(
            f"  {row['estimator']:>3s} / {row['arch']:<6s} "
            f"n_sim={int(row['num_simulations']):>5d}: "
            f"C2ST = {row['mean']:.3f}{std_str} (n={int(row['count'])})"
        )

    # --- Plot: C2ST vs num_simulations per estimator/arch ---
    fig, ax = plt.subplots(figsize=(8, 5))

    for (est, arch), grp in df.groupby(["estimator", "arch"]):
        agg = grp.groupby("num_simulations")["c2st"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            agg["num_simulations"],
            agg["mean"],
            yerr=agg["std"],
            marker="o",
            capsize=4,
            label=f"{est}/{arch}",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of simulations")
    ax.set_ylabel("C2ST")
    ax.set_title("Two Moons: C2ST vs Training Budget")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Chance")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results_c2st.pdf", dpi=150)
    print("\nSaved results_c2st.pdf")


if __name__ == "__main__":
    main()
