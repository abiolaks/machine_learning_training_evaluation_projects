#!/usr/bin/env python3
"""Plot empirical ISL/OSL distributions from real_baseline_traces.jsonl and compare p75/p85/p90/p95 coverage."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze real baseline traces across candidate percentile cutoffs.")
    parser.add_argument("--traces", default="real_baseline_traces.jsonl")
    parser.add_argument("--out-plot", default="isl_osl_percentile_coverage.png")
    parser.add_argument("--experiment", default="llm_inference_guarded_routing")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    with open(args.traces, "r", encoding="utf-8") as f:
        traces = [json.loads(line) for line in f if line.strip()]

    isls = np.array([t["observed_isl_est"] for t in traces], dtype=float)
    osls = np.array([t["observed_osl_est"] for t in traces], dtype=float)
    lats = np.array([t["total_latency_ms"] for t in traces], dtype=float)
    vrams = np.array([t["peak_vram_mb"] for t in traces], dtype=float)

    percentiles = [75, 85, 90, 95]
    print("\n=== Empirical Percentile Coverage Trade-Off ===")
    print(f"{'Pct':>4} | {'ISL Cap':>8} | {'OSL Cap':>8} | {'Prompt Coverage':>15} | {'High-Acc Coverage':>17}")
    print("-" * 64)

    table_rows = []
    for p in percentiles:
        isl_cap = float(np.percentile(isls, p))
        osl_cap = float(np.percentile(osls, p))
        covered = [t for t in traces if t["observed_isl_est"] <= isl_cap and t["observed_osl_est"] <= osl_cap]
        high_acc = [t for t in traces if t["task_criticality"] == "high_accuracy"]
        high_acc_cov = [t for t in high_acc if t["observed_isl_est"] <= isl_cap and t["observed_osl_est"] <= osl_cap]
        cov_pct = 100.0 * len(covered) / len(traces)
        ha_pct = 100.0 * len(high_acc_cov) / max(len(high_acc), 1)
        table_rows.append((p, isl_cap, osl_cap, cov_pct, ha_pct))
        print(f"p{p:<3} | {isl_cap:8.0f} | {osl_cap:8.0f} | {cov_pct:14.1f}% | {ha_pct:16.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#2ca02c", "#ff7f0e", "#1f77b4", "#d62728"]

    axes[0].hist(isls, bins=8, color="#4c72b0", alpha=0.75, edgecolor="black")
    for (p, isl_cap, _, _, _), col in zip(table_rows, colors):
        axes[0].axvline(isl_cap, color=col, linestyle="--", linewidth=1.8, label=f"p{p}={isl_cap:.0f}")
    axes[0].set_title("Empirical ISL Distribution & Candidate Cutoffs")
    axes[0].set_xlabel("Estimated Input Tokens (ISL)")
    axes[0].set_ylabel("Prompt Count")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(osls, bins=8, color="#55a868", alpha=0.75, edgecolor="black")
    for (p, _, osl_cap, _, _), col in zip(table_rows, colors):
        axes[1].axvline(osl_cap, color=col, linestyle="--", linewidth=1.8, label=f"p{p}={osl_cap:.0f}")
    axes[1].set_title("Empirical OSL Distribution & Candidate Cutoffs")
    axes[1].set_xlabel("Estimated Output Tokens (OSL)")
    axes[1].set_ylabel("Prompt Count")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out_plot, dpi=150)
    plt.close(fig)
    print(f"\nSaved distribution plot: {args.out_plot}")

    if not args.no_mlflow:
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name="empirical_percentile_sizing"):
            for p, isl_cap, osl_cap, cov_pct, ha_pct in table_rows:
                mlflow.log_metrics({
                    f"p{p}_isl_cap": round(isl_cap, 2),
                    f"p{p}_osl_cap": round(osl_cap, 2),
                    f"p{p}_coverage_pct": round(cov_pct, 2),
                    f"p{p}_high_acc_coverage_pct": round(ha_pct, 2),
                })
            mlflow.log_artifact(args.out_plot)
        print(f"Logged percentile sizing study to MLflow experiment '{args.experiment}'.")


if __name__ == "__main__":
    main()
