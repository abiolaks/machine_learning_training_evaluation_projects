#!/usr/bin/env python3
"""Log all generated local deliverables as a single bundle run in MLflow."""

from pathlib import Path
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("llm_inference_guarded_routing")

artifacts = [
    "synthetic_workload_prompts.csv",
    "naive_baseline_ollama_router.json",
    "guarded_inference_router.json",
    "real_baseline_1_5b_traces.jsonl",
    "optimized_inference_traces.jsonl",
    "isl_osl_percentile_coverage.png",
    "latency_drift_comparison.png",
    "inference_sizing_decision_brief.md",
    "Modelfile.standard",
    "Modelfile.high_acc",
    "Modelfile",
]

with mlflow.start_run(run_name="final_deliverables_bundle"):
    logged = []
    for name in artifacts:
        p = Path(name)
        if p.exists():
            mlflow.log_artifact(str(p))
            logged.append(name)
    print("Logged artifacts to MLflow:", logged)
