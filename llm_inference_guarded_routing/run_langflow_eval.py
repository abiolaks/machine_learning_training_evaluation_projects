#!/usr/bin/env python3
"""Benchmark prompts via Langflow Desktop local API (+ Ollama telemetry) and log to MLflow."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import requests


def get_ollama_vram_mb(ollama_url: str) -> float:
    """Query Ollama /api/ps for active model VRAM usage in MB (returns 0.0 if idle/unavailable)."""
    try:
        r = requests.get(f"{ollama_url.rstrip('/')}/api/ps", timeout=3)
        r.raise_for_status()
        models = r.json().get("models", [])
        return round(sum(m.get("size_vram", 0) for m in models) / (1024 * 1024), 2)
    except Exception:
        return 0.0


def call_langflow(
    langflow_url: str,
    flow_id: str,
    api_key: str,
    prompt_text: str,
    timeout: int = 120,
) -> tuple[str, float, float, float, float, float]:
    """Call Langflow local API with ?stream=true and return (text, total_ms, ttft_ms, tpot_start_ms, tpot_end_ms, drift_pct)."""
    url = f"{langflow_url.rstrip('/')}/api/v1/run/{flow_id}?stream=true"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["x-api-key"] = api_key
    payload = {
        "input_value": prompt_text,
        "output_type": "chat",
        "input_type": "chat",
    }
    t0 = time.perf_counter()
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout, stream=True)
    resp.raise_for_status()

    token_times = []
    chunks = []
    final_text = ""

    for raw_line in resp.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        line = raw_line[6:].strip() if raw_line.startswith("data: ") else raw_line.strip()
        if not line or line == "[DONE]":
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue

        event_type = evt.get("event", "")
        data = evt.get("data", {})
        if event_type == "token" and isinstance(data, dict) and data.get("chunk"):
            token_times.append(time.perf_counter())
            chunks.append(data["chunk"])
        elif event_type == "end" and isinstance(data, dict):
            try:
                final_text = data["result"]["outputs"][0]["outputs"][0]["results"]["message"]["text"]
            except (KeyError, IndexError, TypeError):
                pass
        elif "outputs" in evt and not final_text:
            try:
                final_text = evt["outputs"][0]["outputs"][0]["results"]["message"]["text"]
            except (KeyError, IndexError, TypeError):
                pass

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out_text = "".join(chunks) if chunks else final_text

    if token_times:
        ttft_ms = round((token_times[0] - t0) * 1000.0, 2)
        inter_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
        tpot_start = round(float(np.mean(inter_ms[:10])), 2) if inter_ms else 0.0
        tpot_end = round(float(np.mean(inter_ms[-10:])), 2) if inter_ms else 0.0
        drift_pct = round(((tpot_end - tpot_start) / tpot_start * 100.0), 2) if tpot_start > 0 else 0.0
    else:
        ttft_ms = total_ms
        tpot_start = 0.0
        tpot_end = 0.0
        drift_pct = 0.0

    return out_text, total_ms, ttft_ms, tpot_start, tpot_end, drift_pct


def plot_comparison(baseline_path: Path, opt_traces: list[dict], out_plot: Path) -> None:
    with baseline_path.open("r", encoding="utf-8") as f:
        base_traces = [json.loads(line) for line in f if line.strip()]

    base_vram = [t["peak_vram_mb"] for t in base_traces]
    opt_vram = [t["peak_vram_mb"] for t in opt_traces]
    base_lat = [t["total_latency_ms"] for t in base_traces]
    opt_lat = [t["total_latency_ms"] for t in opt_traces]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].boxplot([base_vram, opt_vram], tick_labels=["Baseline (Naive)", "Guarded (Langflow+Ollama)"])
    axes[0].set_title("Peak Memory / VRAM Comparison")
    axes[0].set_ylabel("Memory (MB)")
    axes[0].grid(True, alpha=0.3)

    axes[1].boxplot([base_lat, opt_lat], tick_labels=["Baseline (Naive)", "Guarded (Langflow+Ollama)"])
    axes[1].set_title("Total Latency Comparison")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_plot, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prompts through Langflow Desktop local API and log to MLflow.")
    parser.add_argument("--mode", choices=["naive", "guarded"], default="naive")
    parser.add_argument("--prompts", default="synthetic_workload_prompts.csv")
    parser.add_argument("--baseline", default="real_baseline_traces.jsonl")
    parser.add_argument("--out-traces", default="")
    parser.add_argument("--out-plot", default="latency_drift_comparison.png")
    parser.add_argument("--langflow-url", default=os.getenv("LANGFLOW_URL", "http://127.0.0.1:7860"))
    parser.add_argument("--flow-id", default=os.getenv("LANGFLOW_FLOW_ID", ""))
    parser.add_argument("--api-key", default=os.getenv("LANGFLOW_API_KEY", ""))
    parser.add_argument("--ollama-url", default=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--experiment", default="llm_inference_guarded_routing")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of prompts to run.")
    args = parser.parse_args()

    if not args.flow_id:
        raise SystemExit("ERROR: Provide --flow-id or export LANGFLOW_FLOW_ID from Langflow Desktop.")

    out_traces = args.out_traces or ("real_baseline_traces.jsonl" if args.mode == "naive" else "optimized_inference_traces.jsonl")

    with open(args.prompts, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit > 0:
        rows = rows[: args.limit]

    mlflow.set_experiment(args.experiment)
    traces = []
    run_name = "real_baseline_naive_ollama" if args.mode == "naive" else "guarded_langflow_ollama"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "router_mode": args.mode,
            "flow_id": args.flow_id,
            "prompts_file": args.prompts,
            "num_prompts": len(rows),
        })

        for idx, row in enumerate(rows, start=1):
            vram_before = get_ollama_vram_mb(args.ollama_url)
            if args.mode == "naive":
                payload_prompt = row["prompt_text"]
            else:
                payload_prompt = (
                    f"[criticality={row['task_criticality']}; shape={row['workload_shape']}; "
                    f"expected_osl={row['expected_osl']}]\n{row['prompt_text']}"
                )
            try:
                out_text, latency_ms, ttft_ms, tpot_start, tpot_end, drift_pct = call_langflow(
                    args.langflow_url, args.flow_id, args.api_key, payload_prompt
                )
                status = "ok"
            except Exception as exc:
                out_text = str(exc)
                latency_ms, ttft_ms, tpot_start, tpot_end, drift_pct = 0.0, 0.0, 0.0, 0.0, 0.0
                status = "error"

            vram_after = get_ollama_vram_mb(args.ollama_url)
            est_isl = max(1, int(len(row["prompt_text"].split()) * 1.35))
            est_osl = max(1, int(len(out_text.split()) * 1.3))
            est_tpot_ms = tpot_end if tpot_end > 0 else round(latency_ms / max(est_osl, 1), 2)

            Path("runtime_metrics.json").write_text(
                json.dumps({"last_tpot_ms": est_tpot_ms, "last_vram_mb": vram_after}, indent=2),
                encoding="utf-8",
            )

            trace = {
                "trace_id": f"{'BASE' if args.mode == 'naive' else 'OPT'}-{idx:02d}",
                "prompt_id": row["prompt_id"],
                "workload_shape": row["workload_shape"],
                "task_criticality": row["task_criticality"],
                "expected_isl": int(row["expected_isl"]),
                "expected_osl": int(row["expected_osl"]),
                "observed_isl_est": est_isl,
                "observed_osl_est": est_osl,
                "ttft_ms": ttft_ms,
                "tpot_start_ms": tpot_start,
                "tpot_end_ms": tpot_end,
                "tpot_drift_pct": drift_pct,
                "total_latency_ms": latency_ms,
                "est_tpot_ms": est_tpot_ms,
                "peak_vram_mb": max(vram_before, vram_after),
                "kv_cache_delta_mb": round(max(0.0, vram_after - vram_before), 2),
                "route_taken": "naive_single_path" if args.mode == "naive" else (
                    "high_accuracy_tier" if row["task_criticality"] == "high_accuracy" else "standard_tier"
                ),
                "status": status,
            }
            traces.append(trace)
            print(
                f"[{trace['trace_id']}] {row['prompt_id']} ({row['workload_shape']}, {row['task_criticality']}): "
                f"ttft={ttft_ms:.1f}ms | total={latency_ms:.1f}ms | drift={drift_pct:.1f}% | vram={trace['peak_vram_mb']}MB | status={status}"
            )

        out_path = Path(out_traces)
        with out_path.open("w", encoding="utf-8") as f:
            for t in traces:
                f.write(json.dumps(t) + "\n")

        lat_p95 = float(np.percentile([t["total_latency_ms"] for t in traces], 95))
        ttft_p95 = float(np.percentile([t["ttft_ms"] for t in traces], 95))
        drift_p50 = float(np.percentile([t["tpot_drift_pct"] for t in traces], 50))
        vram_max = float(max(t["peak_vram_mb"] for t in traces))
        isl_p90 = float(np.percentile([t["observed_isl_est"] for t in traces], 90))
        osl_p90 = float(np.percentile([t["observed_osl_est"] for t in traces], 90))
        tpot_p50 = float(np.percentile([t["est_tpot_ms"] for t in traces], 50))

        mlflow.log_metrics({
            "ttft_p95_ms": round(ttft_p95, 2),
            "tpot_drift_p50_pct": round(drift_p50, 2),
            "total_latency_p95_ms": round(lat_p95, 2),
            "peak_vram_max_mb": round(vram_max, 2),
            "empirical_isl_p90": round(isl_p90, 2),
            "empirical_osl_p90": round(osl_p90, 2),
            "est_tpot_p50_ms": round(tpot_p50, 2),
            "ok_count": sum(1 for t in traces if t["status"] == "ok"),
        })
        mlflow.log_artifact(str(out_path))

        if args.mode == "guarded" and Path(args.baseline).exists():
            plot_path = Path(args.out_plot)
            plot_comparison(Path(args.baseline), traces, plot_path)
            mlflow.log_artifact(str(plot_path))
            print(f"Saved comparison plot: {plot_path}")

        print(
            f"\nEmpirical Summary ({args.mode}): isl_p90={isl_p90:.0f}, osl_p90={osl_p90:.0f}, "
            f"lat_p95={lat_p95:.1f}ms, vram_max={vram_max:.1f}MB, tpot_p50={tpot_p50:.2f}ms/tok"
        )
        print(f"Saved {out_path} and logged run '{run_name}' to MLflow.")


if __name__ == "__main__":
    main()
