# Follow-On Complex Tasks (Building on `guarded_inference_router.json`)

Each task below starts directly from the outputs of the current workflow (`guarded_inference_router.json`, `Modelfile.standard`, `Modelfile.high_acc`, `optimized_inference_traces.jsonl`, `synthetic_workload_prompts.csv`, and `mlflow.db`) and targets a distinct production bottleneck requiring empirical trade-off judgment.

---

## Task 1: Concurrent Burst Contention & Co-Residency Scheduling (`concurrency > 1`)

### Inherited Starting State
- `guarded_inference_router.json` passes `12/12` prompts sequentially (`lat_p95 = 73.5s`, `peak_vram = 3,178.5 MB <= 3,500 MB`).
- However, Ollama keeps both `guarded-standard:1.5b` and `guarded-highacc:3b` resident simultaneously, and all baseline/guarded tests ran at `concurrency = 1`.

### Core Complexity & Expert Judgment
- **What breaks under concurrency:** When 4–6 `standard` `long_in` jobs arrive together while an interactive `high_accuracy` query arrives, parallel KV-cache allocations push co-resident VRAM past `3,500 MB`, or Ollama serializes requests behind long prefills—causing head-of-line blocking that breaks `high_accuracy` `TTFT` SLAs.
- **Expert Decision:** Choose between:
  - **Option A:** Warm co-residency (`OLLAMA_MAX_LOADED_MODELS=2`, `OLLAMA_NUM_PARALLEL=2`) + strict priority-lane admission/shedding in Langflow.
  - **Option B:** Single-model swapping (`OLLAMA_MAX_LOADED_MODELS=1`) to cap VRAM at `~2,300 MB`, trading off cold-start reload latency.
- **Why an LLM/naive fix gets it wrong:** Raising `OLLAMA_NUM_PARALLEL` blindly multiplies KV-cache memory and triggers OOM/swapping, while dropping `MAX_LOADED_MODELS=1` introduces multi-second reload stalls on alternating `standard`/`high_accuracy` traffic.

### End-to-End Workflow
1. **Burst Baseline (Terminal + MLflow):** Build a concurrent async/threadpool load driver (`concurrency=4` mixed `standard` + `high_accuracy` bursts) against `guarded_inference_router.json` and log `TTFT p95`, queue wait, and `/api/ps` VRAM spikes to MLflow.
2. **Policy & Scheduler Tuning (Ollama + Langflow Desktop):** Test Option A vs. Option B (`OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_LOADED_MODELS`), and add a priority-lane / active-slot guard in `GuardrailRouter` that reserves slots for `high_accuracy` and sheds excess `standard` burst traffic (`429`).
3. **Controlled Comparison (MLflow UI):** Compare Option A vs. Option B vs. unthrottled burst in MLflow to prove which configuration protects `high_accuracy` `TTFT` without exceeding `3,500 MB` VRAM.

---

## Task 2: Quality-vs.-Latency Calibration (Detecting Silent `1.5B` Collapse)

### Inherited Starting State
- `guarded_inference_router.json` routes all `standard` tasks to `guarded-standard:1.5b` and all `high_accuracy` tasks to `guarded-highacc:3b`, achieving `lat_p95 = 73.5s` and `tpot_p50 = 68.5 ms/tok`.

### Core Complexity & Expert Judgment
- **What breaks:** Latency is green, but routing purely on the `task_criticality` label misses two hidden mismatches:
  1. Complex `standard` prompts (e.g., `P02` strict JSON extraction, `P10` multi-category cost synthesis) can silently fail formatting or drop constraints on `1.5B`.
  2. Simple `high_accuracy` prompts (e.g., `P03` short 2-sentence TLS check) may achieve identical accuracy on `1.5B` without occupying `3B`.
- **Expert Decision:** Replace coarse `task_criticality`-only routing with **shape + constraint-complexity routing** calibrated against an empirical quality rubric, proving a Pareto-optimal **accuracy-per-second** curve rather than optimizing latency blindly.

### End-to-End Workflow
1. **Quality Audit (Terminal + MLflow):** Score saved outputs from `real_baseline_1_5b_traces.jsonl` (`3B`) and `optimized_inference_traces.jsonl` (`1.5B`/`3B`) using deterministic checks (JSON validity, word/token adherence, required-section checks) + rubric grading; log `quality_pass_rate` per `(workload_shape, tier)` to MLflow.
2. **Router Recalibration (Langflow Desktop):** Update `GuardrailRouter` to escalate complex `standard` shapes (`long_in_long_out` or strict JSON) to `3B` while offloading validated simple `high_accuracy` shapes (`short_in_short_out`)—or add a lightweight post-output schema validator retry path.
3. **Pareto Validation (MLflow UI):** Re-run the 12-prompt suite and plot `quality_pass_rate` vs. `lat_p95` in MLflow to prove zero silent quality regression within the `<= 80s` `p95` SLA.

---

## Task 3: Zero-Truncation Recovery for `>3,050`-Token `high_accuracy` Prompts (`P12`)

### Inherited Starting State
- `guarded_inference_router.json` rejects `P12` (`3,213` ISL > `p95=3,050`) in `171.1 ms` with `[REJECT_413_NO_SILENT_TRUNCATION]` to protect accuracy and prevent `120s` timeouts.

### Core Complexity & Expert Judgment
- **What breaks:** The client now requires `>3,050`-token `high_accuracy` documents (`P12`-class capacity reports, multi-section contracts) to **complete successfully** within `lat_p95 <= 80s` and `VRAM <= 3,500 MB`.
- **Expert Decision:** Naive fixed-size chunking breaks cross-section dependencies (e.g., matching Section 3 KV-cache math to Section 14 latency benchmarks). You must compare **naive fixed-window chunking** vs. **structure-aware two-stage map-reduce synthesis** (extracting section constraints into a compact intermediate brief, then synthesizing the final 950-token policy on `3B`).

### End-to-End Workflow
1. **Failure Baseline (Terminal + MLflow):** Test naive fixed-token chunking on `P12` and log where cross-section facts are lost or total multi-call latency exceeds `80s`.
2. **Two-Stage Map-Reduce Flow (Langflow Desktop):** Build a `>3,050`-token `high_accuracy` recovery branch in Langflow that splits by section headers, runs parallel/batched structured extraction on `1.5B` (Map), and synthesizes the final policy on `3B` (Reduce) within `num_ctx=4096`.
3. **Verification (MLflow UI):** Re-run `P12` and long-document variants, logging total latency, peak VRAM (`<= 3,500 MB`), and constraint-retention score to prove full recovery without silent truncation.
