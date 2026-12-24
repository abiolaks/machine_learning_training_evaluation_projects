# Inference Sizing & Guarded Routing Decision Brief

Empirical profiling on `synthetic_workload_prompts.csv` via Langflow Desktop + Ollama (`Apple M2, 16 GB`) showed unguarded `num_predict=4096` routing caused 120s timeouts (`P11`, `P12`), runaway `P06` decoding (`79.8s`), and `105.6s` p95 latency (`tpot_p50 = 106.3 ms/tok`).

Decoupling routes by `task_criticality`—routing `standard` to `guarded-standard:1.5b` (`p85` caps: `ISL <= 2,673`, `num_predict = 823`) and `high_accuracy` to `guarded-highacc:3b` (`p95` caps: `ISL <= 3,050`, `num_predict = 1,021`, zero silent truncation)—with a `150 ms/tok` drift and `3,500 MB` VRAM gate eliminated all timeouts (`12/12 ok`), cut `lat_p95` by 30.4% (`73.5s`), and reduced `tpot_p50` by 35.5% (`68.5 ms/tok`).

**Trade-off & Scaling Trigger:** Co-loading both models uses `3,178.5 MB` unified memory and rejects `>3,050`-token `high_accuracy` outliers (`P12`) cleanly; if `>3,050`-token critical prompts or concurrent requests grow, scale to a dedicated GPU tier (e.g., T4/L4) with prefix caching.
