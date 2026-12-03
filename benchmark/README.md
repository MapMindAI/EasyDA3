# Benchmarks

DA3 model benchmarks for [`da3_vo`](../da3_vo). Results, charts and the full commands:
[`docs/da3_vo_benchmark.md`](../docs/da3_vo_benchmark.md).

| Script | What it measures |
| --- | --- |
| `benchmark.py` | Every model x COLMAP sequences through `SequentialDA3VO`: in-window pose error, ATE / RPE, trajectories |
| `benchmark_latency.py` | Inference time per model on any backend (e.g. CPU only), no VO |
| `profile_components.py` | Time per stage (per image / cross-view / camera head / depth head) and per component (self-attention, cross-frame attention, MLP, ...) from the onnxruntime profiler or a TensorRT engine profile |
| `plot_benchmark.py` | Charts in `docs/images/` from the JSON outputs of the scripts above |

Run from the repo root, as files (`python benchmark/benchmark.py ...`) or modules (`python -m benchmark.benchmark ...`).
They use the `da3_vo` package and its backends (Triton or onnxruntime).
