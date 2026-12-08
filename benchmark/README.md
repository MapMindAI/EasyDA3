# Benchmarks

DA3 model benchmarks for [`da3_vo`](../da3_vo). Results, charts and the full commands are on the wiki:
[DA3 VO Accuracy](https://github.com/MapMindAI/EasyDA3/wiki/Benchmark---DA3-VO-Accuracy) and [DA3 VO Inference Time](https://github.com/MapMindAI/EasyDA3/wiki/Benchmark---DA3-VO-Inference-Time).

| Script | What it measures |
| --- | --- |
| `benchmark.py` | Every model x COLMAP sequences through `SequentialDA3VO`: in-window pose error, ATE / RPE, depth at the COLMAP sparse points (AbsRel, RMSE, δ1), focal error, trajectories |
| `benchmark_latency.py` | Inference time per model on any backend (e.g. CPU only), no VO |
| `profile_components.py` | Time per stage (per image / cross-view / camera head / depth head) and per component (self-attention, cross-frame attention, MLP, ...) from the onnxruntime profiler or a TensorRT engine profile |
| `plot_benchmark.py` | Charts from the JSON outputs of the scripts above (default `output_da3_vo_charts/`; the wiki's copies are in its `images/`) |

Run from the repo root, as files (`python benchmark/benchmark.py ...`) or modules (`python -m benchmark.benchmark ...`).
They use the `da3_vo` package and its backends (Triton or onnxruntime).
