# DA3 VO (DA3-only visual odometry)

Visual odometry that uses **only** the DepthAnything3 model: no optical flow, no keyframe selection, no pose
graph. Consecutive images are grouped into windows of N frames, DA3 predicts depth and poses for each window,
and windows are chained through the frames they share.

The DA3 models are the ONNX exports in the [EasyTensorRT](https://github.com/MapMindAI/EasyTensorRT) submodule
(`third_party/EasyTensorRT`), plus re-exports at other sizes. Each export has a fixed frame count N and input size:

| model | backbone | N | input | ONNX |
| --- | --- | --- | --- | --- |
| `da3_small_2` | small | 2 | 504x280 | submodule |
| `da3_small_5` | small | 5 | 504x280 | submodule |
| `da3_small_5_448x252` | small | 5 | 448x252 | `scripts/export_onnx.py` → `output_da3_onnx/` |
| `da3_small_10` | small | 10 | 504x280 | submodule |
| `da3_base_5` (default) | base | 5 | 504x280 | submodule |
| `da3_base_10` | base | 10 | 504x280 | submodule |

`export_onnx.py` exports any registered model from the official DA3 weights (setup in its docstring); exporting
`da3_small_5` this way reproduces the submodule file bit for bit. To add a size, add a `DA3ModelSpec` to
`model/specs.py`; width and height must be multiples of 14.

## Setup

```bash
git submodule update --init third_party/EasyTensorRT     # needs git-lfs for the .onnx files
pip install -r requirement.txt                            # + numpy, matplotlib
pip install onnxruntime-gpu                               # only for --backend onnxruntime
```

### Serve the models with Triton (recommended)

```bash
GRPC_PORT=8001 ./da3_vo/triton/run_triton_server.sh
```

The script writes `da3_vo/triton/model_repository/` (one Triton model per variant, symlinked to the submodule's
ONNX files) and starts `ghcr.io/mapmindai/tritonserver_amd64` with `--model-control-mode=explicit`. Clients
load the variant they need and unload it when done, so only one DA3 model uses GPU memory at a time.

Without Triton, `--backend onnxruntime` runs the ONNX file in-process (CUDA if `onnxruntime-gpu` is installed,
else CPU, which is slow). On an RDK X5, `--backend rdk_bpu --bpu-dir DIR` runs `DIR/<model>_bpu.bin` compiled for its
BPU with `DIR/libbpu_infer.so` (see [`rdk/`](../rdk/README.md)).

## Run VO

```bash
python da3_vo/scripts/run_vo.py --model da3_base_5 --triton-url localhost:8001 \
  --colmap-root /data/VID_20260904_155849_009 --colmap-prefix front/ --step 2 --max-frames 40
```

- `--image-dir DIR` for a plain image folder (no reference, no metrics).
- `--colmap-root ROOT` reads `ROOT/images` + `ROOT/sparse/0`; COLMAP poses become the reference.
  `--colmap-prefix front/` selects one camera of a rig.
- `--overlap K` frames shared by consecutive windows (default 1, so window stride = N - 1).

Output in `output_da3_vo/<sequence>_<model>/`: `trajectory.txt` (TUM: `frame tx ty tz qx qy qz qw`, c2w),
`trajectory.png`, `metrics.json`.

## Benchmark all models

```bash
python benchmark/benchmark.py --models all --triton-url localhost:8001 \
  --colmap-root /data/seq_a --colmap-root /data/seq_b --colmap-prefix front/ --step 2 --max-frames 150
```

Writes `output_da3_vo_benchmark/results.md`, `results.json`, and per-sequence trajectories and
`trajectories.png`. Metrics:

| metric | meaning |
| --- | --- |
| latency ms | one DA3 call (N frames), after warm-up |
| ms/frame | total inference time / input frames (accounts for window overlap) |
| win rot / t-dir err | DA3 relative rotation and translation-direction error between frames *inside* a window, vs. reference. Scale-free, no chaining: measures the model itself |
| ATE % | RMSE of camera centres after Sim(3) alignment, as % of reference path length: the chained trajectory |
| RPE rot | mean per-step rotation error of the chained trajectory |

The latest results are on the wiki: [DA3 VO Accuracy](https://github.com/MapMindAI/EasyDA3/wiki/Benchmark---DA3-VO-Accuracy).

## Code

```
da3_vo/
├── model/        specs.py (DA3ModelSpec registry), backends.py (DA3Backend, Triton / onnxruntime), preprocess.py
├── vo/           base.py (DA3VOBase), sequential.py (SequentialDA3VO)
├── evaluation/   metrics.py (Sim3, ATE/RPE, in-window error), datasets.py, trajectory_io.py
├── scripts/      run_vo.py, export_onnx.py, cli_common.py
├── triton/       triton_repo.py, run_triton_server.sh, model_repository/ (generated)
└── tests/        synthetic-backend tests
```

Scripts run either as files (`python da3_vo/scripts/run_vo.py`) or as modules (`python -m da3_vo.scripts.run_vo`).
Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q da3_vo/tests`.

### Timing only

```bash
python benchmark/benchmark_latency.py --backend onnxruntime --ort-providers CPUExecutionProvider \
  --image-dir /data/seq/images/front --output output_da3_vo_latency/cpu.json
```

Time per stage (per image, cross-view, camera head, depth head) and per component (self-attention, cross-frame
attention, MLP, ...):

```bash
python benchmark/profile_components.py --model da3_base_5 --providers CPUExecutionProvider \
  --image-dir /data/seq/images/front --output output_da3_vo_profile/da3_base_5_cpu.json
# or from a TensorRT engine profile (trtexec --profilingVerbosity=detailed --exportProfile --exportLayerInfo)
python benchmark/profile_components.py --trt-profile profile.json --trt-layers layers.json \
  --output output_da3_vo_profile/da3_base_5_trt_fp16.json
```

Results: [DA3 VO Inference Time](https://github.com/MapMindAI/EasyDA3/wiki/Benchmark---DA3-VO-Inference-Time) on the wiki.

### Extending `DA3VOBase`

`DA3VOBase` handles frames, preprocessing, calling the backend and storing poses/depth. A new VO variant
overrides two methods:

```python
from da3_vo.vo import DA3VOBase, WindowAlignment

class MyVO(DA3VOBase):
    def next_window_frame_ids(self, final: bool) -> list[int] | None:
        ...  # which frames go into the next DA3 call (exactly N), or None to wait

    def align_window(self, frame_ids, prediction, local_c2w) -> WindowAlignment:
        ...  # scale + rigid transform from the window frame to the VO world frame
```

`SequentialDA3VO` uses sliding windows with stride `N - overlap`. Window scale = median depth ratio on the
shared frames (confident pixels only); the rigid part comes from the newest shared frame. The first frame is the
world origin and the first window sets the scale. A last window ending at the newest frame runs in `finish()`.
