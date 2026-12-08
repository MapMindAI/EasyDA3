# DA3 on the RDK X5 BPU

Tools to run the `da3_vo` DA3 models on the BPU of a D-Robotics **RDK X5** (Bayes-e, 10 TOPS int8). They follow
the official D-Robotics PTQ flow: OpenExplorer docker image + `hb_mapper makertbin`, `march: bayes-e`
([toolchain docs](https://d-robotics.github.io/rdk_doc/en/Advanced_development/toolchain_development/intermediate/ptq_process),
and the ViT samples in [rdk_model_zoo `rdk_x5`](https://github.com/D-Robotics/rdk_model_zoo/tree/rdk_x5/samples/vision)).

Status: `da3_small_5` runs on the BPU at **4.4 s per call (1.1 s per VO frame)**, 3.8× faster than the board's
CPU, with VO accuracy close to FP32 (table below). Results: [wiki](https://github.com/MapMindAI/EasyDA3/wiki/Benchmark---DA3-RDK-X5-BPU).

## Why the ONNX needs rewriting

The EasyTensorRT DA3 exports do not compile as they are:

| problem | fix (`onnx_rewrite.py`) | exact? |
| --- | --- | --- |
| opset 20; the X5 toolchain takes opset 10/11 | decompose `LayerNormalization` and `Gelu` (erf); hand-downgrade Reduce*/Split/Squeeze/Resize/LessOrEqual | yes |
| attention runs in FP16 (`Cast` pairs) | FP32 graph: promote FP16 weights, drop float casts | yes (FP32 instead of FP16) |
| 5D input `[1, N, 3, H, W]`; hb_mapper needs 4D NCHW with N = 1 | input `[1, 3N, H, W]` + Reshape | yes |
| q/k/v taken from one tensor with `Gather` (CPU) | three separate projections (as the model zoo ViT samples do) | yes |
| RoPE `Neg` runs on the CPU | `Mul(-1)` | yes |
| reference-view selection after block 2: `ArgMin`, INT64 `Where`/`ScatterND`/`ScatterElements` (rejected) | **fix the reference view** to a constant frame; the reordering folds away | no, see below |
| leftover identity frame permutation (`Flatten` to 276,864 wide, CPU) and camera-token `ScatterND` | `Reshape` only; `Concat(token, x[:, :, 1:])` | yes |
| `Softmax` defaults to the CPU | forced onto the BPU in int16 via `node_info` in the build config | quantization |
| attention `softmax(QKᵀ) @ V`: the X5 MatMul takes int8 only, so most probabilities round to 0 | split P into `min(P, 1/128)` (rescaled to [0, 1]) and the rest, two int8 MatMuls | yes (in float) |

With these, `hb_mapper checker` puts 1,095 ops of `da3_small_5` on the BPU and 28 on the CPU (12 softmaxes before
`node_info`, the camera head's quaternion-to-matrix `ScatterND`s, a few reshapes).

**Fixing the reference view.** DA3 picks the reference frame per window from the block-2 camera tokens; on real
sequences it picks every index 0–4. Fixing it changes the raw outputs (poses and depth scale are expressed in the
reference frame), but not VO accuracy. `da3_small_5`, FP32 onnxruntime, 4 COLMAP sequences, every 2nd frame,
up to 150 frames, overlap 1 (mean over sequences of per-sequence medians):

| reference view | adj. rot err deg | adj. t-dir err deg | ATE % | RPE rot deg |
| --- | --- | --- | --- | --- |
| auto (original) | 0.87 | 6.26 | 4.69 | 1.26 |
| fixed 0 | 0.86 | 6.44 | 4.68 | 1.23 |
| fixed 2 | 0.91 | 6.18 | 4.45 | 1.29 |

The differences are within sequence-to-sequence noise. `--reference-view 0` is the default: in `SequentialDA3VO` frame 0
of each window is the frame shared with the previous window.

## Steps

```bash
pip install -r rdk/requirements.txt          # onnx>=1.15, onnxslim, onnxruntime (host only)
docker pull openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8

# 1. rewrite the ONNX (and compare it with the original on 5 real frames)
python rdk/prepare_onnx.py --model da3_small_5 --reference-view 0 \
  --image-dir /data/seq/images/front --output output_da3_rdk/da3_small_5_bpu.onnx

# 2. calibration windows, from sequences that are not in your evaluation set
python rdk/prepare_calibration.py --model da3_small_5 --output output_da3_rdk/calibration \
  --image-dir /data/calib_a/images/front --image-dir /data/calib_b/images/front --windows-per-dir 10

# 3. compile (writes config.yaml, runs hb_mapper makertbin in docker): ~6 min calibration, ~4.5 h O3 compile
python rdk/build_bpu_model.py --onnx output_da3_rdk/da3_small_5_bpu.onnx \
  --calibration output_da3_rdk/calibration --output-dir output_da3_rdk/build_da3_small_5
```

Build notes:

- Calibration uses `max` with asymmetric activations, the method hb_mapper's default search picked for
  `da3_small_5`; the search itself took 1.5 h.
- `run_hb_mapper.py` runs `hb_mapper` without hmct's per-node similarity report. That report keeps every
  intermediate tensor of two models in memory and was OOM-killed at ~25 GB after the compile.
- Nothing is cached between builds: hbdk's `--cache` is `bayes`-only (it rejects `bayes-e`), and hb_mapper only
  reuses calibration for QAT models. Give the host swap (e.g. 32 GB) as a safety net.

On the board: give the BPU enough ION memory once (`sudo srpi-config` → Performance → ION memory →
`512MB+1024MB+1024MB`, reboot; the default 136 MB cannot load `da3_small_5`), then:

```bash
gcc -O2 -shared -fPIC rdk/bpu_infer.c -o libbpu_infer.so -ldnn     # next to the .bin
hrt_model_exec perf --model_file da3_small_5_bpu.bin --thread_num 1 --frame_count 20
python3 benchmark/benchmark.py --models da3_small_5 --backend rdk_bpu --bpu-dir . \
  --colmap-root data/seq_a --colmap-prefix front/ --step 2 --max-frames 150
```

`--backend rdk_bpu` (`RdkBpuDA3Backend` in `da3_vo/model/backends.py`) feeds the N frames as `[1, 3N, H, W]`
float32 through libdnn (`bpu_infer.c`, via ctypes) and returns the same outputs as the ONNX backends, so
`run_vo.py`, `benchmark.py` and `benchmark_latency.py` work unchanged on the board. Do not use `hobot_dnn`'s
`pyeasy_dnn` (3.0.4): it copies only the first quarter of a float32 input, so frames 2..N reach the BPU as stale
memory.

## Quantization

int8 everywhere (hb_mapper's default) broke depth, focal and poses. The build config (`INT16_NAME_PARTS` in
`build_bpu_model.py`) keeps LayerNorm, residual adds, layer scales, GELU, attention scaling and the attention split
in int16; the attention MatMuls stay int8 (no int16 MatMul on X5). Calibration must cover the camera domain: a
drone-only set gave 20°+ rotation errors on phone footage.

Board VO, 4 COLMAP sequences, every 2nd frame up to 150, overlap 1; FP32 is the same rewritten ONNX in onnxruntime:

| sequence | win rot err deg FP32 / BPU | win t-dir err deg FP32 / BPU | ATE % FP32 / BPU |
| --- | --- | --- | --- |
| DJI_20261026125945_0013_D | 0.30 / 0.54 | 4.14 / 6.54 | 5.39 / 2.63 |
| VID_20260902_113042_00_006 | 0.64 / 1.72 | 2.76 / 4.07 | 1.93 / 2.16 |
| VID_20260904_153909 | 0.74 / 1.44 | 10.17 / 11.35 | 6.15 / 6.29 |
| VID_20260904_155849_009 | 1.78 / 3.06 | 8.70 / 9.20 | 5.27 / 5.68 |

Calibration: 42 windows from other recordings plus the back/left views of the last two sequences (their front
views are evaluated). int16 costs 26%: 3.52 s per call all-int8, 4.43 s with this config.

## Speed experiments (not adopted)

No attention rewrite gave a worthwhile speedup at equal accuracy; the model in this folder is unchanged.

**Full model** (O3 build, `hrt_model_exec perf` and the 4-sequence VO benchmark on the board):

| model | ms per call | change | mean ATE % |
| --- | --- | --- | --- |
| this folder | 4,424 | | 4.19 |
| fused split | 4,456 | +0.7% | 4.37 |
| fused split, 1/128 folded into the V weights | 4,362 | −1.4% | same graph in float |

Fused split: `softmax` written out with the 1/128 rescale moved onto the row sums, and the split done with Relu and
Sub (the BPU Clip keeps its input's quantization range).

**One global block** (block 5 cut out of the model; O2 compile estimate, ~1 h instead of ~4.5 h at O3; quantization
error of its output vs float). Used to pick candidates; only the fused split was built as a full model:

| change | block latency | block error | full model |
| --- | --- | --- | --- |
| none | 717 ms | 0.086 | |
| unnormalized attention, `(exp(S) @ V) / sum` | 372 ms | 0.136 | simulated only: focal error 1.5% → 13% |
| fused split | 644 ms | 0.080 | built, −1.4% (above) |
| per-head QKV projections | 678 ms | 0.090 | not built |
| `compile_mode: bandwidth` | 697 ms | | not built |
| query tiling, 2 tiles | 692 ms | | not built |
| fused split + per-head QKV + bandwidth | 635 ms | 0.085 | not built |

The block-level −10% of the fused split shrank to −1.4% in the full model: O3 already compiles the current split
better than O2, and the local-attention blocks got slower. Larger gains need a DA3 re-export: a 448×252 input cuts
tokens by 20%, 3-frame windows cut global attention ~2.8×.

## Reference: X5 CPU only

onnxruntime 1.22 on the board's CPU (8× Cortex-A55), original ONNX, 1 warm-up + 3 timed calls:
`da3_small_2` 6.1 s per call, `da3_small_5` 16.9 s per call (4.2 s per VO frame).
