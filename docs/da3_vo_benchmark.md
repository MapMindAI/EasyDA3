# DA3 model benchmark for DA3-only VO

Which DA3 ONNX export should `da3_vo` use? All five exports in `third_party/EasyTensorRT` were run through
`SequentialDA3VO` on four sequences with COLMAP poses as ground truth (run date 2026-12-03).

## Recommendation

**Use `da3_base_5`.**

- It has the most accurate per-frame poses: rotation and translation-direction errors between adjacent frames are
  about **half** those of every small model (0.46° vs 0.92–0.95°, 2.8° vs 5.8–6.7°, averaged over 4 sequences).
  `da3_base_10` is no more accurate per frame (0.51°, 3.5°).
- It fits a 4 GB GPU. `da3_base_10` does not: ONNX Runtime fails with out-of-memory on the GTX 1650 Ti.
- It costs 0.63 s per frame with ONNX Runtime on a GTX 1650 Ti. A TensorRT FP16 engine of the same model runs
  in 1.17 s per call instead of 2.53 s, i.e. about **0.29 s per frame** (2.2× faster).
- Chained-trajectory ATE is 2.8% of path length. That is better than every small model (3.5–4.8%) and close to
  `da3_base_10` (2.5%).

On a CPU-only machine everything is about 3× slower (`da3_base_5`: 1.9 s per frame on an i7-10750H), so for CPU
use **`da3_small_5`** (0.6 s per frame); see [CPU only](#speed-gpu-vs-cpu-only).

If speed matters more than accuracy, use **`da3_small_5`**. It is the cheapest per frame (0.22 s), and its pose
accuracy is no worse than `da3_small_2` or `da3_small_10`. Among the small exports, the 2- and 10-frame windows
give no accuracy gain.

## Setup

| | |
| --- | --- |
| Hardware | GTX 1650 Ti (4 GB), 12 CPU threads |
| Backend | Triton 2.58 ONNX Runtime backend on GPU (`da3_vo/triton/run_triton_server.sh`). `da3_base_10` used CPU onnxruntime 1.26 because GPU ran out of memory, so **its latency is CPU time and not comparable** |
| Model input | 504x280. Each 1000x1000 90° FOV image is center-cropped to 1000x556, then resized |
| VO | `SequentialDA3VO`, window overlap 1 (stride N−1); scale from the median depth ratio on the shared frame |
| Ground truth | COLMAP `sparse/0` poses of the `front/` camera of each 360° rig session |
| Frames | every 2nd frame, at most 150 per sequence (main table); every frame of `VID_20260902_113042_00_006` (full-rate table) |

| sequence | frames used | reference path length (COLMAP units) |
| --- | --- | --- |
| VID_20260904_155849_009 | 150 | 106.0 |
| VID_20260904_153909 | 150 | 59.8 |
| VID_20260902_113042_00_006 | 52 | 122.6 |
| DJI_20261026125945_0013_D | 47 | 139.4 |

### Metrics

- **latency / call**: one DA3 inference on N frames, after warm-up. **ms / frame** = total inference time ÷ input
  frames, which accounts for the overlapping frames being inferred twice.
- **adj. rot / t-dir err** (main accuracy metric): the DA3 relative pose between *adjacent* frames inside each
  window, compared with COLMAP. Rotation angle error, and angle between translation directions. Scale-free and
  independent of chaining, with the same baseline for every N, so it measures the model itself.
- **rot err, frame 0→k**: the same, but relative to the window's first frame. Baselines grow with N, so larger
  windows score worse by construction. Shown only for reference.
- **ATE %**: RMSE of camera centres after Sim(3) Umeyama alignment, as a percentage of path length. **RPE rot**: mean
  per-step rotation error of the chained trajectory.

All numbers are medians per sequence, averaged over sequences.

## Results: 4 sequences, every 2nd frame

![Accuracy per model: adjacent-frame rotation error, translation-direction error, and ATE](images/da3_vo_accuracy.png)

| model | N | latency ms / call | ms / frame | adj. rot err deg | adj. t-dir err deg | rot err deg, frame 0→k | ATE % | RPE rot deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| da3_small_2 | 2 | 306 | 302 | 0.93 | 5.77 | 0.93 | 4.83 | 1.42 |
| da3_small_5 | 5 | 877 | **222** | 0.92 | 6.37 | 1.70 | 4.48 | 1.27 |
| da3_small_10 | 10 | 2172 | 255 | 0.95 | 6.68 | 3.53 | 3.53 | 1.42 |
| **da3_base_5** | 5 | 2507 | 634 | **0.46** | **2.82** | **0.76** | 2.82 | **0.67** |
| da3_base_10 | 10 | 16140 (CPU) | 1899 (CPU) | 0.51 | 3.47 | 1.19 | **2.49** | 0.70 |

GPU memory in use after loading (whole GPU, including about 140 MB idle): small_2 0.7 GB, small_5 2.3 GB,
small_10 3.2 GB, base_5 3.7 GB, base_10 out of memory.

### Per sequence

| sequence | model | adj. rot err deg | adj. t-dir err deg | ATE % | RPE rot deg |
| --- | --- | --- | --- | --- | --- |
| VID_20260904_155849_009 | da3_small_2 | 2.00 | 7.33 | 5.47 | 3.26 |
| VID_20260904_155849_009 | da3_small_5 | 1.95 | 8.56 | 5.07 | 2.80 |
| VID_20260904_155849_009 | da3_small_10 | 2.00 | 9.14 | 3.16 | 3.17 |
| VID_20260904_155849_009 | da3_base_5 | 0.68 | 2.98 | 5.36 | 1.27 |
| VID_20260904_155849_009 | da3_base_10 | 0.72 | 3.51 | 3.60 | 1.22 |
| VID_20260904_153909 | da3_small_2 | 0.73 | 9.94 | 6.50 | 1.33 |
| VID_20260904_153909 | da3_small_5 | 0.75 | 10.53 | 6.04 | 1.25 |
| VID_20260904_153909 | da3_small_10 | 0.73 | 10.36 | 5.72 | 1.25 |
| VID_20260904_153909 | da3_base_5 | 0.39 | 3.06 | 2.26 | 0.58 |
| VID_20260904_153909 | da3_base_10 | 0.42 | 3.81 | 2.35 | 0.58 |
| VID_20260902_113042_00_006 | da3_small_2 | 0.64 | 2.20 | 1.73 | 0.69 |
| VID_20260902_113042_00_006 | da3_small_5 | 0.65 | 2.49 | 1.35 | 0.69 |
| VID_20260902_113042_00_006 | da3_small_10 | 0.76 | 3.29 | 1.48 | 0.92 |
| VID_20260902_113042_00_006 | da3_base_5 | 0.47 | 1.89 | 0.79 | 0.52 |
| VID_20260902_113042_00_006 | da3_base_10 | 0.62 | 2.64 | 0.54 | 0.69 |
| DJI_20261026125945_0013_D | da3_small_2 | 0.34 | 3.63 | 5.63 | 0.40 |
| DJI_20261026125945_0013_D | da3_small_5 | 0.32 | 3.91 | 5.44 | 0.36 |
| DJI_20261026125945_0013_D | da3_small_10 | 0.33 | 3.94 | 3.76 | 0.35 |
| DJI_20261026125945_0013_D | da3_base_5 | 0.28 | 3.34 | 2.86 | 0.29 |
| DJI_20261026125945_0013_D | da3_base_10 | 0.26 | 3.91 | 3.46 | 0.29 |

## Results: `VID_20260902_113042_00_006`, every frame (103)

| model | N | latency ms / call | ms / frame | adj. rot err deg | adj. t-dir err deg | rot err deg, frame 0→k | ATE % | RPE rot deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| da3_small_2 | 2 | 302 | 299 | 0.53 | 3.34 | 0.53 | 2.20 | 0.56 |
| da3_small_5 | 5 | 900 | **227** | 0.42 | 2.72 | 0.57 | 1.35 | 0.46 |
| da3_small_10 | 10 | 2182 | 254 | 0.45 | 3.59 | 0.66 | 1.14 | 0.52 |
| **da3_base_5** | 5 | 2513 | 634 | 0.33 | **2.01** | **0.48** | 0.90 | **0.32** |
| da3_base_10 | 10 | 16795 (CPU) | 1957 (CPU) | **0.31** | 2.35 | 0.74 | **0.64** | 0.36 |

The ranking is the same as in the main table. With the smaller motion between frames at full rate, every model is
more accurate.

![VID_20260902_113042_00_006, every frame](images/da3_vo_VID_20260902_113042_00_006_full.png)

![VID_20260904_153909](images/da3_vo_VID_20260904_153909.png)

![VID_20260904_155849_009](images/da3_vo_VID_20260904_155849_009.png)

## Speed: GPU vs CPU only

Inference time per model with the same 5 real frames, measured with `scripts/benchmark_latency.py` (1 warm-up and
5 timed calls). **Per VO frame** = latency per call ÷ (N − 1): with window overlap 1, each call yields N − 1 new
frames.

| model | N | GPU ms / call | GPU ms / VO frame | CPU-only ms / call | CPU-only ms / VO frame | CPU ÷ GPU |
| --- | --- | --- | --- | --- | --- | --- |
| da3_small_2 | 2 | 297 | 297 | 765 ± 22 | 765 | 2.6× |
| da3_small_5 | 5 | 881 | **220** | 2,349 ± 64 | **587** | 2.7× |
| da3_small_10 | 10 | 2,161 | 240 | 7,120 ± 245 | 791 | 3.3× |
| da3_base_5 | 5 | 2,532 | 633 | 7,447 ± 479 | 1,862 | 2.9× |
| da3_base_10 | 10 | out of memory | - | 16,423 ± 852 | 1,825 | - |

- GPU: GTX 1650 Ti (4 GB) via Triton's ONNX Runtime backend (FP32 ONNX). CPU only: onnxruntime 1.26
  `CPUExecutionProvider`, Intel i7-10750H (6 cores / 12 threads), default threading.
- On this hardware the GPU is only about 3× faster than the CPU. The ranking is the same on both: `small_5` is the
  cheapest per VO frame, `base_5` costs about 3× more, and `base_10` costs the same as `base_5` per frame on CPU.
- CPU numbers are noisy on this laptop (one core is permanently busy with kernel interrupt handling and the CPU
  runs near 99 °C); the ± column is the spread over 5 calls.
- TensorRT FP16 (`trtexec`, same GPU, `da3_base_5` only): **1,169 ms / call, 292 ms / VO frame**, 2.2× faster than
  Triton's ONNX Runtime backend.

![Inference time per VO frame, GPU vs CPU only](images/da3_vo_latency.png)

## Where the time goes in `da3_base_5`

`scripts/profile_components.py` runs the model in onnxruntime with profiling on, or reads a TensorRT engine
profile, and assigns every kernel to one part of the network by its ONNX node name:

- **DINOv2 backbone** (ViT-B, 12 blocks): patch embedding, then per block attention + MLP + norms. Blocks 0–4, 6, 8
  and 10 use **self-attention** within each frame (5 sequences of 721 tokens). Blocks 5, 7, 9 and 11 use
  **cross-frame attention** over all 5 frames at once (1 sequence of 3,605 tokens). The type of each block is read
  from the measured input shape of its Q·Kᵀ product, not assumed.
- **Heads**: the DPT depth head (`model/head`) and the camera head (`model/cam_dec`).

onnxruntime expands some ops when it loads the model (softmax and GELU become several ops without a module
name). Those kernels are assigned to the module of the kernel that ran just before them, so every millisecond is
accounted for (unassigned: 0.7 ms).

### Dataflow

The parts above, as they are wired in the `da3_base_5` ONNX graph (read from the graph, not from the paper).
Times are **CPU / GPU** ms: onnxruntime FP32 on the i7-10750H / TensorRT FP16 on the GTX 1650 Ti. Block times are
per block (attention + MLP + norms).

```mermaid
flowchart TD
  img["image<br/>1 × 5 × 3 × 280 × 504"] --> pe["Patch embedding: 14 × 14 conv + cls token<br/>5 frames × 721 tokens × 768<br/>0.6 / 0.7 ms"]
  pe --> b0["Blocks 0–2: self-attention<br/>363 / 81 ms each"]
  b0 --> ref["Reference-view selection<br/>ArgMin on block-2 features, frames reordered"]
  ref --> b3["Block 3: self-attention<br/>363 / 81 ms"]
  b3 --> b4["Block 4: self-attention, RoPE from here on<br/>363 / 81 ms"]
  b4 --> b5["Block 5: cross-frame attention<br/>1 × 3,605 tokens<br/>731 / 120 ms"]
  b5 --> b6["Block 6: self-attention<br/>363 / 81 ms"]
  b6 --> b7["Block 7: cross-frame attention<br/>731 / 120 ms"]
  b7 --> b8["Block 8: self-attention<br/>363 / 81 ms"]
  b8 --> b9["Block 9: cross-frame attention<br/>731 / 120 ms"]
  b9 --> b10["Block 10: self-attention<br/>363 / 81 ms"]
  b10 --> b11["Block 11: cross-frame attention<br/>731 / 120 ms"]
  b4 & b5 --> f1["Feature 1<br/>block 4 ‖ norm(block 5)"]
  b6 & b7 --> f2["Feature 2<br/>block 6 ‖ norm(block 7)"]
  b8 & b9 --> f3["Feature 3<br/>block 8 ‖ norm(block 9)"]
  b10 & b11 --> f4["Feature 4<br/>block 10 ‖ norm(block 11)"]
  f1 & f2 & f3 & f4 --> dpt["DPT depth head<br/>project + resize, 4 fusion stages, output convs<br/>929 / 37 ms"]
  f4 -->|"token 0, 1,536-d"| cam["Camera head<br/>MLP → FOV, quaternion, translation<br/>0.9 / 0.1 ms"]
  dpt --> depth["depth, depth_conf<br/>1 × 5 × 280 × 504"]
  cam --> pose["intrinsics 1 × 5 × 3 × 3<br/>extrinsics (w2c) 1 × 5 × 3 × 4"]

  classDef self fill:#dbe9fb,stroke:#257de0,color:#191919
  classDef cross fill:#fde3d4,stroke:#f47230,color:#191919
  classDef head fill:#f2f2f2,stroke:#666666,color:#191919
  class b0,b3,b4,b6,b8,b10 self
  class b5,b7,b9,b11 cross
  class dpt,cam head
```

- Blue blocks attend within each frame (5 sequences of 721 tokens); orange blocks attend across all 5 frames
  (1 sequence of 3,605 tokens). Backbone total: 8 × 363 + 4 × 731 ≈ 5,830 ms on CPU, 8 × 81 + 4 × 120 ≈ 1,130 ms
  on the GPU.
- The four features concatenate the output of a self-attention block with the normalised output of the
  cross-frame block after it (2 × 768 channels), with the frames put back in input order. The depth head uses all
  four; the camera head uses only token 0 of the last one.
- 721 tokens per frame = 20 × 36 patches + 1 cls token.

Inside one block (blocks 0–3 skip RoPE). Times are per block, CPU / GPU:

```mermaid
flowchart TD
  x["tokens in<br/>self: 5 × 721 × 768 · cross: 1 × 3,605 × 768"] --> n1["LayerNorm"]
  n1 --> qkv["QKV projection 768 → 3 × 768<br/>self 56.8 / 16.8 · cross 54.7 / 16.3"]
  qkv --> qk["Q/K norm + RoPE<br/>self 13.1 / 0.1 · cross 26.9 / 0.5"]
  qk --> sdpa["Q·Kᵀ → softmax → · V, 12 heads × 64<br/>self 81.4 / 11.1 · cross 436.4 / 50.3"]
  sdpa --> proj["Output projection 768 → 768<br/>self 17.9 / 5.5 · cross 18.1 / 5.4"]
  proj --> r1(("+ layer scale<br/>residual"))
  x --> r1
  r1 --> n2["LayerNorm"]
  n2 --> mlp["MLP: fc1 768 → 3,072, GELU, fc2 3,072 → 768<br/>self 172 / 47 · cross 171 / 47"]
  mlp --> r2(("+ layer scale<br/>residual"))
  r1 --> r2
  r2 --> y["tokens out"]

  classDef hot fill:#fde3d4,stroke:#f47230,color:#191919
  class sdpa hot
```

- Only the attention core (orange) depends on the token grouping: its cost grows with the square of the sequence
  length, so it is 5.4× more expensive in a cross-frame block on CPU and 4.5× on the GPU. Everything else costs
  the same in both kinds of block because it is applied to each token separately.
- Not shown: reshapes and transposes (12–14 ms on CPU, under 0.3 ms on the GPU) and the norms, layer scales and
  residual adds (9–10 ms on CPU, 0.3 ms on the GPU).

### CPU only (onnxruntime, i7-10750H), 10 runs

| part | component | ms | share |
| --- | --- | --- | --- |
| DINOv2 backbone | Patch embedding | 0.6 | 0.0% |
| | Self-attention (8 blocks) | 1,452 | 21.3% |
| | Cross-frame attention (4 blocks) | 2,199 | **32.2%** |
| | MLP (12 blocks) | 2,057 | 30.1% |
| | Norms, layer scale, residuals | 115 | 1.7% |
| | Token reshuffle, camera token, output norms | 73 | 1.1% |
| Heads | Depth head (DPT) | 929 | 13.6% |
| | Camera head | 0.9 | 0.0% |
| | **Total** | **6,826** | |

Each share varies by at most ±0.2 percentage points across the 10 runs. Absolute times drift by up to about 10%
between invocations on this machine, so compare shares rather than milliseconds.

![Share of da3_base_5 inference time per component](images/da3_vo_profile_components.png)

Attention cost per block, by step:

| step | self-attention ms / block | cross-frame ms / block |
| --- | --- | --- |
| QKV projection | 56.8 | 54.7 |
| Q/K norm | 3.6 | 7.4 |
| RoPE | 9.5 | 19.5 |
| Q·Kᵀ + softmax | 67.4 | **350.4** |
| attention · V | 14.0 | 86.0 |
| Output projection | 17.9 | 18.1 |
| Reshape / transpose / other | 12.3 | 13.6 |
| **Total** | **182** | **550** |

![Attention cost per block, self vs cross-frame](images/da3_vo_profile_attention.png)

- **The backbone is 86% of the time and the heads 14%.** The camera head is negligible.
- **One cross-frame block costs about 3× a self-attention block** (550 vs 182 ms). The projections cost the same
  in both, because they are linear in the number of tokens. The difference is the attention matrix: one
  3,605 × 3,605 matrix per head instead of five 721 × 721 matrices, so 5× the multiply-adds in Q·Kᵀ and in
  attention · V. Softmax over that matrix is the largest single cost.
- So the 4 cross-frame blocks take more time (32%) than the 8 self-attention blocks (21%). Cross-frame attention
  grows with the square of the window size N, which is why a larger window costs more per frame on the GPU
  (`small_10` 240 ms vs `small_5` 220 ms per VO frame) despite processing more new frames per call.

### GPU (TensorRT FP16, GTX 1650 Ti), 21 runs

TensorRT fuses many ONNX nodes into one kernel. Built with `--profilingVerbosity=detailed`, each engine layer lists
the ONNX nodes it came from, so the same breakdown works: a fused layer is split over the components of its source
nodes. Only 4 ms of the 1,171 ms is in layers that span more than one component (e.g. a norm fused into the next
matmul), and 4 ms is in reformat copies with no source node.

| part | component | ms | share | CPU share |
| --- | --- | --- | --- | --- |
| DINOv2 backbone | Patch embedding | 0.7 | 0.1% | 0.0% |
| | Self-attention (8 blocks) | 270 | 23.1% | 21.3% |
| | Cross-frame attention (4 blocks) | 291 | 24.8% | 32.2% |
| | MLP (12 blocks) | 562 | **48.0%** | 30.1% |
| | Norms, layer scale, residuals | 3 | 0.3% | 1.7% |
| | Token reshuffle, camera token, output norms | 3 | 0.3% | 1.1% |
| Heads | Depth head (DPT) | 37 | 3.1% | 13.6% |
| | Camera head | 0.1 | 0.0% | 0.0% |
| | Other (reformat copies) | 4 | 0.4% | 0.0% |
| | **Total** | **1,171** | | |

TensorRT reports one mean per layer, so there is no per-run spread; its total matches the measured GPU compute time
(1,169 ms).

Attention cost per block, by step. TensorRT runs Q·Kᵀ, softmax and attention · V as one fused MHA kernel:

| step | self-attention ms / block | cross-frame ms / block |
| --- | --- | --- |
| QKV projection | 16.8 | 16.3 |
| Fused Q·Kᵀ + softmax + attention · V | 11.1 | **50.3** |
| Output projection | 5.5 | 5.4 |
| Q/K norm, RoPE, other | 0.3 | 0.7 |
| **Total** | **33.8** | **72.7** |

- **On the GPU the MLP is the largest cost (48%), not attention.** The fused MHA kernel never writes the
  attention matrix to memory, which removes most of the softmax cost that dominates on CPU. A cross-frame block
  costs 2.2× a self-attention block (73 vs 34 ms), against 3× on CPU, and the fused kernel itself is 4.5× slower for
  cross-frame attention (50 vs 11 ms), close to the 5× more multiply-adds.
- **The depth head is cheap on the GPU** (3%, 37 ms; 14% on CPU): its convolutions run well in FP16.
- **The backbone is 97% of the GPU time.** To make `da3_base_5` faster, shrink the backbone work: fewer tokens
  (lower resolution) cuts MLP and attention together; a smaller window N cuts the cross-frame share.

## Observations

- **Backbone matters, window size doesn't.** `base_5` has lower adjacent-frame rotation and translation-direction
  error than every small model on all four sequences. (`base_10` also wins on rotation everywhere, but its
  translation-direction error on DJI, 3.91°, is about the same as the small models'.) Within a backbone, N = 2, 5
  and 10 give the same per-frame accuracy, so a larger window costs more without making each pose better.
- **Larger windows tend to reduce chaining error.** `small_10` has lower ATE than `small_5` on 3 of 4 sequences;
  `base_10` beats `base_5` on 2 of 4 and is lower on average (2.49% vs 2.82%). Per-frame accuracy is equal, so the
  gain comes from fewer windows, which means fewer scale hand-offs between them.
- **ATE is dominated by scale drift from chaining.** The trajectories shrink or grow along the path (see
  `VID_20260904_155849_009`) because each window's scale comes from depth on a single shared frame. On that
  sequence `base_5` has the best poses but an ATE no better than the small models, because of one bad scale
  hand-off. This is a property of the simple `SequentialDA3VO`. More overlap, scale from several frames, or a
  pose-graph back end would reduce it, independently of which model is chosen.
- `da3_small_2` is the slowest per frame among the small models: with N = 2 and overlap 1, every frame is inferred
  twice.

## Caveats

- The ground truth is COLMAP output (pseudo ground truth); COLMAP units are arbitrary, so errors are given in % of
  path length or in degrees.
- One camera (`front/`) of 360° rig footage, cropped to 504x280. Narrower-FOV or different scenes may rank
  differently.
- The component breakdown covers onnxruntime on CPU and TensorRT FP16 on the GPU. Triton's ONNX Runtime GPU
  backend was not profiled; its split is likely between the two.
- Latencies are ONNX Runtime on a GTX 1650 Ti. With TensorRT and a larger GPU the absolute numbers will change; the
  relative cost of the models should not change much.
- `da3_base_10` accuracy comes from CPU onnxruntime, so its latency columns are not comparable.

## Reproduce

```bash
GRPC_PORT=8101 ./da3_vo/triton/run_triton_server.sh          # 8001 if free
D=/path/to/EasyGaussianSplatting/data
SEQ="--colmap-root $D/VID_20260904_155849_009 --colmap-root $D/VID_20260904_153909 \
     --colmap-root $D/VID_20260902_113042_00_006 --colmap-root $D/DJI_20261026125945_0013_D \
     --colmap-prefix front/ --step 2 --max-frames 150 --overlap 1"
python da3_vo/scripts/benchmark.py --models da3_small_2 da3_small_5 da3_small_10 da3_base_5 \
  --backend triton --triton-url localhost:8101 $SEQ --output-dir output_da3_vo_benchmark
python da3_vo/scripts/benchmark.py --models da3_base_10 --backend onnxruntime $SEQ \
  --warmup 1 --output-dir output_da3_vo_benchmark_base10_cpu   # 4 GB GPU: CPU only

# speed: GPU (Triton) and CPU only
IMG=$D/VID_20260902_113042_00_006/images/front
python da3_vo/scripts/benchmark_latency.py --backend triton --triton-url localhost:8101 --image-dir $IMG \
  --output output_da3_vo_latency/gpu.json
python da3_vo/scripts/benchmark_latency.py --backend onnxruntime --ort-providers CPUExecutionProvider \
  --image-dir $IMG --output output_da3_vo_latency/cpu.json

# where the time goes in da3_base_5 (CPU)
python da3_vo/scripts/profile_components.py --model da3_base_5 --providers CPUExecutionProvider \
  --image-dir $IMG --runs 10 --warmup 2 --output output_da3_vo_profile/da3_base_5_cpu.json

# where the time goes in da3_base_5 (GPU, TensorRT FP16; run trtexec inside the Triton image)
docker run --rm --gpus all -v $PWD:/repo ghcr.io/mapmindai/tritonserver_amd64:latest \
  /usr/src/tensorrt/bin/trtexec \
  --onnx=/repo/third_party/EasyTensorRT/model_repository/depthanything3_onnx/1/da3_base_5_504x280.onnx \
  --fp16 --precisionConstraints=obey --profilingVerbosity=detailed --separateProfileRun --iterations=20 \
  --exportProfile=/repo/output_da3_vo_profile/trt/profile.json --exportLayerInfo=/repo/output_da3_vo_profile/trt/layers.json
python da3_vo/scripts/profile_components.py --model da3_base_5 --trt-profile output_da3_vo_profile/trt/profile.json \
  --trt-layers output_da3_vo_profile/trt/layers.json --output output_da3_vo_profile/da3_base_5_trt_fp16.json

# charts
python da3_vo/scripts/plot_benchmark.py \
  --results output_da3_vo_benchmark/results.json output_da3_vo_benchmark_base10_cpu/results.json \
  --latency output_da3_vo_latency/gpu.json output_da3_vo_latency/cpu.json \
  --latency-labels "GPU: GTX 1650 Ti, Triton ONNX Runtime" "CPU only: onnxruntime, 12 threads" \
  --profiles output_da3_vo_profile/da3_base_5_cpu.json output_da3_vo_profile/da3_base_5_trt_fp16.json \
  --profile-labels "CPU: onnxruntime FP32, i7-10750H" "GPU: TensorRT FP16, GTX 1650 Ti" --output-dir docs/images
```
