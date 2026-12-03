# DA3 model benchmark for DA3-only VO

Which DA3 ONNX export should `da3_vo` use? All five exports in `third_party/EasyTensorRT` were run through
`SequentialDA3VO` on four sequences with COLMAP poses as ground truth (run date 2026-12-03).

## Recommendation

**Use `da3_base_5`.**

- It has the most accurate per-frame poses: rotation and translation-direction errors between adjacent frames are
  about **half** those of every small model (0.46° vs 0.92–0.95°, 2.8° vs 5.8–6.7°, averaged over 4 sequences).
  `da3_base_10` is no more accurate per frame (0.51°, 3.5°).
- It fits a 4 GB GPU. `da3_base_10` does not: ONNX Runtime fails with out-of-memory on the GTX 1650 Ti.
- It costs 0.63 s per frame with ONNX Runtime on a GTX 1650 Ti. A TensorRT FP16 plan should be about 2.4× faster
  (EasyTensorRT measured DA3 on this GPU at 2.9 s → 1.2 s for 10 images).
- Chained-trajectory ATE is 2.8% of path length. That is better than every small model (3.5–4.8%) and close to
  `da3_base_10` (2.5%).

If speed matters more than accuracy, use **`da3_small_5`**. It is the cheapest per frame (0.22 s), and its pose
accuracy is no worse than `da3_small_2` or `da3_small_10`. Among the small exports, the 2- and 10-frame windows
give no accuracy gain.

## Setup

| | |
| --- | --- |
| Hardware | GTX 1650 Ti (4 GB), 12 CPU threads |
| Backend | Triton 2.58 ONNX Runtime backend on GPU (`da3_vo/run_triton_server.sh`). `da3_base_10` used CPU onnxruntime 1.26 because GPU ran out of memory, so **its latency is CPU time and not comparable** |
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
- Latencies are ONNX Runtime on a GTX 1650 Ti. With TensorRT and a larger GPU the absolute numbers will change; the
  relative cost of the models should not change much.
- `da3_base_10` accuracy comes from CPU onnxruntime, so its latency columns are not comparable.

## Reproduce

```bash
GRPC_PORT=8101 ./da3_vo/run_triton_server.sh          # 8001 if free
D=/path/to/EasyGaussianSplatting/data
SEQ="--colmap-root $D/VID_20260904_155849_009 --colmap-root $D/VID_20260904_153909 \
     --colmap-root $D/VID_20260902_113042_00_006 --colmap-root $D/DJI_20261026125945_0013_D \
     --colmap-prefix front/ --step 2 --max-frames 150 --overlap 1"
python da3_vo/benchmark.py --models da3_small_2 da3_small_5 da3_small_10 da3_base_5 \
  --backend triton --triton-url localhost:8101 $SEQ --output-dir output_da3_vo_benchmark
python da3_vo/benchmark.py --models da3_base_10 --backend onnxruntime $SEQ \
  --warmup 1 --output-dir output_da3_vo_benchmark_base10_cpu   # 4 GB GPU: CPU only
```
