# vggt_rk3588

VGGT-μ on the RK3588 NPU (Firefly ROC-RK3588S-PC, 3 NPU cores, librknnrt 2.5.0). Work in progress.

| File | Runs on | What it does |
| --- | --- | --- |
| `export_static_onnx.py` | host, vggt-mu env | VGGT-μ -> ONNX at one fixed (N, H, W), with no control flow |
| `convert_rknn.py` | host, rknn-toolkit2 | Static ONNX -> fp16 RKNN for rk3588 |
| `make_reference.py` | host, vggt-mu env | One window of real frames and the onnxruntime outputs of `vggt_mu/models/vggtmu.onnx`, as an npz |
| `benchmark_npu.py` | board, rknn-toolkit-lite2 | NPU inference time, and the NPU outputs vs the reference |
| `compare_poses.py` | host, vggt-mu env | Solved poses, focal lengths and scale from the NPU outputs vs the reference |

RKNN needs static shapes, so each (N, H, W) is its own model. The RKNN model takes only `images`, the N frames stacked
along the height as (1, 3, N*H, W) in [0, 1], with no conditioning (VO); `export_static_onnx.py`'s docstring says why.

```bash
export PYTHONPATH=$PWD/vggt-mu/src
python vggt_rk3588/export_static_onnx.py --frames 5 --width 256 --height 144  # -> output/vggt_rk3588/vggtmu_n5_144x256.onnx
python vggt_rk3588/make_reference.py --frames 5 --width 256 --height 144     # -> output/vggt_rk3588/reference_n5_144x256.npz
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_n5_144x256.onnx   # -> ..._fp16.rknn (rknn-toolkit2 env, about 6 min)
```

On the board (librknnrt 2.5.0 in `/usr/lib`; 2.3.2 backed up in `~/EasyDeepVO/runtime/`), with the repo's
`common/` and `vggt_rk3588/` copied to `~/EasyDeepVO` and rknn-toolkit-lite2 2.5.0 and ruamel.yaml installed in
`~/EasyDeepVO/pylib` (`pip3 install --target`; the board has no venv):

```bash
cd ~/EasyDeepVO && PYTHONPATH=pylib python3 vggt_rk3588/benchmark_npu.py \
    output/vggt_rk3588/vggtmu_n5_144x256_fp16.rknn output/vggt_rk3588/reference_n5_144x256.npz --cores 0_1_2 \
    --save-outputs output/vggt_rk3588/npu_outputs_n5_144x256.npz
```

Back on the host, after copying the npz back:

```bash
python vggt_rk3588/compare_poses.py output/vggt_rk3588/reference_n5_144x256.npz output/vggt_rk3588/npu_outputs_n5_144x256.npz
```

## Progress

Model: N=5, 144x256, fp16, rknn-toolkit2 2.4.2a1. Times are the median of 10 runs of `rknnlite` inference (input
conversion included).

| Date | Step | Result |
| --- | --- | --- |
| 2026-12-10 | First conversion | Runs: 1112 ms per window (3 cores). Outputs wrong |
| 2026-12-10 | Simulator per-layer analysis | DINOv3's residual stream reaches 8.5e4, past the fp16 maximum: inf, then NaN from encoder block 3. Fixed by scaling the encoder residual stream by 1/8 (exact in fp32). The simulator then matches onnxruntime (cosine 1.00000 on every output) |
| 2026-12-10 | Board runtime 2.3.2 -> 2.5.0 (matching rknn-toolkit-lite2) | No change in accuracy; removes the version-mismatch warning |
| 2026-12-10 | Inputs | Model takes only `images` as (N, 3, H, W), normalization folded into the patch embedding. `rknnlite` permutes a 4-D NCHW input in place, so repeated calls on one array cycled through three wrong inputs; `benchmark_npu.py` passes a copy per call |
| 2026-12-10 | Board timing | 1115 ms (cores 0_1_2), 1169 ms (0_1), 1174 ms (0): extra cores barely help |
| 2026-12-10 | Board accuracy | Still wrong: solved poses differ from onnxruntime's by 87 to 96% of the translation, focal 255 vs 188 px, scale 1.54 vs 1.67. Same with stacked batch-1 input, optimization levels 0 and 1, and 1- and 2-frame models. Probe outputs: patch embedding and block 0 norm1 exact, block 0 attention output wrong (cosine 0.12), though right in the simulator |
| 2026-12-10 | Block 0 attention scores | Encoder block 0's attention scores reach 7e5 (every other layer stays under 8.2e3): past fp16 on the hardware, which the simulator computes more precisely. Fixed by computing block 0's scores divided by 64, subtracting the row maximum, then multiplying back (exact in fp32; in fp16 emulation the pose moves 0.1 mm) |
| 2026-12-10 | Board accuracy, fixed | Outputs within 0.4 to 2.9% of each output's largest absolute value. Poses vs onnxruntime: 2 to 5 cm over 3.36 m of travel, at most 0.03 deg; focal within 1 px, scale 1.664 vs 1.670 |
| 2026-12-10 | Board timing | 1190 ms (cores 0_1_2), 1237 ms (0_1), 1232 ms (0): extra cores barely help |

Next:
- Time breakdown (encoder, trunk, heads); 1.19 s for 5 frames is about 240 ms per frame.
- Try lower resolution or fewer frames, and the C API (`rknn_server` for on-device profiling).
- Conditioning (known poses, for localization) is fixed to none: with conditioning inputs the board gave wrong outputs.
