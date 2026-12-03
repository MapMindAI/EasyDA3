# Data formats and conventions

## Coordinate conventions

| Name | Meaning | Shape |
| --- | --- | --- |
| `w2c` / extrinsics | world-to-camera transform, `x_cam = R x_world + t` | 3x4 or 4x4 (`as_4x4` normalises) |
| `c2w` / pose | camera-to-world, inverse of `w2c` | 4x4 |
| `K` / intrinsics | 3x3 pinhole matrix in pixels of the image it is attached to | 3x3 |

- Camera frame is OpenCV-style: `+Z` forward, `+Y` down, `+X` right. The Open3D viewer uses `front=+Z`,
  `up=-Y` to match.
- DA3 `extrinsics` outputs are **w2c**. In `da3_mvs`, DA3 input extrinsics are also w2c, expressed relative to
  the first image of the chunk (`E0 = I`).
- `DA3ChunkPoseGraphOptimizer` takes c2w by default; pass `input_pose_is_w2c=True` for w2c inputs (the SLAM
  pipeline does). Its outputs (`pose_matrices`) are always c2w.
- Per-chunk DA3 output has an unknown scale. In SLAM, chunk scales are estimated by the optimizer and applied
  to depth when it is used for PnP (`_keyframe_depth_scale_locked`). Scales outside `[1e-4, 1e4]` are treated as
  invalid and replaced by 1.

## Triton model interface

The client picks the first Triton model whose name contains `model_key` (default `depthanything3`), version `1`.

Inputs:

| Name | Shape | Type | Used by |
| --- | --- | --- | --- |
| `image` | `[1, N, 3, H, W]`, default `H=280, W=504`, RGB in `[0, 1]` | FP32 | both |
| `intrinsics_in` | `[1, N, 3, 3]`, K scaled to the 504x280 input | FP32 | `da3_mvs` only |
| `extrinsics_in` | `[1, N, 4, 4]` (w2c) | FP32 | `da3_mvs` only |

Outputs: `depth` `[1, N, h, w]`, `depth_conf` `[1, N, h, w]`, `intrinsics` `[1, N, 3, 3]`,
`extrinsics` `[1, N, 3|4, 4]`.

Clients resize depth/conf back to the original image size and rescale intrinsics. Note: both `fy` and `fx` are
scaled with the x factor (see the TODO in `da3_mvs/da3_client.py`), which is exact only when the aspect ratio is
kept.

Python return value of `DepthAnything3.run`:

| Key | `da3_slam` | `da3_mvs` |
| --- | --- | --- |
| depth | `depth_list` | `depth_list` (in input pose scale) |
| confidence | `depth_conf_list` | `depth_conf_list` |
| intrinsics | `intrinsics_list` | `intrinsics_out_list` |
| extrinsics (w2c) | `extrinsics_list` | `extrinsics_out_list` (translation scaled to input) |
| scale | – | `pose_scale_to_input` |

## SLAM output folder

Written by `da3_slam/streaming/storage.py` under `output_dir` (`output_da3_map/` or `output_da3_map_seq_pair/`):

```
<output_dir>/
├── manifest.json
├── chunks/
│   └── chunk_000000.json            {chunk_id, image_ids, scale, initial_error, final_error}
└── keyframes/
    ├── kf_000000_rgb.png             BGR uint8 keyframe image
    ├── kf_000000_depth.npy           float32 HxW, DA3 depth (chunk-local scale, not multiplied by chunk scale)
    ├── kf_000000_depth_conf.npy      float32 HxW
    ├── kf_000000_depth_and_conf_vis.png
    ├── kf_000000_intrinsics.npy      float64 3x3
    ├── kf_000000_pose_c2w.npy        float64 4x4
    ├── kf_000000_pose_w2c.npy        float64 4x4
    └── kf_000000_meta.json           flags + relative file names
```

`manifest.json` holds the pipeline settings (`window_size`, `da3_stride_new_keyframes`,
`optimizer_num_chunks`), counts, one entry per keyframe (`image_id`, `source_frame_id`, `last_chunk_id`,
`has_*` flags, paths relative to `output_dir`) and one entry per chunk. It is rewritten after every backend job.

Readers of this layout: `open3d_tsdf.py` and `visualizer.py`. Update them if you change it.

## MVS output folder

Written by `da3_mvs/da3_client.py` under `--output-dir`:

```
<output_dir>/
├── depth/<stem>.npy            float32 HxW at original image size, COLMAP scene units
├── depth_conf/<stem>.npy       float32 HxW
└── depth_pair_viz/<stem>.png   depth | confidence side-by-side
```

`<stem>` is the COLMAP `image.name` without extension, with `/` and `\` replaced by `_`.
`fuse_rgbd_tsdf.py` writes the mesh to `--output-mesh`.
