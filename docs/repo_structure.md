# Repository structure

```
EasyDeepVO/
├── README.md                  Project overview and quick start
├── AGENTS.md                  Guidance for coding agents (CLAUDE.md points here)
├── LICENSE
├── pyproject.toml             black config (line length 120)
├── requirement.txt            pip dependencies (see development.md for what's missing)
├── assets/                    Images/GIFs used by the READMEs
├── docs/                      This documentation
│
├── da3_slam/                  Real-time DA3 visual odometry / mapping
│   ├── README.md
│   ├── da3_streaming.py       Entry point: pipeline factories + demo main()
│   ├── da3_client.py          Triton gRPC client (images only) + point-cloud helpers
│   ├── optical_frontend.py    Sparse LK optical-flow tracker and keyframe selector
│   ├── visualizer.py          Open3D live trajectory / chunk-TSDF viewer (own thread)
│   ├── open3d_tsdf.py         Offline TSDF fusion from a saved SLAM output folder
│   ├── logging_utils.py       Coloured logging helpers
│   ├── backend/
│   │   ├── da3_pose_graph_optimizer.py       GTSAM pose graph: global poses + per-chunk scale
│   │   └── da3_pose_graph_optimizer_test.py  pytest suite for the optimizer
│   └── streaming/
│       ├── __init__.py        Re-exports pipelines and records
│       ├── pipeline.py        DA3StreamingMappingPipeline, DA3SequentialPairMappingPipeline
│       ├── records.py         Dataclasses: KeyframeRecord, DA3ChunkRecord, jobs/results
│       ├── storage.py         StreamingMapStorage: writes keyframes, chunks, manifest.json
│       └── utils.py           Pose/depth math: projection, back-projection, PnP pose estimation
│
├── third_party/
│   └── EasyTensorRT/          git submodule (git-lfs): DA3 ONNX exports, Triton server image/scripts
│
├── da3_vo/                    DA3-only visual odometry
│   ├── README.md
│   ├── __init__.py            Public API (DA3VOBase, SequentialDA3VO, backends, model specs)
│   ├── model/                 DA3 model access
│   │   ├── specs.py           DA3ModelSpec registry: name, frames per call N, input size, ONNX path
│   │   ├── backends.py        DA3Backend base; TritonDA3Backend, OnnxRuntimeDA3Backend; DA3Prediction
│   │   └── preprocess.py      Center-crop + resize to 504x280; CropResize maps intrinsics back
│   ├── vo/                    VO algorithms
│   │   ├── base.py            DA3VOBase (abstract), VOFrame / WindowRecord / VOStepResult records
│   │   └── sequential.py      SequentialDA3VO (sliding windows, depth-ratio scale)
│   ├── evaluation/            Evaluation against reference poses
│   │   ├── metrics.py         Umeyama Sim(3), ATE/RPE, in-window relative-pose metrics
│   │   ├── datasets.py        Image-folder and COLMAP-sequence loaders (reference poses)
│   │   └── trajectory_io.py   TUM trajectory writer, trajectory plots
│   ├── scripts/               CLIs
│   │   ├── run_vo.py          VO on one sequence with one model
│   │   └── cli_common.py      Shared CLI arguments (also used by benchmark/)
│   ├── triton/
│   │   ├── triton_repo.py     Writes model_repository/ with one Triton model per DA3 variant
│   │   └── run_triton_server.sh  Starts Triton (explicit model control) on it
│   ├── logging_utils.py       Same as da3_slam/logging_utils.py
│   └── tests/test_vo.py       Synthetic-backend tests
│
├── benchmark/                 DA3 model benchmarks for da3_vo (results: GitHub wiki)
│   ├── benchmark.py           All models x sequences through SequentialDA3VO -> results.md / results.json
│   ├── benchmark_latency.py   Inference time per model (e.g. CPU only), no VO
│   ├── profile_components.py  Time per stage (per image / cross-view / heads) and component, ORT or TensorRT
│   └── plot_benchmark.py      Charts for the wiki benchmark pages
│
├── rdk/                       Run the da3_vo DA3 models on the RDK X5 BPU (hb_mapper, OpenExplorer docker)
│   ├── onnx_rewrite.py        Graph rewrites: opset 11, FP32, 4D input, split QKV, fixed reference view, ...
│   ├── prepare_onnx.py        CLI: DA3 ONNX -> BPU-friendly opset-11 ONNX, checked against the original
│   ├── prepare_calibration.py CLI: calibration windows (float32 raw) with da3_vo preprocessing
│   ├── build_bpu_model.py     CLI: makertbin YAML + hb_mapper in the toolchain image -> .bin
│   ├── run_hb_mapper.py       hb_mapper without the per-node similarity report (runs in the image)
│   └── bpu_infer.c            libdnn float32 inference for the rdk_bpu backend (ctypes; build on the board)
│
├── vggt_mu/                   Metric VO with VGGT-μ in onnxruntime (needs the vggtmu package for its solver)
│   ├── run_vggt_mu_onnx.py    CLI: image folder -> windows of N frames -> TUM trajectory + intrinsics.json
│   ├── export_onnx.py         CLI: VGGT-μ network -> ONNX with dynamic frames and size, checked against PyTorch
│   ├── benchmark_localization.py  CLI: query + retrieved map frames -> query pose, vs ground truth
│   ├── analyze_localization_uncertainty.py  CLI: benchmark JSON -> query confidence / covariance vs error, plots
│   ├── models/vggtmu.onnx     The export (git-lfs)
│   └── logging_utils.py       Same as da3_slam/logging_utils.py
│
├── common/                    Shared numpy helpers, imported as common.* (repo root on sys.path)
│   ├── geometry.py            Rotation projection, similarity alignment to the map, map-frame covariances
│   └── tests/test_geometry.py pytest suite (CI: .github/workflows/common-tests.yml)
│
└── da3_mvs/                   Offline DA3 multi-view depth from a COLMAP model
    ├── README.md
    ├── da3_client.py          Triton client with pose inputs + CLI over a full COLMAP model
    ├── colmap_loader.py       COLMAP bin/txt I/O, covisibility graph, view chunking
    ├── fuse_rgbd_tsdf.py      CLI: fuse saved depth/conf into a mesh with Open3D TSDF
    └── logging_utils.py       Same as da3_slam/logging_utils.py
```

## Module responsibilities

### `da3_slam/`

| Module | Key symbols | Notes |
| --- | --- | --- |
| `da3_streaming.py` | `build_default_pipeline`, `build_sequential_pair_pipeline`, `main` | Hard-coded Triton URL and demo image glob. `main()` currently uses the pair pipeline. |
| `optical_frontend.py` | `OpticalFlowKeyframeProcessor`, `OpticalFlowResult`, `create_optical_flow_processor`, `visualize_optical_flow_result` | Presets `tight` / `mediate` (aliases `medium`, `moderate`) / `loose`. Keyframe triggers: median pixel motion, radial scale change, or too few tracks. |
| `da3_client.py` | `DepthAnything3`, `merge_rgbd_to_pointcloud_numpy`, `save_pointcloud_ply` | Finds the Triton model whose name contains `depthanything3`. |
| `streaming/pipeline.py` | `DA3StreamingMappingPipeline`, `DA3SequentialPairMappingPipeline` | Owns all mapping state and the backend worker thread. |
| `streaming/records.py` | `KeyframeRecord`, `DA3ChunkRecord`, `DA3BackendJob`, `DA3BackendResult`, `MappingProcessResult` | |
| `streaming/storage.py` | `StreamingMapStorage` | On-disk layout, see [data_formats.md](data_formats.md). |
| `streaming/utils.py` | `as_4x4`, `intrinsics_to_K`, `project_depth_to_frame`, `estimate_pose_c2w_cur`, ... | Pure numpy/cv2 helpers. |
| `backend/da3_pose_graph_optimizer.py` | `DA3ChunkPoseGraphOptimizer`, `PoseChunk`, `ImagePosePrior`, `ChunkScalePrior`, `PoseGraphOptimizationResult` | Custom scaled-between factors with numerical Jacobians. |
| `visualizer.py` | `Open3DTrajectoryVisualizer` | Keys: `F` follow, `M` mesh, `P` point cloud. Reads keyframe files from disk to build chunk TSDFs. |
| `open3d_tsdf.py` | `build_open3d_tsdf_from_saved_keyframes` | Reads `manifest.json` + `keyframes/`. |

### `da3_mvs/`

| Module | Key symbols | Notes |
| --- | --- | --- |
| `da3_client.py` | `DepthAnything3` (with `intrinsics_in` / `extrinsics_in`), CLI `__main__` | Rescales DA3 output to COLMAP scale via `_estimate_scale_from_pose_sets`. |
| `colmap_loader.py` | `load_sparse_model`, `build_covisibility_graph`, `chunk_images_from_graph`, `get_chunk_payload`, `extrinsics_to_first_camera_frame` | Also a CLI that prints chunks. Only `PINHOLE` / `SIMPLE_PINHOLE` intrinsics supported. |
| `fuse_rgbd_tsdf.py` | `fuse_tsdf`, CLI | Uses COLMAP poses, not DA3 poses. |

## Ignored / generated paths

From `.gitignore`: `data/`, `output/` (every script's results, e.g. `output/da3_map/`, `output/da3_vo_benchmark/`),
`da3_vo/triton/model_repository/` (generated), `log.txt`, `__pycache__`, `.code*`.
