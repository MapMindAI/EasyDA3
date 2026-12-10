# AGENTS.md

Mandatory rules for AI coding agents (and humans) contributing to this repo. Direct user instructions win; flag
the conflict when they do.

## Rules

1. **Read the docs before starting a task**: this file, then the relevant README and `docs/` page (see
   [Docs map](#docs-map)).
2. **Update the docs after changing code**: the matching README, `docs/`, and this file when a folder, entry
   point, CLI flag, default, or convention changes.
3. **Run the simplify skill before opening a PR.** Once the diff is functionally complete, run `/simplify`. Apply
   the legitimate findings; note false positives in the PR summary.
4. **Run the `common/` tests (see [Tests](#tests)) before pushing to a PR or opening one** whenever the change
   touches `common/` or code that calls it.
5. **Keep prose and comments concise.**
   - Docs: tight prose. One sentence beats two. Cut hedges, narration, and sentences that restate a heading.
   - Code comments: only when a reader can't derive the why from the identifiers and structure. No comments that
     restate the code, narrate the task, or reference the PR or a caller. One short line, not a paragraph.
6. **Destructive-action discipline.** No force-push, `git reset --hard`, branch deletion or `--no-verify` without
   explicit user confirmation in the session. In addition:
   - The DA3 `*.onnx` files live in the `third_party/EasyTensorRT` submodule (git-lfs). Don't modify or re-add
     them here; write derived models under the git-ignored `output/`. The VGGT-μ export
     `vggt_mu/models/vggtmu.onnx` is tracked with git-lfs (`.gitattributes`).
   - Never commit or overwrite anything under `data/` or `output/` unless the user asks: they hold
     local datasets and results, not repo content.
7. **Scope discipline.**
   - Keep a change within one application folder unless asked otherwise. Broad reshuffles ship as their own PR;
     a drive-by in files you already touch is fine.
   - No backwards-compatibility shims or feature flags for hypothetical callers. Change every call site in the
     same PR.
   - Hoist duplicated logic into a shared helper in the same PR when the lift is small and stays within the files
     you touch plus one new helper file. The per-folder `logging_utils.py` / `da3_client.py` copies are
     intentional (see [Code conventions](#code-conventions)).
8. **Prefer the simplest design that solves the concrete problem.** No abstraction layers, knobs, extension
   points or pluggable backends "in case we need them later". Drop the "this also lets us…" bullet from designs
   and reviews.
9. **Name things fully; avoid abbreviations** in modules, directories, classes, functions, fields and variables.
   Keep only standard short forms (`src`, `docs`, `id`, unit suffixes like `_ms`, `json`, `url`) and established
   domain terms (`c2w` / `w2c`, `K`, `ATE`, `RPE`, `TSDF`, `onnx`, `bpu`, `rdk`). When in doubt, spell it out.

## What this repo is

EasyDeepVO is a set of Python **clients** for deep visual odometry models: DepthAnything3 (DA3) and VGGT-μ
(`vggt_mu/`). It contains no model code and no training code.
DA3 runs in a Triton Inference Server (built and served by [EasyTensorRT](https://github.com/MapMindAI/EasyTensorRT)),
in-process with onnxruntime, or on the RDK X5 BPU; this repo prepares inputs, runs the model, and does geometry on
the outputs.

Four independent applications, plus the `benchmark/` and `rdk/` scripts for `da3_vo`:

| Folder | What it does | Entry point |
| --- | --- | --- |
| `da3_slam/` | Real-time visual odometry / mapping: optical-flow frontend + asynchronous DA3 backend + GTSAM pose graph + Open3D viewer | `python da3_slam/da3_streaming.py` |
| `da3_mvs/` | Offline multi-view depth: DA3 with known COLMAP poses, then TSDF fusion to a mesh | `python da3_mvs/da3_client.py ...`, `python da3_mvs/fuse_rgbd_tsdf.py ...` |
| `da3_vo/` | DA3-only VO: sliding windows of N frames through a fixed-N ONNX model, chained by shared frames | `python da3_vo/scripts/run_vo.py ...` |
| `benchmark/` | DA3 model benchmarks for `da3_vo`: VO accuracy, latency, per-part profile, charts | `python benchmark/benchmark.py ...` |
| `rdk/` | Compile the `da3_vo` DA3 models for the RDK X5 BPU (ONNX rewrites, calibration, `hb_mapper` in docker) | `python rdk/prepare_onnx.py ...` |
| `vggt_mu/` | Metric VO with VGGT-μ (not DA3) exported to ONNX: windows of N frames in onnxruntime, vggt-mu's pose solver | `python vggt_mu/run_vggt_mu_onnx.py ...` |
| `common/` | Shared numpy helpers (`geometry.py`: pose alignment, map-frame covariances) | imported |

The application folders do **not** import from each other (exception: `da3_vo/evaluation/datasets.py` reuses
`da3_mvs/colmap_loader.py` through `sys.path`). Shared helpers go in `common/`, imported as `common.*` after a
`sys.path` bootstrap to the repo root (see `vggt_mu/benchmark_localization.py`); keep it numpy-only. Read
`docs/repo_structure.md` for a file-by-file map and `docs/architecture.md` for how the pieces fit together.

## Setup

```bash
pip install -r requirement.txt          # opencv-python, gtsam, pytest, tritonclient[all], numpy, matplotlib
pip install open3d                      # also needed (SLAM/MVS); not listed in requirement.txt
```

A running Triton server with a model whose name contains `depthanything3` is required for anything that calls
`DepthAnything3.run(...)`. Default URL: `0.0.0.0:8001` (gRPC). `da3_mvs` needs the DA3 variant that accepts
pose inputs (`intrinsics_in`, `extrinsics_in`).

`da3_vo` uses the ONNX files in the `third_party/EasyTensorRT` submodule (git-lfs). `git submodule update --init`
then `./da3_vo/triton/run_triton_server.sh` serves every variant under its own name (`da3_small_2`, ..., `da3_base_10`);
`GRPC_PORT=...` changes the host port.

## Running

- SLAM demo: run from the repo root. It reads `data/AmsterdamMorningDrive/*.jpg` and writes
  `output/da3_map_seq_pair/` (pair pipeline, current default in `main()`) or `output/da3_map/` (chunk pipeline).
  Press `q` in the OpenCV window to quit.
- MVS: see the commands in `README.md` / `da3_mvs/README.md`.

`data/` and `output/` are git-ignored. Do not commit datasets or outputs.

## Tests

`common/` tests (numpy only; CI runs them on PRs that change `common/`):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q common/tests
```

`da3_vo` has synthetic-backend tests (no GPU, no Triton):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q da3_vo/tests
```

The pose-graph optimizer also has tests. They need `gtsam` and import the module by bare name, so run them
from the `backend/` folder:

```bash
cd da3_slam/backend && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q da3_pose_graph_optimizer_test.py
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids failures from globally installed pytest plugins (e.g. ROS `launch`
plugins). Anything touching Triton, Open3D windows, or cv2 windows has no automated test: say so when you
change it rather than claiming it is verified.

## Code conventions

- **Formatting**: `black`, line length 120, string normalization off (see `pyproject.toml`). Keep existing
  quote style.
- **Imports work two ways**. Modules use a `try: from .x import ...` / `except ImportError: from x import ...`
  pattern so a file runs both as a package member and as a script (`python da3_slam/da3_streaming.py`).
  Keep that pattern when adding imports; don't convert to one style only.
  Exception: `da3_vo` is a package with subpackages. Inside it use relative imports; its scripts
  (`da3_vo/scripts/`, `da3_vo/triton/triton_repo.py`) and the root `benchmark/` and `rdk/` scripts import `da3_vo.*`
  absolutely after a `sys.path` bootstrap, so both `python da3_vo/scripts/run_vo.py` and
  `python -m da3_vo.scripts.run_vo` work (same for `python benchmark/benchmark.py` / `python -m benchmark.benchmark`).
- **Logging**: use `get_logger(__name__)` from the local `logging_utils.py`; call `configure_logging()` only in
  `__main__` blocks. No `print`.
- **Duplicated files**: `logging_utils.py` is identical in all three folders, and each folder has its own
  `da3_client.py` (`da3_mvs` version adds pose inputs and scale alignment; `da3_slam` version is image-only and
  returns `intrinsics_list` / `extrinsics_list` instead of `*_out_list`). Change both copies only when the
  change applies to both.
- **Pose conventions** (most common source of bugs):
  - DA3 `extrinsics` outputs are **world-to-camera (w2c)**, 3x4 or 4x4. Use `as_4x4` to normalise.
  - Pipeline state stores both `pose_c2w` and `pose_w2c`; names always carry the direction suffix. Keep it so.
  - `DA3ChunkPoseGraphOptimizer` assumes c2w unless `input_pose_is_w2c=True` (the SLAM pipeline sets True).
  - Intrinsics are 3x3 `K` in pixels of the image they belong to. When resizing images, rescale `K`.
  - DA3 depth is up to scale per chunk; the pose graph estimates one scale per chunk (`s_c`, optimised as
    `log(s_c)`).
- **Threading** (`da3_slam/streaming/pipeline.py`): the main thread runs optical flow; one daemon worker runs
  DA3 + optimisation + disk writes. All shared state is guarded by `self.state_lock`. Copy arrays out under the
  lock, do heavy work outside it. Do not call Triton or GTSAM while holding the lock.
- Data records live in `da3_slam/streaming/records.py` as dataclasses. Add fields there rather than passing
  loose dicts.
- **DA3 ONNX models have a fixed frame count N** (`da3_vo/model/specs.py`). Every call must send exactly N frames;
  `DA3Backend.infer` enforces this. Add new exports to `MODEL_SPECS`.
- `da3_vo` preprocessing center-crops to the 504x280 aspect ratio (no stretch); map intrinsics back with
  `CropResize.intrinsics_to_original`.

## Making changes

- New DA3-only VO variants: subclass `DA3VOBase` (`da3_vo/vo/base.py`; example: `da3_vo/vo/sequential.py`) and implement `next_window_frame_ids`
  and `align_window`; test with the fake backend in `da3_vo/tests/test_vo.py`.
- New SLAM pipeline variants: subclass `DA3StreamingMappingPipeline` and override `_should_run_da3` /
  `_schedule_da3_on_current_window` (see `DA3SequentialPairMappingPipeline`), then add a `build_*_pipeline()`
  factory in `da3_streaming.py`.
- If you change on-disk output (`streaming/storage.py`), update `docs/data_formats.md`, and check
  `open3d_tsdf.py` and `visualizer.py`, which read those files back.
- Hard-coded demo paths (`data/...`) in `__main__` blocks are intentional demo code; don't "fix" them unless
  asked.

## Docs map

- `README.md` – project overview and quick start
- `da3_slam/README.md`, `da3_mvs/README.md`, `da3_vo/README.md` – per-application usage
- `benchmark/README.md`, `rdk/README.md` – DA3 benchmarks; RDK X5 BPU deployment
- `vggt_mu/README.md` – VGGT-μ ONNX export and VO
- `docs/README.md` – index of the docs below
- `docs/repo_structure.md` – directory and file map
- `docs/architecture.md` – system design and data flow
- `docs/data_formats.md` – coordinate conventions, Triton I/O, output files
- `docs/development.md` – environment, tests, style, known gaps
- Benchmark results live on the wiki, not in the repo: [DA3 VO Accuracy](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---DA3-VO-Accuracy), [DA3 VO Inference Time](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---DA3-VO-Inference-Time), [VGGT-μ vs DA3](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3), [VGGT-μ Localization](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Localization).
  Charts from `benchmark/plot_benchmark.py` go to the wiki's `images/`; don't commit them here.
