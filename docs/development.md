# Development

## Environment

```bash
pip install -r requirement.txt   # opencv-python, gtsam, pytest, tritonclient[all], numpy, matplotlib
pip install open3d               # used by SLAM/MVS but not listed in requirement.txt
```

Submodule (DA3 ONNX models for `da3_vo`, stored with git-lfs):

```bash
git submodule update --init third_party/EasyTensorRT
```

The DA3 model is served by Triton from [EasyTensorRT](https://github.com/MapMindAI/EasyTensorRT):

```bash
./run_server_trt.sh   # in the EasyTensorRT checkout; pulls the Docker image and builds the TensorRT plan
```

- `da3_slam` works with the image-only DA3 model (branch `ly_da3_pair` is referenced in `da3_slam/README.md`).
- `da3_mvs` needs the pose-input model (EasyTensorRT PR #6).
- `da3_vo` serves all variants from the submodule with `./da3_vo/triton/run_triton_server.sh` (`GRPC_PORT` sets the
  host port; use another port if 8001 is taken on your machine).

## Test data

Put datasets under `data/` (git-ignored):

- SLAM demo: `data/AmsterdamMorningDrive/*.jpg` (link in `da3_slam/README.md`).
- MVS: a COLMAP session with `sparse/0` and `images/` (link in `README.md`).

## Running

Run scripts from the repo root, e.g. `python da3_slam/da3_streaming.py`. Imports fall back to script-relative
imports, so the script's folder must be the one on `sys.path`, which `python path/to/script.py` does.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q common/tests   # from repo root, numpy only; CI runs it on PRs
```

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q da3_vo/tests   # from repo root, no GPU needed
```

```bash
cd da3_slam/backend
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q da3_pose_graph_optimizer_test.py
```

The test file imports `da3_pose_graph_optimizer` by bare name, so run it from `da3_slam/backend/`.
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids crashes from unrelated globally installed pytest plugins (for example
ROS `launch_testing`).

What is covered: single-chunk recovery, scale recovery across two overlapping chunks, pose priors, numpy 4x4
inputs, random initial poses. Everything else (Triton client, optical flow, pipeline threading, Open3D) is checked
by running the demos by hand.

## Style

- `black` with `line-length = 120`, `skip-string-normalization = true` (`pyproject.toml`).
- Logging through `logging_utils.get_logger(__name__)`; `configure_logging()` only in `__main__`.
- Keep the `try: relative import / except ImportError: absolute import` pattern so files run as scripts and as
  package modules.
- Name pose variables with their direction (`_c2w`, `_w2c`).

## Known gaps

- `requirement.txt` does not list `open3d` (or `onnxruntime`, only needed for `da3_vo --backend onnxruntime`).
- No packaging (`setup.py` / `[project]` table); modules are run as scripts.
- Triton URL, dataset glob and pipeline parameters in `da3_slam/da3_streaming.py` are hard-coded.
- `logging_utils.py` and parts of `da3_client.py` are duplicated between `da3_slam/` and `da3_mvs/`.
- The README's "DA3 stereo depth" section is a placeholder.
