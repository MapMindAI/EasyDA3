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
   - The VGGT-μ export `vggt_mu/models/vggtmu.onnx` is tracked with git-lfs (`.gitattributes`). Write other
     derived models under the git-ignored `output/`.
   - Never commit or overwrite anything under `data/` or `output/` unless the user asks: they hold
     local datasets and results, not repo content.
7. **Scope discipline.**
   - Keep a change within one application folder unless asked otherwise. Broad reshuffles ship as their own PR;
     a drive-by in files you already touch is fine.
   - No backwards-compatibility shims or feature flags for hypothetical callers. Change every call site in the
     same PR.
   - Hoist duplicated logic into a shared helper in the same PR when the lift is small and stays within the files
     you touch plus one new helper file.
8. **Prefer the simplest design that solves the concrete problem.** No abstraction layers, knobs, extension
   points or pluggable backends "in case we need them later". Drop the "this also lets us…" bullet from designs
   and reviews.
9. **Name things fully; avoid abbreviations** in modules, directories, classes, functions, fields and variables.
   Keep only standard short forms (`src`, `docs`, `id`, unit suffixes like `_ms`, `json`, `url`) and established
   domain terms (`c2w` / `w2c`, `K`, `ATE`, `RPE`, `onnx`). When in doubt, spell it out.

## What this repo is

EasyDeepVO is metric visual odometry with VGGT-μ exported to ONNX and run in onnxruntime. It contains no training
code; the pose solver comes from the [vggt-mu](https://github.com/davnords/vggt-mu) package on `PYTHONPATH`.
The earlier DepthAnything3 (DA3) code (`da3_slam/`, `da3_mvs/`, `da3_vo/`, `benchmark/`, `rdk/`) is archived in
release [da3-v1.0](https://github.com/MapMindAI/EasyDeepVO/releases/tag/da3-v1.0); don't re-add it here.

| Folder | What it does | Entry point |
| --- | --- | --- |
| `vggt_mu/` | Metric VO with VGGT-μ: windows of N frames in onnxruntime, vggt-mu's pose solver; localization benchmark; ONNX export | `python vggt_mu/run_vggt_mu_onnx.py ...` |
| `vggt_rk3588/` | VGGT-μ on the RK3588 NPU: static ONNX, RKNN conversion, on-board benchmark (in progress) | `python vggt_rk3588/benchmark_npu.py ...` (on the board) |
| `common/` | Shared helpers: `geometry.py` (pose alignment, map-frame covariances), `logging_utils.py` | imported |

Shared helpers go in `common/`, imported as `common.*` after a `sys.path` bootstrap to the repo root (see
`vggt_mu/benchmark_localization.py`); keep it to numpy and the standard library. Read `docs/repo_structure.md` for a file-by-file map.

## Setup

```bash
pip install -r requirement.txt
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

## Running

Run scripts from the repo root; see `vggt_mu/README.md`. `data/` and `output/` are git-ignored. Do not commit
datasets or outputs.

## Tests

`common/` tests (numpy only; CI runs them on PRs that change `common/`):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q common/tests
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids failures from globally installed pytest plugins (e.g. ROS `launch`
plugins). `vggt_mu/` has no automated tests: say so when you change it rather than claiming it is verified.

## Code conventions

- **Formatting**: `black`, line length 120, string normalization off (see `pyproject.toml`). Keep existing
  quote style.
- **Imports work two ways**. Modules use a `try: from .x import ...` / `except ImportError: from x import ...`
  pattern so a file runs both as a package member and as a script. Keep that pattern when adding imports.
- **Logging**: use `get_logger(__name__)` from `common.logging_utils`; call `configure_logging()` only in
  `__main__` blocks. No `print`.
- **Pose conventions**: pose names always carry the direction suffix (`_c2w`, `_w2c`). Intrinsics are 3x3 `K` in
  pixels of the image they belong to; when cropping or resizing images, map `K` accordingly.
- The VGGT-μ ONNX takes `images` (1, N, 3, H, W) in [0, 1] with H and W multiples of 16; keep windows to about
  32 frames (attention memory is quadratic in N x tokens per frame).

## Docs map

- `README.md` – project overview and quick start
- `vggt_mu/README.md` – VGGT-μ ONNX export, VO and localization benchmark
- `docs/README.md` – index of the docs below
- `docs/repo_structure.md` – directory and file map
- `docs/development.md` – environment, tests, style, known gaps
- Benchmark results live on the wiki, not in the repo: [VGGT-μ vs DA3](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3), [VGGT-μ Localization](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Localization).
  Charts go to the wiki's `images/`; don't commit them here.
