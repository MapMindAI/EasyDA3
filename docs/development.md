# Development

## Environment

```bash
pip install -r requirement.txt   # numpy, scipy, opencv-python, matplotlib, onnxruntime, torch, pytest
pip install onnxruntime-gpu      # optional, instead of onnxruntime
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

`vggt_mu/models/vggtmu.onnx` is stored with git-lfs: run `git lfs pull` if it is a pointer file.

## Test data

Put datasets under `data/` (git-ignored). The localization benchmark reads `--data-root` (default `../data`).

## Running

Run scripts from the repo root, e.g. `python vggt_mu/run_vggt_mu_onnx.py ...`. Imports fall back to
script-relative imports, so the script's folder must be the one on `sys.path`, which `python path/to/script.py` does.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q common/tests   # from repo root, numpy only; CI runs it on PRs
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids crashes from unrelated globally installed pytest plugins (for example
ROS `launch_testing`). `vggt_mu/` has no automated tests: check it by running the scripts.

## Style

- `black` with `line-length = 120`, `skip-string-normalization = true` (`pyproject.toml`).
- Logging through `common.logging_utils.get_logger(__name__)`; `configure_logging()` only in `__main__`.
- Keep the `try: relative import / except ImportError: absolute import` pattern so files run as scripts and as
  package modules.
- Name pose variables with their direction (`_c2w`, `_w2c`).

## Known gaps

- No packaging (`setup.py` / `[project]` table); modules are run as scripts.
- vggt-mu is not pip-installable here; it goes on `PYTHONPATH`.
