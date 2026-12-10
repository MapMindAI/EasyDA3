# Repository structure

```
EasyDeepVO/
├── README.md                  Project overview and quick start
├── AGENTS.md                  Guidance for coding agents (CLAUDE.md points here)
├── LICENSE
├── pyproject.toml             black config (line length 120)
├── requirement.txt            pip dependencies (vggt-mu itself goes on PYTHONPATH)
├── docs/                      This documentation
│
├── vggt_mu/                   Metric VO with VGGT-μ in onnxruntime (needs the vggtmu package for its solver)
│   ├── README.md
│   ├── run_vggt_mu_onnx.py    CLI: image folder -> windows of N frames -> TUM trajectory + intrinsics.json
│   ├── export_onnx.py         CLI: VGGT-μ network -> ONNX with dynamic frames and size, checked against PyTorch
│   ├── benchmark_localization.py  CLI: query + retrieved map frames -> query pose, vs ground truth
│   ├── analyze_localization_uncertainty.py  CLI: benchmark JSON -> query confidence / covariance vs error, plots
│   └── models/vggtmu.onnx     The export (git-lfs)
│
├── vggt_rk3588/               VGGT-μ on the RK3588 NPU (in progress)
│   ├── README.md              Usage and progress log
│   ├── export_static_onnx.py  CLI: VGGT-μ -> ONNX at one fixed (N, H, W), no control flow
│   ├── convert_rknn.py        CLI (host, rknn-toolkit2): static ONNX -> fp16 RKNN
│   ├── make_reference.py      CLI: one window of real frames + onnxruntime outputs -> npz
│   ├── benchmark_npu.py       CLI (board, rknn-toolkit-lite2): NPU time and error vs the reference
│   └── compare_poses.py       CLI: solved poses from the NPU outputs vs the reference
│
└── common/                    Shared helpers, imported as common.* (repo root on sys.path)
    ├── geometry.py            Rotation projection, similarity alignment to the map, map-frame covariances
    ├── logging_utils.py       Coloured logging helpers
    └── tests/test_geometry.py pytest suite (CI: .github/workflows/common-tests.yml)
```

## Ignored / generated paths

From `.gitignore`: `data/`, `output/` (every script's results, e.g. `output/vggt_mu/`,
`output/vggt_mu_localization/`), `log.txt`, `__pycache__`, `.code*`.
