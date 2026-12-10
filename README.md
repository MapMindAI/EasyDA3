# EasyDeepVO

Metric visual odometry with [VGGT-μ](https://github.com/davnords/vggt-mu) exported to ONNX and run in onnxruntime,
in fixed-N windows chained by shared frames, plus a localization benchmark against known map poses.

* Docs: [docs/](docs/README.md) — [repo structure](docs/repo_structure.md), [development](docs/development.md)
* Agent guide: [AGENTS.md](AGENTS.md)
* The DepthAnything3 (DA3) code (real-time SLAM, DA3-only VO, COLMAP-posed MVS, benchmarks, RDK X5 deployment) is
  archived in release [da3-v1.0](https://github.com/MapMindAI/EasyDeepVO/releases/tag/da3-v1.0).

# Build environment

```
pip install -r requirement.txt
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

# VGGT-μ VO (ONNX)

Faster and, with a 16:9 crop, more accurate than DA3 base on our sequences
([benchmark](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3)).

```
python vggt_mu/run_vggt_mu_onnx.py --image-dir /path/to/images --frames 5 --width 256 --height 144
```

* [See detailed read me](vggt_mu/README.md)

# VGGT-μ on RK3588 (in progress)

* [vggt_rk3588/README.md](vggt_rk3588/README.md)
