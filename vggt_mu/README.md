# vggt_mu

Metric visual odometry with [VGGT-μ](https://github.com/davnords/vggt-mu) (120M parameters, pose-only) exported to
ONNX and run in onnxruntime. Benchmark against DA3: [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3).

| File | What it does |
| --- | --- |
| `run_vggt_mu_onnx.py` | Runs a folder of images through the model in windows of N frames sharing one frame; writes a TUM trajectory in metres and per-frame intrinsics |
| `benchmark_localization.py` | Localizes query frames from their retrieved map frames (known poses) and scores them against ground truth and the EdgeMap localizer |
| `analyze_localization_uncertainty.py` | Checks the confidence and covariance of the benchmark's query poses against the ground-truth error: confidence vs error, chi-squared coverage, whitened-error plots |
| `export_onnx.py` | Exports the VGGT-μ network with a dynamic frame count and image size and optional known poses and focal lengths, and checks it against PyTorch at several shapes |
| `models/vggtmu.onnx` | The export (461 MiB, git-lfs) |

The ONNX graph is the network only (encoder, looped trunk, heads, fp32) and takes `images` (1, N, 3, H, W) in
[0, 1], with H and W multiples of 16. The pose solver stays in Python and comes from the `vggtmu` package, so
running needs onnxruntime, torch, scipy and vggt-mu:

```bash
pip install onnxruntime-gpu  # or onnxruntime
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

## Run

```bash
python vggt_mu/run_vggt_mu_onnx.py --image-dir /path/to/images --output-dir output/vggt_mu
```

Images are center-cropped to `--width` x `--height` (default 256x144, the most accurate windowed setup in the
benchmark; 256x256 uses the full frame of square images) and run in windows of `--frames` (default 5). `--step`,
`--max-frames` and `--providers` select frames and onnxruntime providers.

Keep windows to about 32 frames or fewer: the exported global attention has no fused kernel, so its memory is
quadratic in N x tokens per frame.

## Localization benchmark

```bash
python vggt_mu/benchmark_localization.py --data-root ../data  # -> output/vggt_mu_localization/
```

Each query runs with the map frames retrieved for it (N varies per query); the module docstring has the method.
`--conditioning` sets what the model gets besides the images:
- `none` (default): nothing. The map poses then place the query in the world, at the scale fitted to the map
  frames (the model's own metric scale was 1.5x off indoors).
- `focals`, `poses` or `poses+focals`: the metric map poses and/or the focal lengths of all images, as in vggt-mu's
  localization protocol. With poses the model returns the query pose in the map frame. The query's pose is never
  given.

Methods: VGGT-μ (`vggt_mu`), the EdgeMap localizer, and the top-ranked map frame's pose (`top1`).
Images are center-cropped to `--width` x `--height` (default 144x256, the 256x144 crop turned to portrait; 224x256
was more accurate on 544x640 frames, and 272x320 keeps them whole). Writes:
- a CSV per pair, with the errors and the VGGT-μ query pose of each query;
- `<pair>/<query frame>.json`, the network outputs for fusion, in the map frame and metres:
  - the poses and focal lengths given and predicted;
  - per pair of images, the relative pose with its confidence and 6x6 covariance;
  - the query pose with a 6x6 covariance fused from the map-to-query edges (it treats them as independent, so it
    is too small: about 2.3x in sigma on the 224x256 run);
- `summary.md` / `summary.json`: recall at 0.25 m / 2°, 0.5 m / 5° and 1 m / 10° and median errors, per pair, per
  pair on the frames the localizer got right, and overall. Results: [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Localization).

To check how well the query pose's confidence and covariance predict its error (Spearman correlations, chi-squared
coverage, and the error whitened by the covariance, so a calibrated one puts the ground truth inside the unit circle
39% of the time):

```bash
python vggt_mu/analyze_localization_uncertainty.py output/vggt_mu_localization  # -> output/vggt_mu_localization_uncertainty/
```

## Export

```bash
python vggt_mu/export_onnx.py  # -> vggt_mu/models/vggtmu.onnx
```

The ONNX inputs are the images and vggt-mu's optional conditioning on known poses and focal lengths, as tensors:
all zeros means none (`conditioning_inputs` in `run_vggt_mu_onnx.py`).
The export check feeds random images, which amplify fp32 rounding: expect differences up to about 1e-2 of an
output's range there, against about 1e-6 on real images.

## ONNX vs PyTorch

Same poses as the PyTorch model (ATE equal to 3 decimals), 2-13% faster on GPU and up to 1.5x on CPU:
[wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3#onnx-vs-pytorch).

## License

VGGT-μ is MIT (Copyright (c) 2026 David Nordström). Its DINOv3 encoder weights, included in the ONNX file, are
under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
