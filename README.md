# EasyDeepVO

Python clients for deep visual odometry models: a real-time DA3 SLAM pipeline, a DA3-only VO, an offline COLMAP-posed DA3 MVS pipeline (DA3 served by Triton or onnxruntime), and a metric VO with VGGT-μ in onnxruntime.

* Docs: [docs/](docs/README.md) — [repo structure](docs/repo_structure.md), [architecture](docs/architecture.md), [data formats](docs/data_formats.md), [development](docs/development.md)
* Agent guide: [AGENTS.md](AGENTS.md)

# Build environment

```
pip install -r requirement.txt
```

# Run DA3 triton server

Download https://github.com/MapMindAI/EasyTensorRT, and run the server with :

```
./run_server_trt.sh
```

Docker image will be downloaded, onnx model will be transformed to triton plan file.

# DA3 VO

visual odometry using depthanything 3
* optical flow to get keyframes.
* run DA3 for all key frames if new keyframes (half DA3 input images size) added.
* [See detailed read me](da3_slam/README.md)

**Use optical-flow VO as the real-time frontend, and use DA3 as a delayed local-geometry backend.**
DA3 should generate high-quality depth/pose constraints per chunk; pose graph optimization will integrate those constraints globally.

DA3 is suitable for this because it predicts spatially consistent geometry from arbitrary visual inputs, with or without known camera poses, and the official DA3-Streaming code is explicitly designed for long videos through chunk streaming under limited GPU memory.

```mermaid
flowchart LR
    A[Video frames] --> B[Optical flow tracking]
    B --> C{Enough pixel motion?}
    C -- no --> B
    C -- yes --> D[Add keyframe]

    D --> E{Enough new keyframes?}
    E -- no --> B
    E -- yes --> F[Run DA3 on <br/>10-keyframe chunk]
    F --> H[Align new chunk to previous chunk<br/>using overlap keyframes]
    H --> I[Add relative pose / Sim3 edges<br>Pose graph optimization]
    I --> L[Update global keyframe poses<br>Fuse / update map]
```

![da3 slam](assets/da3_slam.gif)

https://github.com/user-attachments/assets/f1f491ab-0dff-4e5b-be26-8ef0510b5a17

# DA3 VO (DA3 only)

Visual odometry with only the DA3 model: sequential images go through a fixed-N DA3 ONNX model
(from the [EasyTensorRT](https://github.com/MapMindAI/EasyTensorRT) submodule) in sliding windows, chained by
shared frames. No optical flow, no pose graph. Benchmarks of all DA3 variants are in `benchmark/`.

```
git submodule update --init third_party/EasyTensorRT
GRPC_PORT=8001 ./da3_vo/triton/run_triton_server.sh
python da3_vo/scripts/run_vo.py --model da3_base_5 --triton-url localhost:8001 --image-dir /path/to/images
```

* RDK X5 BPU deployment (work in progress): [rdk/README.md](rdk/README.md)
* [See detailed read me](da3_vo/README.md), benchmark results on the wiki: [accuracy](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---DA3-VO-Accuracy), [inference time](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---DA3-VO-Inference-Time)

# VGGT-μ VO (ONNX)

Metric visual odometry with [VGGT-μ](https://github.com/davnords/vggt-mu) exported to ONNX and run in onnxruntime,
in fixed-N windows like the DA3-only VO. Faster and, with a 16:9 crop, more accurate than DA3 base on our sequences
([benchmark](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3)).

```
python vggt_mu/run_vggt_mu_onnx.py --image-dir /path/to/images --frames 5 --width 256 --height 144
```

* [See detailed read me](vggt_mu/README.md)

# VGGT-μ VO (ONNX)

Metric visual odometry with [VGGT-μ](https://github.com/davnords/vggt-mu) exported to ONNX and run in onnxruntime,
in fixed-N windows like the DA3-only VO. Faster and, with a 16:9 crop, more accurate than DA3 base on our sequences
([benchmark](https://github.com/MapMindAI/EasyDA3/wiki/Benchmark---VGGT-mu-vs-DA3)).

```
python vggt_mu/run_vggt_mu_onnx.py --image-dir /path/to/images --frames 5 --width 256 --height 144
```

* [See detailed read me](vggt_mu/README.md)

# DA3 MVS

This project runs DepthAnything3 on multi-view image sets by using a COLMAP sparse reconstruction to get camera intrinsics and extrinsics, sending image chunks to a Triton inference server, and saving predicted depth maps, confidence maps, and visualizations. It can also fuse the predicted RGB-D results into a 3D mesh using Open3D TSDF. The main script is da3_client.py, which loads COLMAP data, chunks related views, prepares poses and resized camera parameters, runs Triton inference, rescales outputs, and writes results; optional mesh generation is done with fuse_rgbd_tsdf.py.

* The test colmap model and result is uploaded into [google drive colmap test dataset](https://drive.google.com/file/d/1Rnii_aOKjACx39L7C8yBzM7uvx6-MbQB/view?usp=drive_link)
* Use the DA3 model with poses input https://github.com/MapMindAI/EasyTensorRT/pull/6
* [See detailed read me](da3_mvs/README.md)

```
SESSION_FOLDER=../EasyGaussianSplatting/data/gopro_test

python da3_mvs/da3_client.py \
--triton-url 0.0.0.0:8001 \
--colmap-model-dir ${SESSION_FOLDER}/sparse/0 \
--image-dir ${SESSION_FOLDER}/images \
--output-dir ${SESSION_FOLDER}/da3 \
--chunk-size 10 \
--min-shared-points 20

python da3_mvs/fuse_rgbd_tsdf.py \
--colmap-model-dir ${SESSION_FOLDER}/sparse/0 \
--image-dir ${SESSION_FOLDER}/images \
--depth-dir ${SESSION_FOLDER}/da3/depth \
--conf-dir ${SESSION_FOLDER}/da3/depth_conf \
--output-mesh ${SESSION_FOLDER}/da3/mesh.ply \
--conf-threshold 2.0
```

![da3 mvs tsdf](assets/da3_mvs_tsdf_mesh.jpg)


# DA3 stereo depth
