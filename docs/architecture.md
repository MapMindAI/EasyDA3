# Architecture

## System overview

```mermaid
flowchart LR
    subgraph EasyTensorRT["EasyTensorRT (separate repo)"]
        T[Triton server<br/>DA3 TensorRT plan]
    end
    subgraph EasyDeepVO
        S[da3_slam<br/>streaming VO / mapping]
        M[da3_mvs<br/>COLMAP-posed depth]
    end
    S -- gRPC images --> T
    M -- gRPC images + K + E --> T
    T -- depth, depth_conf,<br/>intrinsics, extrinsics --> S
    T -- depth, depth_conf,<br/>intrinsics, extrinsics --> M
```

Both applications talk to the same Triton server on `0.0.0.0:8001`. Each request sends one batch of N images
(`[1, N, 3, 280, 504]`, RGB in `[0, 1]`) and gets back per-image depth, confidence, intrinsics and w2c
extrinsics. See [data_formats.md](data_formats.md) for tensor details.

## DA3 SLAM (`da3_slam/`)

**Idea:** optical flow is the fast real-time frontend; DA3 is a delayed local-geometry backend. DA3 chunks give
relative poses and depth that are only consistent up to a scale per chunk. A pose graph stitches chunks
together through shared keyframes and estimates those scales.

### Per-frame flow

```mermaid
sequenceDiagram
    participant Main as Main thread (process_image)
    participant Flow as OpticalFlowKeyframeProcessor
    participant Q as backend_job_queue
    participant W as DA3BackendWorker thread
    participant T as Triton
    participant G as DA3ChunkPoseGraphOptimizer

    Main->>Flow: process(image)
    Flow-->>Main: OpticalFlowResult (tracks, is_keyframe)
    Main->>Main: collect finished backend results
    Main->>Main: PnP pose from tracks + reference keyframe depth
    alt is_keyframe
        Main->>Main: add KeyframeRecord, attach PnP pose,<br/>project depth from reference keyframe
        opt _should_run_da3()
            Main->>Q: DA3BackendJob (put_nowait, skipped if full)
        end
    end
    W->>Q: get job
    W->>T: run(images)
    T-->>W: depth / conf / K / w2c
    W->>G: optimize last N chunks
    G-->>W: poses (first-image frame) + chunk scales
    W->>W: update keyframes, save files, manifest.json
    W-->>Main: DA3BackendResult (via result queue)
```

### Stages

1. **Optical-flow frontend** (`optical_frontend.py`). Tracks sparse LK features from the current reference
   keyframe. A frame becomes a keyframe when median pixel motion or radial scale change exceeds the preset
   threshold, or when too few tracks survive. `OpticalFlowResult.tracks` is `(N, 4)`: `x_kf, y_kf, x_cur, y_cur`.
2. **Frontend pose** (`pipeline._estimate_pose_from_flow`). If the reference keyframe has depth, intrinsics and
   a pose, the tracks are lifted to 3D with that depth (scaled by the keyframe's chunk scale) and the current
   pose is solved with PnP + RANSAC (`streaming/utils.estimate_pose_c2w_cur`). If the reference keyframe has a
   pose but no DA3 depth yet, depth is first projected from the latest earlier keyframe that has it.
3. **Scheduling DA3.** Two policies:
   - `DA3StreamingMappingPipeline` (chunk mode): sliding window of `window_size` keyframes (10 in the demo);
     a job is sent once the window is full and `da3_stride_new_keyframes` (5 in the demo) new keyframes have
     arrived. Job queue size is 1; if busy, scheduling is retried on the next keyframe.
   - `DA3SequentialPairMappingPipeline` (pair mode): every new keyframe sends a 2-image job `[k-1, k]`.
     Queue size `backend_queue_size` (4 in the demo); jobs are dropped with a warning when full.
4. **DA3 backend** (`pipeline._run_da3_job`). Runs Triton, builds a `DA3ChunkRecord`, and writes each
   keyframe's depth, confidence, intrinsics and local w2c from that chunk (latest chunk wins).
5. **Pose graph** (`pipeline._optimize_latest_chunks` → `backend/da3_pose_graph_optimizer.py`). Optimises the
   last `optimizer_num_chunks` chunks:
   - variables: a global pose `X_i` per keyframe and a log-scale `l_c` per chunk;
   - factors: scaled relative-pose factors between consecutive images inside each chunk, a soft prior pulling
     every chunk scale toward 1 (weight 10), and a hard identity prior on the first image;
   - the result is in the frame of the oldest optimised keyframe, then mapped to world with that keyframe's
     previously optimised pose (`local2world`).
6. **Persistence and display.** The worker saves updated keyframes and `manifest.json`
   (`streaming/storage.py`). `Open3DTrajectoryVisualizer` polls `pipeline.get_trajectory_snapshot()` on its own
   thread and builds per-chunk TSDF meshes from the saved keyframe files.

### Shutdown

`pipeline.close(wait, drain)`: `drain=True` waits for queued jobs to finish (`queue.join()`), then the stop event
is set and `wait=True` joins the worker. The demo drains on normal end and skips draining when you press `q`.

## DA3 VO (`da3_vo/`)

DA3 is the only estimator. The ONNX exports take a fixed number of frames N (2, 5 or 10), so the VO is built
around windows of exactly N consecutive frames.

```mermaid
flowchart LR
    A[image] --> B[center-crop + resize<br/>504x280 tensor]
    B --> C{N frames since<br/>window start?}
    C -- no --> A
    C -- yes --> D[DA3Backend.infer<br/>N frames]
    D --> E[align_window<br/>scale: depth ratio on shared frames<br/>rigid: newest shared frame pose]
    E --> F[pose new frames<br/>keep latest depth for next overlap]
    F --> A
```

- `DA3VOBase` owns frames, preprocessing, backend calls, pose/depth storage and input-tensor release. Subclasses
  pick the window (`next_window_frame_ids`) and the alignment (`align_window`).
- `SequentialDA3VO`: windows `[k*stride, k*stride + N)` with `stride = N - overlap`. The first window defines
  the world (first frame = identity) and the scale. Each later window gets
  `scale = median(depth_world / depth_window)` over confident pixels of the shared frames, and
  `world_from_window = pose_c2w(anchor) @ inv(scaled local_c2w(anchor))`. Frames keep the pose from the first
  window that posed them. `finish()` runs a final window ending at the newest frame.
- Backends: `TritonDA3Backend` (one Triton model per variant, loaded/unloaded on demand) or
  `OnnxRuntimeDA3Backend` (in-process).
- `benchmark/benchmark.py` (repo root) runs every variant over COLMAP sequences and reports latency, in-window pose error (model
  quality, scale-free) and chained-trajectory ATE/RPE.

## DA3 MVS (`da3_mvs/`)

```mermaid
flowchart LR
    C[COLMAP sparse model] --> L[load_sparse_model]
    L --> G[covisibility graph<br/>min_shared_points]
    G --> CH[chunk_images_from_graph<br/>chunk_size, min_distance, min_rot]
    CH --> P[get_chunk_payload<br/>K, w2c per image]
    P --> F[extrinsics_to_first_camera_frame<br/>E0 = I]
    F --> D[DepthAnything3.run<br/>image + intrinsics_in + extrinsics_in]
    D --> S[scale align DA3 poses to input poses<br/>rescale depth]
    S --> O[depth/*.npy, depth_conf/*.npy,<br/>depth_pair_viz/*.png]
    O --> TS[fuse_rgbd_tsdf.py<br/>COLMAP poses + depth, conf filter]
    TS --> MESH[mesh.ply]
```

- Chunking groups covisible images and skips views that moved less than `max(min_distance, dynamic threshold)`
  or rotated less than `min_rot` degrees. The dynamic threshold comes from the spread of camera centres
  (`estimate_dynamic_min_distance`).
- Chunks smaller than `--chunk-size` are skipped with a warning.
- Depth is in COLMAP scene units because DA3 output poses are scale-aligned to the input poses.
- TSDF fusion drops pixels with confidence below `--conf-threshold`.
