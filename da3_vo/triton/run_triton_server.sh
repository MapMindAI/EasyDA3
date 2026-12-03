#!/usr/bin/env bash
# Serve all DA3 ONNX variants from third_party/EasyTensorRT with Triton (ONNX Runtime backend).
#
# Models are not loaded at start (explicit model control); clients load/unload the variant they use
# (TritonDA3Backend(manage_model=True)), so only one DA3 model sits in GPU memory at a time.
#
#   GRPC_PORT=8101 ./da3_vo/triton/run_triton_server.sh          # host port, default 8001
#   EXTRA_ARGS="--load-model=da3_base_5" ./da3_vo/triton/run_triton_server.sh
set -e

REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GRPC_PORT=${GRPC_PORT:-8001}
TRITON_IMAGE=${TRITON_IMAGE:-ghcr.io/mapmindai/tritonserver_amd64:latest}
GPU_ARGS=${GPU_ARGS:---gpus all}

python3 "${REPO_ROOT}/da3_vo/triton/triton_repo.py" --output "${REPO_ROOT}/da3_vo/triton/model_repository" ${REPO_ARGS}

docker run ${GPU_ARGS} --rm --name da3_vo_triton \
  -p "${GRPC_PORT}:8001" \
  -v "${REPO_ROOT}:/repo" \
  "${TRITON_IMAGE}" \
  tritonserver \
    --model-repository=/repo/da3_vo/triton/model_repository \
    --model-control-mode=explicit \
    ${EXTRA_ARGS}
