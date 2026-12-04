"""Inference backends for the fixed-frame-count DA3 ONNX models.

- OnnxRuntimeDA3Backend: runs the ONNX file in-process with onnxruntime (CPU or CUDA provider).
- TritonDA3Backend: calls a Triton server that serves the same ONNX files (see triton/run_triton_server.sh).
- RdkBpuDA3Backend: runs the model compiled for the RDK X5 BPU (see rdk/).

All return a DA3Prediction at model resolution.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from ..logging_utils import get_logger
from .specs import DEFAULT_ONNX_DIR, DA3ModelSpec


logger = get_logger(__name__)

OUTPUT_NAMES = ("depth", "depth_conf", "intrinsics", "extrinsics")


@dataclass
class DA3Prediction:
    depth: np.ndarray  # (N, H, W) float32, window-local scale
    depth_conf: np.ndarray  # (N, H, W) float32
    intrinsics: np.ndarray  # (N, 3, 3) at model resolution
    extrinsics_w2c: np.ndarray  # (N, 4, 4) world-to-camera in the window frame
    latency_ms: float

    @property
    def num_frames(self) -> int:
        return int(self.depth.shape[0])


def _as_4x4_batch(ext: np.ndarray) -> np.ndarray:
    ext = np.asarray(ext, dtype=np.float64)
    if ext.shape[-2:] == (4, 4):
        return ext
    if ext.shape[-2:] != (3, 4):
        raise ValueError(f"Unexpected extrinsics shape: {ext.shape}")
    out = np.tile(np.eye(4), (ext.shape[0], 1, 1))
    out[:, :3, :4] = ext
    return out


class DA3Backend(ABC):
    def __init__(self, spec: DA3ModelSpec):
        self.spec = spec

    @property
    def num_frames(self) -> int:
        return self.spec.num_frames

    @abstractmethod
    def _infer_raw(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Run the model on x [1, N, 3, H, W] and return the raw outputs keyed by OUTPUT_NAMES."""

    def infer(self, frames: Sequence[np.ndarray]) -> DA3Prediction:
        """Run DA3 on exactly `num_frames` preprocessed (3, H, W) tensors."""

        if len(frames) != self.num_frames:
            raise ValueError(f"{self.spec.name} needs {self.num_frames} frames, got {len(frames)}")

        x = np.stack(frames, axis=0)[None].astype(np.float32, copy=False)
        expected = (1, self.num_frames, 3, self.spec.input_height, self.spec.input_width)
        if x.shape != expected:
            raise ValueError(f"Input shape {x.shape} does not match model input {expected}")

        start = time.perf_counter()
        raw = self._infer_raw(x)
        latency_ms = (time.perf_counter() - start) * 1000.0

        return DA3Prediction(
            depth=np.asarray(raw["depth"][0], dtype=np.float32),
            depth_conf=np.asarray(raw["depth_conf"][0], dtype=np.float32),
            intrinsics=np.asarray(raw["intrinsics"][0], dtype=np.float64),
            extrinsics_w2c=_as_4x4_batch(raw["extrinsics"][0]),
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class OnnxRuntimeDA3Backend(DA3Backend):
    def __init__(
        self,
        spec: DA3ModelSpec,
        onnx_dir: str | Path = DEFAULT_ONNX_DIR,
        providers: Optional[Sequence[str]] = None,
        intra_op_num_threads: int = 0,
    ):
        super().__init__(spec)
        import onnxruntime as ort

        path = spec.onnx_path(onnx_dir)
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError(
                f"ONNX model not found or is an LFS pointer: {path}. "
                "Run `git submodule update --init` and `git lfs pull` in third_party/EasyTensorRT."
            )

        if providers is None:
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]

        options = ort.SessionOptions()
        options.log_severity_level = 3  # hide constant-folding warnings
        if intra_op_num_threads > 0:
            options.intra_op_num_threads = intra_op_num_threads

        self.session = ort.InferenceSession(str(path), sess_options=options, providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        logger.info("Loaded %s with onnxruntime providers %s", path.name, self.session.get_providers())

    def _infer_raw(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        outputs = self.session.run(list(OUTPUT_NAMES), {self.input_name: x})
        return dict(zip(OUTPUT_NAMES, outputs))


class TritonDA3Backend(DA3Backend):
    """Triton client for one DA3 variant.

    The server is expected to serve each variant under its own model name (e.g. `da3_base_5`), as set up by
    `da3_vo/triton/run_triton_server.sh`. With `manage_model=True` the client loads the model on start and unloads it on
    close; this needs the server to run with `--model-control-mode=explicit`.
    """

    def __init__(
        self,
        spec: DA3ModelSpec,
        triton_url: str = "localhost:8001",
        model_name: Optional[str] = None,
        model_version: str = "",
        manage_model: bool = False,
        timeout_s: Optional[float] = None,
    ):
        super().__init__(spec)
        import tritonclient.grpc as grpcclient

        self._grpc = grpcclient
        self.client = grpcclient.InferenceServerClient(url=triton_url, verbose=False)
        self.model_name = model_name or spec.triton_model_name
        self.model_version = model_version
        self.manage_model = manage_model
        self.timeout_s = timeout_s

        if manage_model:
            logger.info("Loading Triton model %s", self.model_name)
            self.client.load_model(self.model_name)

        if not self.client.is_model_ready(self.model_name, self.model_version):
            raise RuntimeError(f"Triton model {self.model_name} is not ready at {triton_url}")

        self.outputs = [grpcclient.InferRequestedOutput(name) for name in OUTPUT_NAMES]
        logger.info("Using Triton model %s at %s", self.model_name, triton_url)

    def _infer_raw(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        inp = self._grpc.InferInput("image", list(x.shape), "FP32")
        inp.set_data_from_numpy(x)
        response = self.client.infer(
            model_name=self.model_name,
            model_version=self.model_version,
            inputs=[inp],
            outputs=self.outputs,
            client_timeout=self.timeout_s,
        )
        return {name: response.as_numpy(name) for name in OUTPUT_NAMES}

    def close(self) -> None:
        if self.manage_model:
            try:
                self.client.unload_model(self.model_name)
                logger.info("Unloaded Triton model %s", self.model_name)
            except Exception as exc:  # unloading is best effort
                logger.warning("Failed to unload %s: %s", self.model_name, exc)


class RdkBpuDA3Backend(DA3Backend):
    """Runs a DA3 model compiled for the D-Robotics RDK X5 BPU (`.bin` from `hb_mapper makertbin`).

    Only works on the board. Calls libdnn through `libbpu_infer.so` (build it from `rdk/bpu_infer.c` into
    `bpu_dir`); hobot_dnn's pyeasy_dnn corrupts float32 inputs. The compiled model takes the N frames stacked on the
    channel axis, [1, 3N, H, W] float32 (see `rdk/`), and returns the same four outputs as the ONNX model.
    """

    def __init__(self, spec: DA3ModelSpec, bpu_dir: str | Path):
        super().__init__(spec)
        import ctypes

        path = spec.bpu_path(bpu_dir)
        if not path.is_file():
            raise FileNotFoundError(f"BPU model not found: {path}")
        library_path = Path(bpu_dir).resolve() / "libbpu_infer.so"
        if not library_path.is_file():
            raise FileNotFoundError(
                f"{library_path} not found: gcc -O2 -shared -fPIC rdk/bpu_infer.c -o {library_path} -ldnn"
            )
        self.library = ctypes.CDLL(str(library_path))
        handle, index, pointer = ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
        self.library.bpu_load.restype = handle
        self.library.bpu_input_count.argtypes = [handle]
        self.library.bpu_output_count.argtypes = [handle]
        self.library.bpu_output_name.argtypes = [handle, index]
        self.library.bpu_output_name.restype = ctypes.c_char_p
        self.library.bpu_input_shape.argtypes = [handle, index, pointer]
        self.library.bpu_output_shape.argtypes = [handle, index, pointer]
        self.library.bpu_infer.argtypes = [handle, pointer, pointer]
        self.library.bpu_release.argtypes = [handle]
        self.model = self.library.bpu_load(str(path).encode())
        if not self.model:
            raise RuntimeError(f"libdnn could not load {path} (only float32 input/output models are supported)")

        def shape(function, index):
            dims = (ctypes.c_int * 8)()
            return tuple(dims[: function(self.model, index, dims)])

        if self.library.bpu_input_count(self.model) != 1:
            raise ValueError(f"{path.name} must have one input")
        self.input_shape = shape(self.library.bpu_input_shape, 0)
        expected = (1, 3 * spec.num_frames, spec.input_height, spec.input_width)
        if self.input_shape != expected:
            raise ValueError(f"{path.name} has input {self.input_shape}, expected {expected} for {spec.name}")
        count = self.library.bpu_output_count(self.model)
        self.output_names = [self.library.bpu_output_name(self.model, i).decode() for i in range(count)]
        self.output_shapes = [shape(self.library.bpu_output_shape, i) for i in range(count)]
        missing = set(OUTPUT_NAMES) - set(self.output_names)
        if missing:
            raise ValueError(f"{path.name} lacks outputs {sorted(missing)} (has {self.output_names})")
        logger.info("Loaded BPU model %s", path.name)

    def _infer_raw(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        import ctypes

        x = np.ascontiguousarray(x.reshape(self.input_shape), dtype=np.float32)
        outputs = [np.empty(shape, np.float32) for shape in self.output_shapes]
        input_pointers = (ctypes.c_void_p * 1)(x.ctypes.data)
        output_pointers = (ctypes.c_void_p * len(outputs))(*[o.ctypes.data for o in outputs])
        status = self.library.bpu_infer(self.model, input_pointers, output_pointers)
        if status:
            raise RuntimeError(f"BPU inference failed with status {status}")
        return dict(zip(self.output_names, outputs))

    def __del__(self):
        if getattr(self, "model", None):
            self.library.bpu_release(self.model)


def create_backend(kind: str, spec: DA3ModelSpec, **kwargs) -> DA3Backend:
    kind = kind.lower()
    if kind in ("onnx", "onnxruntime", "ort"):
        return OnnxRuntimeDA3Backend(spec, **kwargs)
    if kind == "triton":
        return TritonDA3Backend(spec, **kwargs)
    if kind == "rdk_bpu":
        return RdkBpuDA3Backend(spec, **kwargs)
    raise ValueError(f"Unknown backend '{kind}'. Expected 'onnxruntime', 'triton' or 'rdk_bpu'.")
