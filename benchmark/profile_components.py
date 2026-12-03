"""Break DA3 inference time down by model component (onnxruntime profiler).

DA3 = DINOv2 ViT backbone (patch embedding + transformer blocks) followed by a DPT depth head and a camera head.
Inside the backbone, blocks either attend within each frame (self-attention, N x [1 + P] tokens) or across all
frames of the window (cross-frame / global attention, 1 x [N * (1 + P)] tokens). The attention type of each block
is read from the runtime input shape of its Q.K^T MatMul, not assumed.

    python benchmark/profile_components.py --model da3_base_5 \
        --image-dir /data/seq/images/front --runs 5 --output output_da3_vo_profile/da3_base_5_cpu.json

A TensorRT engine profiled with trtexec can be broken down the same way (see `profile_tensorrt`):

    trtexec --onnx=da3_base_5_504x280.onnx --fp16 --profilingVerbosity=detailed --separateProfileRun \\
        --exportProfile=profile.json --exportLayerInfo=layers.json
    python benchmark/profile_components.py --model da3_base_5 --trt-profile profile.json \\
        --trt-layers layers.json --output output_da3_vo_profile/da3_base_5_trt_fp16.json

Every kernel is assigned to exactly one component by its ONNX node name; time that cannot be assigned is reported
as "other", so the components always sum to the measured total.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

if __package__ in (None, ""):  # allow `python benchmark/<script>.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from da3_vo.logging_utils import configure_logging, get_logger
from da3_vo.model.preprocess import center_crop_resize
from da3_vo.model.specs import DEFAULT_ONNX_DIR, get_model_spec, list_model_names

logger = get_logger(__name__)

BLOCK_RE = re.compile(r"/model/backbone/blocks\.(\d+)/([^/]+)")

# Display order and grouping.
COMPONENTS = [
    ("backbone", "patch_embed", "Patch embedding"),
    ("backbone", "self_attention", "Self-attention (within frame)"),
    ("backbone", "cross_attention", "Cross-frame attention (global)"),
    ("backbone", "mlp", "MLP (feed-forward)"),
    ("backbone", "block_other", "Norms, layer scale, residuals"),
    ("backbone", "backbone_other", "Token reshuffle, camera token, output norms"),
    ("heads", "depth_head", "Depth head (DPT)"),
    ("heads", "camera_head", "Camera head"),
    ("other", "other", "Other (input / output ops outside the modules)"),
]


def classify(node_name: str, block_attention: Dict[int, str]) -> str:
    m = BLOCK_RE.match(node_name)
    if m:
        block, part = int(m.group(1)), m.group(2)
        if part == "attn":
            return block_attention.get(block, "self_attention")
        if part == "mlp":
            return "mlp"
        return "block_other"
    if node_name.startswith("/model/backbone/patch_embed"):
        return "patch_embed"
    if node_name.startswith("/model/backbone/"):
        return "backbone_other"
    if node_name.startswith("/model/head/"):
        return "depth_head"
    if node_name.startswith("/model/cam_dec/"):
        return "camera_head"
    return "other"


# Pipeline stages, for deciding what can run per image (and be cached) and what needs the whole window.
STAGES = [
    ("per_image", "1. Per image: patch embedding + blocks before the first cross-frame block"),
    ("cross_view", "2. Cross-view: reference-view selection + blocks from the first cross-frame block on"),
    ("camera_head", "3. Camera head"),
    ("depth_head", "4. Depth head (DPT)"),
    ("other", "Other: input / output ops and copies outside the modules"),
]


class StageMap:
    """Maps an ONNX node name to a pipeline stage.

    Blocks before the first cross-frame block run on each frame alone; everything after it mixes frames. Ops
    between blocks are placed by their position in the (topologically sorted) ONNX graph. The reference-view
    selection (the ops feeding the backbone's ArgMin) scores all frames together, so it counts as cross-view.
    """

    def __init__(self, onnx_path: Path, block_attention: Dict[int, str]):
        import onnx

        graph = onnx.load(str(onnx_path), load_external_data=False).graph
        cross_blocks = [b for b, kind in block_attention.items() if kind == "cross_attention"]
        self.first_cross = min(cross_blocks) if cross_blocks else 10**9
        first_cross_prefix = f"/model/backbone/blocks.{self.first_cross}/"
        self.index = {n.name: i for i, n in enumerate(graph.node)}
        self.cross_start = next(
            (i for i, n in enumerate(graph.node) if n.name.startswith(first_cross_prefix)), len(graph.node)
        )
        producer = {o: n for n in graph.node for o in n.output}
        self.reference_selection = set()
        stack = [n for n in graph.node if n.op_type == "ArgMin" and n.name.startswith("/model/backbone/")]
        while stack:
            n = stack.pop()
            if n.name in self.reference_selection or BLOCK_RE.match(n.name):
                continue
            if not n.name.startswith("/model/backbone/") or n.name.startswith("/model/backbone/patch_embed"):
                continue
            self.reference_selection.add(n.name)
            stack += [producer[i] for i in n.input if i in producer]

    def __call__(self, node_name: str) -> str:
        m = BLOCK_RE.match(node_name)
        if m:
            return "per_image" if int(m.group(1)) < self.first_cross else "cross_view"
        if node_name.startswith("/model/backbone/patch_embed"):
            return "per_image"
        if node_name.startswith("/model/backbone/"):
            if node_name in self.reference_selection:
                return "cross_view"
            return "per_image" if self.index.get(node_name, self.cross_start) < self.cross_start else "cross_view"
        if node_name.startswith("/model/head/"):
            return "depth_head"
        if node_name.startswith("/model/cam_dec/"):
            return "camera_head"
        return "other"


def stage_rows(stage_ms: List[Dict[str, float]], stage_comp: Dict[str, Dict[str, float]], runs: int) -> List[dict]:
    """Mean ms / share per stage (stage_ms: one dict per run) and the components inside each stage."""
    totals = [sum(r.values()) for r in stage_ms]
    rows = []
    for key, label in STAGES:
        ms = [r.get(key, 0.0) for r in stage_ms]
        share = [100.0 * a / t for a, t in zip(ms, totals)]
        comps = {c: v / max(1, runs) for c, v in sorted(stage_comp.get(key, {}).items(), key=lambda kv: -kv[1])}
        rows.append(
            {
                "key": key,
                "label": label,
                "ms": float(np.mean(ms)),
                "ms_std": float(np.std(ms)),
                "percent": float(np.mean(share)),
                "percent_std": float(np.std(share)),
                "components_ms": comps,
            }
        )
    return rows


ATTENTION_STEPS = [
    ("qkv", "QKV projection"),
    ("qk_norm", "Q/K norm"),
    ("rope", "RoPE"),
    ("scores_softmax", "Q·Kᵀ + softmax"),
    ("weighted_sum", "attention · V"),
    ("proj", "Output projection"),
    ("other", "Reshape / transpose / other"),
]


def attention_step(node_name: str) -> str:
    """Sub-step of an attention module, from the name after `/attn/`."""
    sub = node_name.split("/attn/", 1)[1].split("/", 1)[0]
    if sub == "qkv":
        return "qkv"
    if sub in ("q_norm", "k_norm"):
        return "qk_norm"
    if sub.startswith("rope"):
        return "rope"
    if sub == "MatMul":  # Q.K^T; the expanded Softmax kernels inherit this name
        return "scores_softmax"
    if sub == "MatMul_1":
        return "weighted_sum"
    if sub == "proj":
        return "proj"
    return "other"


def _node_name(event: dict) -> str:
    name = event["name"]
    return name[: -len("_kernel_time")] if name.endswith("_kernel_time") else name


def attention_types(events: List[dict], num_frames: int) -> Dict[int, Tuple[str, list]]:
    """Block index -> (attention type, Q.K^T MatMul input shape), from shapes recorded by the profiler.

    The first input of the attention-score MatMul is [batch, heads, tokens, head_dim]. Self-attention runs the
    frames as a batch ([N, heads, T, d]); cross-frame attention flattens them into one sequence ([1, heads, N*T, d]).
    """
    result = {}
    for e in events:
        node = e.get("module_name") or _node_name(e)
        m = BLOCK_RE.match(node)
        if not m or m.group(2) != "attn" or int(m.group(1)) in result:
            continue
        args = e.get("args", {})
        if args.get("op_name") != "MatMul":
            continue
        shapes = args.get("input_type_shape", [])
        if len(shapes) != 2:
            continue
        a = list(shapes[0].values())[0]
        b = list(shapes[1].values())[0]
        # Q.K^T: [B, H, T, d] x [B, H, d, T]
        if len(a) != 4 or len(b) != 4 or a[-1] != b[-2] or a[-2] != b[-1]:
            continue
        kind = "cross_attention" if a[0] == 1 and num_frames > 1 else "self_attention"
        result[int(m.group(1))] = (kind, a)
    return result


def assign_module_names(kernels: List[dict]) -> None:
    """Give every kernel a module-path name (`module_name`).

    onnxruntime expands some ONNX functions at load time (e.g. Softmax into ReduceMax/Sub/Exp/ReduceSum/Div) and
    names the new nodes `<Op>_<index>`, without a module path. Kernels run one after another, so such a kernel
    belongs to the module of the named kernel that ran just before it (an expanded attention Softmax runs between
    that block's attn/MatMul and attn/MatMul_1).
    """
    previous = ""
    for k in sorted(kernels, key=lambda e: e["ts"]):
        name = _node_name(k)
        if name.startswith("/model/"):
            previous = name
            k["module_name"] = name
            k["inherited"] = False
        else:
            k["module_name"] = previous or name
            k["inherited"] = True


def split_runs(events: List[dict]) -> List[List[dict]]:
    runs = sorted((e for e in events if e.get("name") == "model_run"), key=lambda e: e["ts"])
    kernels = [e for e in events if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time")]
    out = []
    for run in runs:
        start, end = run["ts"], run["ts"] + run["dur"]
        out.append([k for k in kernels if start <= k["ts"] <= end])
    return out, runs


def profile(model: str, image_dir: str, runs: int, warmup: int, threads: int, providers: Optional[List[str]]) -> dict:
    import onnxruntime as ort

    spec = get_model_spec(model)
    paths = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    frames = [center_crop_resize(cv2.imread(str(p)), spec.input_width, spec.input_height)[0] for p in paths]
    x = np.stack(frames[: spec.num_frames])[None].astype(np.float32)

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.enable_profiling = True
    options.profile_file_prefix = str(Path(tempfile.mkdtemp()) / "ort_profile")
    if threads > 0:
        options.intra_op_num_threads = threads
    available = ort.get_available_providers()
    providers = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    session = ort.InferenceSession(str(spec.onnx_path(DEFAULT_ONNX_DIR)), sess_options=options, providers=providers)
    input_name = session.get_inputs()[0].name

    wall = []
    for i in range(warmup + runs):
        start = time.perf_counter()
        session.run(None, {input_name: x})
        if i >= warmup:
            wall.append((time.perf_counter() - start) * 1000.0)
    profile_path = session.end_profiling()

    with open(profile_path, encoding="utf-8") as f:
        events = json.load(f)
    per_run, run_events = split_runs(events)
    per_run, run_events = per_run[warmup:], run_events[warmup:]

    for run_kernels in per_run:
        assign_module_names(run_kernels)

    blocks = attention_types(per_run[0], spec.num_frames)
    block_attention = {b: kind for b, (kind, _) in blocks.items()}
    stage_of = StageMap(spec.onnx_path(DEFAULT_ONNX_DIR), block_attention)
    stage_ms: List[Dict[str, float]] = []
    stage_comp: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))

    totals = collections.defaultdict(list)  # component -> per-run ms
    per_block = collections.defaultdict(lambda: collections.defaultdict(list))  # block -> part -> per-run ms
    steps = collections.defaultdict(lambda: collections.defaultdict(list))  # attention type -> step -> per-run ms
    kernel_sum, model_run = [], []
    for kernels, run in zip(per_run, run_events):
        acc = collections.defaultdict(float)
        blk = collections.defaultdict(lambda: collections.defaultdict(float))
        stp = collections.defaultdict(lambda: collections.defaultdict(float))
        stg = collections.defaultdict(float)
        for k in kernels:
            node = k["module_name"]
            ms = k["dur"] / 1000.0
            comp = classify(node, block_attention)
            acc[comp] += ms
            stage = stage_of(node)
            stg[stage] += ms
            stage_comp[stage][comp] += ms
            m = BLOCK_RE.match(node)
            if m:
                part = {"attn": "attention", "mlp": "mlp"}.get(m.group(2), "other")
                blk[int(m.group(1))][part] += ms
                if part == "attention":
                    kind = block_attention.get(int(m.group(1)), "self_attention")
                    stp[kind][attention_step(node)] += ms
        for _, key, _ in COMPONENTS:
            totals[key].append(acc.get(key, 0.0))
        for b, parts in blk.items():
            for part in ("attention", "mlp", "other"):
                per_block[b][part].append(parts.get(part, 0.0))
        for kind in ("self_attention", "cross_attention"):
            for key, _ in ATTENTION_STEPS:
                steps[kind][key].append(stp[kind].get(key, 0.0))
        kernel_sum.append(sum(acc.values()))
        model_run.append(run["dur"] / 1000.0)
        stage_ms.append(dict(stg))

    total_kernel = float(np.mean(kernel_sum))
    components = []
    for group, key, label in COMPONENTS:
        ms = float(np.mean(totals[key]))
        share = [100.0 * t / k for t, k in zip(totals[key], kernel_sum)]
        components.append(
            {
                "group": group,
                "key": key,
                "label": label,
                "ms": ms,
                "ms_std": float(np.std(totals[key])),
                "percent": float(np.mean(share)),
                "percent_std": float(np.std(share)),
            }
        )
    blocks_out = []
    for b in sorted(per_block):
        kind, shape = blocks.get(b, ("self_attention", []))
        blocks_out.append(
            {
                "block": b,
                "attention": kind,
                "qk_input_shape": shape,
                **{f"{part}_ms": float(np.mean(v)) for part, v in per_block[b].items()},
            }
        )

    attention_steps = {
        kind: {
            "num_blocks": sum(1 for b in blocks.values() if b[0] == kind),
            "steps": [
                {"key": key, "label": label, "ms": float(np.mean(steps[kind][key]))} for key, label in ATTENTION_STEPS
            ],
        }
        for kind in ("self_attention", "cross_attention")
    }

    return {
        "model": model,
        "providers": session.get_providers(),
        "threads": threads,
        "runs": runs,
        "warmup": warmup,
        "wall_ms_mean": float(np.mean(wall)),
        "first_cross_block": stage_of.first_cross,
        "stages": stage_rows(stage_ms, stage_comp, len(per_run)),
        "model_run_ms_mean": float(np.mean(model_run)),
        "kernel_ms_mean": total_kernel,
        "kernel_ms_std": float(np.std(kernel_sum)),
        "components": components,
        "blocks": blocks_out,
        "attention_steps": attention_steps,
        "profile_file": profile_path,
    }


TRT_LAYER_RE = re.compile(r"\[ONNX Layer: ([^\]]+)\]")


def profile_tensorrt(model: str, profile_json: str, layers_json: str, onnx_path: Optional[Path] = None) -> dict:
    """Same breakdown from a TensorRT engine profile (trtexec --exportProfile / --exportLayerInfo).

    TensorRT fuses many ONNX nodes into one kernel; with --profilingVerbosity=detailed each engine layer lists its
    source ONNX nodes in "Metadata". A layer is split over components in proportion to how many of its source nodes
    fall in each one; layers without metadata (reformat copies) go to "other". The attention type of each block comes
    from the token count of its fused attention input (the largest token count is cross-frame attention).
    Q.K^T, softmax and attention.V are usually fused into one MHA kernel, reported as the "fused_mha" step.
    """
    with open(profile_json, encoding="utf-8") as f:
        prof = json.load(f)
    with open(layers_json, encoding="utf-8") as f:
        info = {layer["Name"]: layer for layer in json.load(f)["Layers"] if isinstance(layer, dict)}
    runs = next((e["count"] for e in prof if "count" in e), 0)
    layers = [e for e in prof if "name" in e]

    sources = {}
    tokens: Dict[int, int] = {}
    for e in layers:
        layer = info.get(e["name"], {})
        names = TRT_LAYER_RE.findall(layer.get("Metadata", ""))
        sources[e["name"]] = names
        for n in names:
            m = BLOCK_RE.match(n)
            if m and m.group(2) == "attn" and n.split("/attn/", 1)[1] == "MatMul" and layer.get("Inputs"):
                tokens[int(m.group(1))] = int(layer["Inputs"][0]["Dimensions"][-2])
    max_tokens = max(tokens.values()) if tokens else 0
    min_tokens = min(tokens.values()) if tokens else 0
    blocks = {
        b: ("cross_attention" if t == max_tokens and t > min_tokens else "self_attention", [t])
        for b, t in tokens.items()
    }
    block_attention = {b: kind for b, (kind, _) in blocks.items()}
    stage_of = StageMap(onnx_path or get_model_spec(model).onnx_path(DEFAULT_ONNX_DIR), block_attention)
    stg: Dict[str, float] = collections.defaultdict(float)
    stage_comp: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))

    acc: Dict[str, float] = collections.defaultdict(float)
    blk: Dict[int, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    stp = {k: collections.defaultdict(float) for k in ("self_attention", "cross_attention")}
    mixed_ms = 0.0
    for e in layers:
        ms, names = float(e["averageMs"]), sources[e["name"]]
        if not names:
            acc["other"] += ms
            stg["other"] += ms
            stage_comp["other"]["other"] += ms
            continue
        for n in names:
            stg[stage_of(n)] += ms / len(names)
            stage_comp[stage_of(n)][classify(n, block_attention)] += ms / len(names)
        comps = collections.Counter(classify(n, block_attention) for n in names)
        if len(comps) > 1:
            mixed_ms += ms
        for comp, count in comps.items():
            acc[comp] += ms * count / len(names)
        for n in names:
            m = BLOCK_RE.match(n)
            if not m:
                continue
            b, part = int(m.group(1)), m.group(2)
            blk[b][part if part in ("attn", "mlp") else "other"] += ms / len(names)
        attn = [n for n in names if BLOCK_RE.match(n) and BLOCK_RE.match(n).group(2) == "attn"]
        if attn:
            kind = block_attention.get(int(BLOCK_RE.match(attn[0]).group(1)), "self_attention")
            steps_here = collections.Counter(attention_step(n) for n in attn)
            if steps_here["scores_softmax"] and steps_here["weighted_sum"]:
                stp[kind]["fused_mha"] += ms * len(attn) / len(names)
            else:
                for step, count in steps_here.items():
                    stp[kind][step] += ms * count / len(names)

    total = sum(acc.values())
    components = [
        {
            "group": group,
            "key": key,
            "label": label,
            "ms": acc.get(key, 0.0),
            "ms_std": 0.0,
            "percent": 100.0 * acc.get(key, 0.0) / total,
            "percent_std": 0.0,
        }
        for group, key, label in COMPONENTS
    ]
    blocks_out = [
        {
            "block": b,
            "attention": blocks.get(b, ("self_attention", []))[0],
            "qk_input_shape": blocks.get(b, ("", []))[1],
            "attention_ms": parts.get("attn", 0.0),
            "mlp_ms": parts.get("mlp", 0.0),
            "other_ms": parts.get("other", 0.0),
        }
        for b, parts in sorted(blk.items())
    ]
    step_defs = [("fused_mha", "Fused Q·Kᵀ + softmax + attention · V")] + ATTENTION_STEPS
    attention_steps = {
        kind: {
            "num_blocks": sum(1 for k in block_attention.values() if k == kind),
            "steps": [{"key": k, "label": label, "ms": stp[kind].get(k, 0.0)} for k, label in step_defs],
        }
        for kind in ("self_attention", "cross_attention")
    }
    return {
        "model": model,
        "providers": ["TensorRT"],
        "runs": runs,
        "kernel_ms_mean": total,
        "kernel_ms_std": 0.0,
        "mixed_component_layers_ms": mixed_ms,
        "first_cross_block": stage_of.first_cross,
        "stages": stage_rows([dict(stg)], stage_comp, 1),
        "components": components,
        "blocks": blocks_out,
        "attention_steps": attention_steps,
        "profile_file": profile_json,
    }


def print_table(result: dict) -> None:
    wall = f" (wall {result['wall_ms_mean']:.0f} ms)" if "wall_ms_mean" in result else ""
    print(
        f"\n{result['model']} on {result['providers'][0]}: kernel time {result['kernel_ms_mean']:.0f} ms"
        f"{wall} over {result['runs']} runs\n"
    )
    print(f"{'component':48s} {'ms':>9s} {'± ms':>7s} {'%':>6s} {'± %':>5s}")
    for c in result["components"]:
        print(f"{c['label']:48s} {c['ms']:9.1f} {c['ms_std']:7.1f} {c['percent']:6.1f} {c['percent_std']:5.1f}")
    print(
        f"\n{'block':>5s} {'attention type':>16s} {'Q input shape':>22s} {'attn ms':>9s} {'mlp ms':>9s} {'other ms':>9s}"
    )
    for b in result["blocks"]:
        print(
            f"{b['block']:5d} {b['attention']:>16s} {str(b['qk_input_shape']):>22s} "
            f"{b.get('attention_ms', 0):9.1f} {b.get('mlp_ms', 0):9.1f} {b.get('other_ms', 0):9.1f}"
        )


def print_stages(result: dict) -> None:
    print(f"\n{'stage':80s} {'ms':>9s} {'%':>6s}   (first cross-frame block: {result['first_cross_block']})")
    for st in result["stages"]:
        inner = ", ".join(f"{k} {v:.0f}" for k, v in st["components_ms"].items() if v >= 0.5)
        print(f"{st['label']:80s} {st['ms']:9.1f} {st['percent']:6.1f}   {inner}")


def print_attention_steps(result: dict) -> None:
    print(f"\n{'attention step':32s} {'self ms/block':>14s} {'cross ms/block':>15s}")
    self_ = result["attention_steps"]["self_attention"]
    cross = result["attention_steps"]["cross_attention"]
    for a, b in zip(self_["steps"], cross["steps"]):
        sa = a["ms"] / max(1, self_["num_blocks"])
        cb = b["ms"] / max(1, cross["num_blocks"])
        print(f"{a['label']:32s} {sa:14.1f} {cb:15.1f}")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="da3_base_5", choices=list_model_names())
    parser.add_argument("--image-dir", help="Images for the onnxruntime profile (not needed with --trt-profile)")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0, help="onnxruntime intra-op threads (0 = default)")
    parser.add_argument("--providers", nargs="+", default=None, help="e.g. CPUExecutionProvider")
    parser.add_argument("--onnx", type=Path, help="ONNX file the TensorRT engine was built from (default: model's)")
    parser.add_argument("--trt-profile", help="trtexec --exportProfile json: break down a TensorRT engine instead")
    parser.add_argument(
        "--trt-layers", help="trtexec --exportLayerInfo json (built with --profilingVerbosity=detailed)"
    )
    parser.add_argument("--output", default="output_da3_vo_profile/profile.json")
    args = parser.parse_args()

    if args.trt_profile:
        if not args.trt_layers:
            parser.error("--trt-profile needs --trt-layers")
        result = profile_tensorrt(args.model, args.trt_profile, args.trt_layers, args.onnx)
    else:
        if not args.image_dir:
            parser.error("--image-dir is required for the onnxruntime profile")
        result = profile(args.model, args.image_dir, args.runs, args.warmup, args.threads, args.providers)
    print_table(result)
    print_stages(result)
    print_attention_steps(result)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
