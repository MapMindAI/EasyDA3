"""Graph rewrites that let a DA3 ONNX export compile for the RDK X5 BPU (hb_mapper, march bayes-e).

All rewrites are exact except `fix_reference_view`. Run them on an onnxruntime-equivalent graph simplified with
onnxslim, in the order of `prepare_onnx.prepare`.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class _Graph:
    """Lookups on a GraphProto, plus node replacement that keeps the topological order."""

    def __init__(self, model: onnx.ModelProto):
        self.graph = model.graph
        self.initializers = {t.name: t for t in self.graph.initializer}
        self.producer = {output: node for node in self.graph.node for output in node.output}
        self.consumers: Dict[str, List[onnx.NodeProto]] = {}
        for node in self.graph.node:
            for name in node.input:
                self.consumers.setdefault(name, []).append(node)
        self.removed: set = set()
        self.inserted: Dict[int, List[onnx.NodeProto]] = {}

    def array(self, name: str) -> np.ndarray:
        return numpy_helper.to_array(self.initializers[name])

    def constant(self, name: str, value) -> str:
        if name not in self.initializers:
            tensor = numpy_helper.from_array(np.asarray(value), name)
            self.graph.initializer.append(tensor)
            self.initializers[name] = tensor
        return name

    def remove(self, *nodes: onnx.NodeProto) -> None:
        self.removed.update(id(node) for node in nodes)

    def insert_before(self, anchor: onnx.NodeProto, nodes: List[onnx.NodeProto]) -> None:
        self.inserted.setdefault(id(anchor), []).extend(nodes)

    def replace(self, node: onnx.NodeProto, nodes: List[onnx.NodeProto]) -> None:
        self.insert_before(node, nodes)
        self.remove(node)

    def commit(self) -> None:
        nodes = []
        for node in self.graph.node:
            nodes.extend(self.inserted.get(id(node), []))
            if id(node) not in self.removed:
                nodes.append(node)
        del self.graph.node[:]
        self.graph.node.extend(nodes)
        used = {name for node in nodes for name in node.input} | {output.name for output in self.graph.output}
        for k in reversed(range(len(self.graph.initializer))):  # in place: rebuilding would copy every weight
            if self.graph.initializer[k].name not in used:
                del self.graph.initializer[k]
        del self.graph.value_info[:]


def _attribute(node: onnx.NodeProto, name: str, default=None):
    for attribute in node.attribute:
        if attribute.name == name:
            return helper.get_attribute_value(attribute)
    return default


def _drop_attributes(node: onnx.NodeProto, names) -> None:
    kept = [a for a in node.attribute if a.name not in names]
    del node.attribute[:]
    node.attribute.extend(kept)


def fix_reference_view(model: onnx.ModelProto, reference_view: int) -> None:
    """Replace DA3's per-window reference-view choice (ArgMin) by a constant frame index.

    The frame reordering then folds to constants, which removes the INT64 Where / ScatterND / ScatterElements
    ops that hb_mapper rejects. Changes the outputs' reference frame, not VO accuracy (see rdk/README.md).
    """
    graph = _Graph(model)
    argmins = [node for node in graph.graph.node if node.op_type == "ArgMin"]
    if len(argmins) != 1:
        raise ValueError(f"expected one ArgMin (reference-view selection), found {len(argmins)}")
    graph.remove(argmins[0])
    graph.constant(argmins[0].output[0], np.asarray([reference_view], np.int64))
    graph.commit()


def split_qkv(model: onnx.ModelProto) -> int:
    """Gemm(3C) -> Reshape [B,T,3,H,D] -> Transpose -> 3 Gathers  ==>  3 Gemm(C) -> Reshape -> Transpose.

    The Gathers run on the CPU; separate projections run on the BPU.
    """
    graph = _Graph(model)
    count = 0
    for transpose in list(graph.graph.node):
        if transpose.op_type != "Transpose" or list(_attribute(transpose, "perm", [])) != [2, 0, 3, 1, 4]:
            continue
        reshape = graph.producer.get(transpose.input[0])
        gemm = graph.producer.get(reshape.input[0]) if reshape is not None else None
        if reshape is None or reshape.op_type != "Reshape" or gemm is None or gemm.op_type != "Gemm":
            continue
        shape = graph.array(reshape.input[1]).tolist()  # [B, T, 3, heads, head_dim]
        gathers = graph.consumers.get(transpose.output[0], [])
        if shape[2] != 3 or len(gathers) != 3 or any(node.op_type != "Gather" for node in gathers):
            continue
        if _attribute(gemm, "transB", 0) != 1 or _attribute(gemm, "alpha", 1.0) != 1.0 or len(gemm.input) < 3:
            continue
        weight, bias = graph.array(gemm.input[1]), graph.array(gemm.input[2])
        width = weight.shape[0] // 3
        nodes = []
        for gather in gathers:
            part = int(graph.array(gather.input[1]))
            prefix = f"{gemm.name}_split{part}"
            rows = slice(part * width, (part + 1) * width)
            part_weight = graph.constant(prefix + "_weight", np.ascontiguousarray(weight[rows]))
            part_bias = graph.constant(prefix + "_bias", np.ascontiguousarray(bias[rows]))
            part_shape = graph.constant(
                prefix + "_shape", np.asarray([shape[0], shape[1], shape[3], shape[4]], np.int64)
            )
            nodes += [
                helper.make_node(
                    "Gemm", [gemm.input[0], part_weight, part_bias], [prefix + "_out"], name=prefix, transB=1
                ),
                helper.make_node(
                    "Reshape", [prefix + "_out", part_shape], [prefix + "_heads"], name=prefix + "_reshape"
                ),
                helper.make_node(
                    "Transpose", [prefix + "_heads"], [gather.output[0]], name=prefix + "_transpose", perm=[0, 2, 1, 3]
                ),
            ]
            graph.remove(gather)
        graph.remove(transpose, reshape)
        graph.replace(gemm, nodes)
        count += 1
    graph.commit()
    return count


def neg_to_mul(model: onnx.ModelProto) -> int:
    """Neg(x) ==> Mul(x, -1); the RoPE Negs otherwise run on the CPU."""
    graph = _Graph(model)
    count = 0
    for node in list(graph.graph.node):
        if node.op_type == "Neg":
            minus_one = graph.constant("bpu_minus_one", np.asarray(-1.0, np.float32))
            graph.replace(
                node, [helper.make_node("Mul", [node.input[0], minus_one], [node.output[0]], name=node.name + "_mul")]
            )
            count += 1
    graph.commit()
    return count


ATTENTION_SPLIT = 1 / 128
ATTENTION_MATMUL = "/attn/MatMul_1"
# BPU output type of the split nodes that must not run int8, by name suffix (read by build_bpu_model.py).
ATTENTION_SPLIT_OUTPUT_TYPES = {"_clip": "int16", "_sub": "int16", "_scale": "int8"}


def split_attention_probabilities(model: onnx.ModelProto) -> int:
    """softmax(QK^T) @ V ==> (min(P, c) / c) @ V * c + (P - min(P, c)) @ V, with c = ATTENTION_SPLIT.

    The X5 MatMul only takes int8, so P is requantized from int16 to a 1/255 step and the many small attention
    probabilities (~1/721 per frame, ~1/3605 across frames) round to zero. Rescaling the small part gives it its own
    int8 range (step c/255). Needs the Clip and Sub in int16 (build_bpu_model.py), else Clip reuses P's int8 range.
    """
    graph = _Graph(model)
    zero = graph.constant("bpu_attention_zero", np.asarray(0.0, np.float32))
    cap = graph.constant("bpu_attention_cap", np.asarray(ATTENTION_SPLIT, np.float32))
    inverse_cap = graph.constant("bpu_attention_inverse_cap", np.asarray(1 / ATTENTION_SPLIT, np.float32))
    count = 0
    for node in list(graph.graph.node):
        if node.op_type != "MatMul" or not node.name.endswith(ATTENTION_MATMUL):
            continue
        probabilities, values = node.input
        name = node.name
        graph.replace(
            node,
            [
                helper.make_node("Clip", [probabilities, zero, cap], [name + "_small"], name=name + "_clip"),
                helper.make_node("Sub", [probabilities, name + "_small"], [name + "_large"], name=name + "_sub"),
                helper.make_node("Mul", [name + "_small", inverse_cap], [name + "_small_scaled"], name=name + "_scale"),
                helper.make_node(
                    "MatMul", [name + "_small_scaled", values], [name + "_small_out"], name=name + "_small"
                ),
                helper.make_node("Mul", [name + "_small_out", cap], [name + "_small_unscaled"], name=name + "_unscale"),
                helper.make_node("MatMul", [name + "_large", values], [name + "_large_out"], name=name + "_large"),
                helper.make_node(
                    "Add", [name + "_small_unscaled", name + "_large_out"], list(node.output), name=name + "_sum"
                ),
            ],
        )
        count += 1
    graph.commit()
    return count


def input_to_4d(model: onnx.ModelProto) -> None:
    """Input [1, N, 3, H, W] ==> [1, 3N, H, W] + Reshape; hb_mapper needs a 4D NCHW input with batch 1."""
    graph = _Graph(model)
    model_input = graph.graph.input[0]
    dims = [d.dim_value for d in model_input.type.tensor_type.shape.dim]
    if len(dims) != 5:
        raise ValueError(f"expected a 5D input, got {dims}")
    _, num_frames, channels, height, width = dims
    inner = model_input.name + "_5d"
    for node in graph.graph.node:
        for k, name in enumerate(node.input):
            if name == model_input.name:
                node.input[k] = inner
    shape = graph.constant("bpu_input_5d_shape", np.asarray(dims, np.int64))
    reshape = helper.make_node("Reshape", [model_input.name, shape], [inner], name="bpu_input_reshape")
    graph.insert_before(graph.graph.node[0], [reshape])
    graph.graph.input.remove(model_input)
    graph.graph.input.insert(
        0, helper.make_tensor_value_info(model_input.name, TensorProto.FLOAT, [1, num_frames * channels, height, width])
    )
    graph.commit()


def remove_identity_permutations(model: onnx.ModelProto) -> int:
    """Flatten -> Gather(arange) -> Reshape ==> Reshape: the frame reordering left over with reference view 0."""
    graph = _Graph(model)
    count = 0
    for gather in list(graph.graph.node):
        if (
            gather.op_type != "Gather"
            or gather.input[1] not in graph.initializers
            or _attribute(gather, "axis", 0) != 0
        ):
            continue
        indices = graph.array(gather.input[1]).reshape(-1)
        if not np.array_equal(indices, np.arange(indices.size)):
            continue
        flatten = graph.producer.get(gather.input[0])
        users = graph.consumers.get(gather.output[0], [])
        if flatten is None or flatten.op_type != "Flatten" or len(users) != 1 or users[0].op_type != "Reshape":
            continue
        if len(graph.consumers[flatten.output[0]]) != 1:
            continue
        users[0].input[0] = flatten.input[0]
        graph.remove(flatten, gather)
        count += 1
    graph.commit()
    return count


def token0_scatter_to_concat(model: onnx.ModelProto) -> int:
    """ScatterND of a constant into token 0 of every frame ==> Concat(constant, x[:, :, 1:]) (camera token)."""
    graph = _Graph(model)
    count = 0
    for scatter in list(graph.graph.node):
        if scatter.op_type != "ScatterND" or not all(name in graph.initializers for name in scatter.input[1:3]):
            continue
        indices, updates = graph.array(scatter.input[1]), graph.array(scatter.input[2])
        if indices.ndim != 4 or indices.shape[-1] != 3 or updates.ndim != 4:
            continue
        flat = indices.reshape(-1, 3)
        frames = np.arange(flat.shape[0])
        if not (np.all(flat[:, 0] == 0) and np.array_equal(flat[:, 1], frames) and np.all(flat[:, 2] == 0)):
            continue
        prefix = scatter.name + "_concat"
        starts = graph.constant(prefix + "_starts", np.asarray([1], np.int64))
        ends = graph.constant(prefix + "_ends", np.asarray([np.iinfo(np.int64).max], np.int64))
        axes = graph.constant(prefix + "_axes", np.asarray([2], np.int64))
        graph.replace(
            scatter,
            [
                helper.make_node(
                    "Slice", [scatter.input[0], starts, ends, axes], [prefix + "_rest"], name=prefix + "_slice"
                ),
                helper.make_node(
                    "Concat", [scatter.input[2], prefix + "_rest"], [scatter.output[0]], name=prefix, axis=2
                ),
            ],
        )
        count += 1
    graph.commit()
    return count


def to_fp32(model: onnx.ModelProto) -> int:
    """Promote FP16 initializers to FP32 and drop float <-> float16 Casts (the export runs attention in FP16)."""
    graph = _Graph(model)
    for k, tensor in enumerate(list(graph.graph.initializer)):
        if tensor.data_type == TensorProto.FLOAT16:
            array = numpy_helper.to_array(tensor).astype(np.float32)
            graph.graph.initializer[k].CopyFrom(numpy_helper.from_array(array, tensor.name))
    rename: Dict[str, str] = {}
    for node in graph.graph.node:
        if node.op_type == "Cast" and _attribute(node, "to") in (TensorProto.FLOAT16, TensorProto.FLOAT):
            rename[node.output[0]] = rename.get(node.input[0], node.input[0])
            graph.remove(node)
    if {output.name for output in graph.graph.output} & set(rename):
        raise ValueError("a graph output is produced by a float cast")
    for node in graph.graph.node:
        for k, name in enumerate(node.input):
            if name in rename:
                node.input[k] = rename[name]
    graph.commit()
    return len(rename)


def decompose_layernorm(model: onnx.ModelProto) -> int:
    """LayerNormalization (opset 17) ==> ReduceMean, Sub, Mul, ReduceMean, Add, Sqrt, Div, Mul, Add."""
    graph = _Graph(model)
    count = 0
    for node in list(graph.graph.node):
        if node.op_type != "LayerNormalization":
            continue
        axis = _attribute(node, "axis", -1)
        x, scale = node.input[0], node.input[1]
        bias = node.input[2] if len(node.input) > 2 and node.input[2] else None
        prefix, y = node.name or node.output[0], node.output[0]
        axes = graph.constant(prefix + "_axes", np.asarray([axis], np.int64))
        epsilon = graph.constant(prefix + "_epsilon", np.float32(_attribute(node, "epsilon", 1e-5)))
        nodes = [
            helper.make_node("ReduceMean", [x, axes], [prefix + "_mean"], keepdims=1, name=prefix + "_mean"),
            helper.make_node("Sub", [x, prefix + "_mean"], [prefix + "_centered"], name=prefix + "_sub"),
            helper.make_node(
                "Mul", [prefix + "_centered", prefix + "_centered"], [prefix + "_squared"], name=prefix + "_square"
            ),
            helper.make_node(
                "ReduceMean", [prefix + "_squared", axes], [prefix + "_variance"], keepdims=1, name=prefix + "_variance"
            ),
            helper.make_node(
                "Add", [prefix + "_variance", epsilon], [prefix + "_variance_epsilon"], name=prefix + "_add_epsilon"
            ),
            helper.make_node("Sqrt", [prefix + "_variance_epsilon"], [prefix + "_std"], name=prefix + "_sqrt"),
            helper.make_node(
                "Div", [prefix + "_centered", prefix + "_std"], [prefix + "_normalized"], name=prefix + "_div"
            ),
            helper.make_node(
                "Mul", [prefix + "_normalized", scale], [prefix + "_scaled" if bias else y], name=prefix + "_scale"
            ),
        ]
        if bias:
            nodes.append(helper.make_node("Add", [prefix + "_scaled", bias], [y], name=prefix + "_bias"))
        graph.replace(node, nodes)
        count += 1
    graph.commit()
    return count


def decompose_gelu(model: onnx.ModelProto) -> int:
    """Gelu (opset 20) ==> 0.5 * x * (1 + erf(x / sqrt(2)))."""
    graph = _Graph(model)
    count = 0
    for node in list(graph.graph.node):
        if node.op_type != "Gelu":
            continue
        x, y, prefix = node.input[0], node.output[0], node.name or node.output[0]
        sqrt2 = graph.constant("gelu_sqrt2", np.float32(np.sqrt(2.0)))
        one = graph.constant("gelu_one", np.float32(1.0))
        half = graph.constant("gelu_half", np.float32(0.5))
        nodes = [
            helper.make_node("Div", [x, sqrt2], [prefix + "_scaled"], name=prefix + "_div"),
            helper.make_node("Erf", [prefix + "_scaled"], [prefix + "_erf"], name=prefix + "_erf"),
            helper.make_node("Add", [prefix + "_erf", one], [prefix + "_plus_one"], name=prefix + "_add"),
            helper.make_node("Mul", [x, prefix + "_plus_one"], [prefix + "_product"], name=prefix + "_mul"),
            helper.make_node("Mul", [prefix + "_product", half], [y], name=prefix + "_mul_half"),
        ]
        graph.replace(node, nodes)
        count += 1
    graph.commit()
    return count


def downgrade_to_opset11(model: onnx.ModelProto) -> None:
    """Rewrite the ops whose signature changed after opset 11, then set opset 11.

    By hand because onnx.version_converter has no Split adapter below opset 18. Covers the ops in the DA3 exports;
    anything else fails the final check_model.
    """
    graph = _Graph(model)

    def constant_ints(name):
        return [int(v) for v in graph.array(name).reshape(-1)]

    for node in list(graph.graph.node):
        op = node.op_type
        moved = "split" if op == "Split" else "axes"
        reduces_or_squeezes = op.startswith("Reduce") or op in ("Squeeze", "Unsqueeze", "Split")
        if reduces_or_squeezes and len(node.input) > 1 and node.input[1]:  # constant input -> attribute
            values = constant_ints(node.input[1])
            del node.input[1:]
            node.attribute.append(helper.make_attribute(moved, values))
            _drop_attributes(node, {"noop_with_empty_axes", "num_outputs"})
        elif op == "Resize":  # opset 11 requires roi and scales inputs, even when sizes is given
            inputs = list(node.input) + [""] * (4 - len(node.input))
            inputs[1] = inputs[1] or graph.constant("resize_empty_roi", np.zeros((0,), np.float32))
            inputs[2] = inputs[2] or graph.constant("resize_empty_scales", np.zeros((0,), np.float32))
            del node.input[:]
            node.input.extend(inputs if inputs[3] else inputs[:3])
            _drop_attributes(node, {"antialias", "axes", "keep_aspect_ratio_policy"})
        elif op in ("ArgMin", "ArgMax"):
            _drop_attributes(node, {"select_last_index"})
        elif op == "Cast":
            _drop_attributes(node, {"saturate"})
        elif op == "Reshape":
            _drop_attributes(node, {"allowzero"})
        elif op == "LessOrEqual":  # added in opset 12
            greater = node.output[0] + "_greater"
            graph.replace(
                node,
                [
                    helper.make_node("Greater", list(node.input), [greater], name=node.name + "_greater"),
                    helper.make_node("Not", [greater], [node.output[0]], name=node.name + "_not"),
                ],
            )
        elif op == "Softmax" and _attribute(node, "axis", -1) != -1:
            raise ValueError(f"{node.name}: opset-11 Softmax matches only on the last axis")
    graph.commit()
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            opset.version = 11
    model.ir_version = 7
