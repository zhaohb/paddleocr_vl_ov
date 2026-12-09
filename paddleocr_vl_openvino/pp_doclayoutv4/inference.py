"""PP-DocLayoutV4 preprocessing and ordered layout postprocessing.

The geometry and reading-order decoding follow the Transformers PP-DocLayoutV4
implementation, Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc.
team, licensed under Apache-2.0:
https://github.com/huggingface/transformers/tree/v5.27.0/src/transformers/models/pp_doclayout_v4
See LICENSES/Apache-2.0.txt.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvf

from ..pp_doclayoutv2.result import LayoutAnalysisResult

LABELS = (
    "abstract", "algorithm", "aside_text", "chart", "content", "display_formula",
    "doc_title", "figure_title", "footer", "footer_image", "footnote", "formula_number",
    "header", "header_image", "image", "inline_formula", "number", "paragraph_title",
    "reference", "reference_content", "seal", "table", "text", "vertical_text", "vision_footnote",
)
OUTPUT_NAMES = ("logits", "pred_boxes", "relative_order_logits", "successor_order_logits", "warp_logits")


def preprocess(image):
    """Match the official uint8 RGB, bicubic 800x800 preprocessing."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("PP-DocLayoutV4 expects a uint8 BGR image with three channels")
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    pixels = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()
    pixels = tvf.resize(pixels, [800, 800], interpolation=InterpolationMode.BICUBIC, antialias=False)
    return pixels.round().clamp(0, 255).to(torch.uint8).float().div(255).numpy()


def _softmax(values):
    values = np.exp(values - values.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def decode_geometry(raw, num_bins=41, bin_range=1.5):
    """Decode raw geometry on CPU to avoid a GPU graph-decoding discrepancy."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[-1] != 6 + 2 * num_bins:
        raise ValueError("Invalid V4 geometry output; export with the supplied V4 converter")
    quadrant = _softmax(raw[:, :4])
    centers = np.linspace(-bin_range, bin_range, num_bins)
    roll = (90 * quadrant.argmax(axis=-1) + 45 * raw[:, 4] + 180) % 360 - 180
    shear = 45 * raw[:, 5]
    kx = _softmax(raw[:, 6:6 + num_bins]) @ centers
    ky = _softmax(raw[:, 6 + num_bins:]) @ centers
    return np.stack([roll, quadrant.max(axis=-1), shear, kx, ky], axis=-1).astype(np.float32)


def _find_cycle(num_nodes, edges):
    graph = defaultdict(list)
    for source, target in edges:
        graph[source].append(target)
    visited = [False] * num_nodes
    on_path = [False] * num_nodes

    def visit(node, path):
        visited[node] = on_path[node] = True
        path.append(node)
        for neighbor in graph[node]:
            if not visited[neighbor]:
                cycle = visit(neighbor, path)
                if cycle is not None:
                    return cycle
            elif on_path[neighbor]:
                return path[path.index(neighbor):]
        path.pop()
        on_path[node] = False
        return None

    for node in range(num_nodes):
        if not visited[node]:
            cycle = visit(node, [])
            if cycle is not None:
                return cycle
    return None


def _remove_cycles(num_nodes, edges):
    edges = dict(edges)
    while True:
        cycle = _find_cycle(num_nodes, edges)
        if cycle is None:
            return list(edges)
        weakest = min(zip(cycle, cycle[1:] + cycle[:1]), key=edges.__getitem__)
        del edges[weakest]


def _components(num_nodes, edges):
    graph = [[] for _ in range(num_nodes)]
    for source, target in edges:
        graph[source].append(target)
        graph[target].append(source)
    seen = set()
    components = []
    for node in range(num_nodes):
        if node in seen:
            continue
        stack, component = [node], []
        seen.add(node)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in graph[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    return components


def _topological_order(num_nodes, edges, relative_scores):
    graph = defaultdict(list)
    indegree = [0] * num_nodes
    for source, target in edges:
        graph[source].append(target)
        indegree[target] += 1
    candidates = [node for node in range(num_nodes) if indegree[node] == 0]
    order = []
    while candidates:
        best = min(candidates, key=lambda candidate: (
            -sum(relative_scores[candidate, other] for other in candidates if other != candidate), candidate
        ))
        candidates.remove(best)
        order.append(best)
        for neighbor in graph[best]:
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                candidates.append(neighbor)
    if len(order) != num_nodes:
        raise ValueError("Reading-order graph still contains a cycle")
    return order


def decode_reading_order(relative_logits, successor_logits):
    """Return the official local/global reading-order rank for each query."""
    count = successor_logits.shape[0]
    if count <= 1:
        return np.zeros(count, dtype=np.int64)
    edges = {(i, j): float(successor_logits[i, j]) for i in range(count) for j in range(count)
             if i != j and successor_logits[i, j] > 0}
    edges = _remove_cycles(count, edges)
    scores = np.where(relative_logits >= 0, 1 / (1 + np.exp(-np.abs(relative_logits))),
                      np.exp(-np.abs(relative_logits)) / (1 + np.exp(-np.abs(relative_logits))))
    np.fill_diagonal(scores, 0)
    votes = scores.sum(axis=0)
    orders = []
    for nodes in _components(count, edges):
        local = {node: i for i, node in enumerate(nodes)}
        local_edges = [(local[i], local[j]) for i, j in edges if i in local and j in local]
        local_order = _topological_order(len(nodes), local_edges, scores[np.ix_(nodes, nodes)])
        orders.append([nodes[i] for i in local_order])
    orders.sort(key=lambda component: float(np.mean(votes[component])))
    ranks = np.zeros(count, dtype=np.int64)
    for rank, node in enumerate(node for component in orders for node in component):
        ranks[node] = rank
    return ranks


def postprocess(outputs, image, threshold=0.5, layout_shape_mode="auto"):
    """Convert raw V4 outputs into the pipeline's ordered layout result."""
    height, width = image.shape[:2]
    logits = torch.as_tensor(np.asarray(outputs["logits"]))
    boxes = torch.as_tensor(np.asarray(outputs["pred_boxes"]))
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[2] != len(LABELS) or boxes.shape != (1, logits.shape[1], 10):
        raise ValueError("Unexpected PP-DocLayoutV4 output shape")
    corners = boxes[..., :2].unsqueeze(-2) + boxes[..., 2:].reshape(1, -1, 4, 2) - 0.5
    corners = corners * torch.tensor([width, height], dtype=corners.dtype)
    scores, flat = torch.topk(logits.sigmoid().flatten(1), logits.shape[1], dim=-1)
    labels = flat % logits.shape[2]
    queries = flat // logits.shape[2]
    corners = corners.gather(1, queries[..., None, None].expand(-1, -1, 4, 2))[0]
    scores, labels, queries = scores[0], labels[0], queries[0]
    if isinstance(threshold, dict):
        limits = torch.tensor([threshold.get(int(label), 0.5) for label in labels], dtype=scores.dtype)
    else:
        limits = float(threshold)
    keep = scores >= limits
    scores, labels, queries, corners = scores[keep], labels[keep], queries[keep], corners[keep]
    unique, inverse = torch.unique(queries, return_inverse=True)
    submatrix = np.ix_(unique.numpy(), unique.numpy())
    relative = np.asarray(outputs["relative_order_logits"])[0][submatrix]
    successor = np.asarray(outputs["successor_order_logits"])[0][submatrix]
    ranks = torch.as_tensor(decode_reading_order(relative, successor))[inverse]
    sorted_index = torch.argsort(ranks, stable=True)
    results = []
    for index in sorted_index.tolist():
        points = corners[index].numpy()
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        coordinate = [max(0, int(np.floor(x1))), max(0, int(np.floor(y1))),
                      min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))]
        if coordinate[2] <= coordinate[0] or coordinate[3] <= coordinate[1]:
            continue
        label = int(labels[index])
        item = {"cls_id": label, "label": LABELS[label], "score": float(scores[index]),
                "coordinate": coordinate, "order": len(results) + 1}
        if layout_shape_mode != "rect":
            item["polygon_points"] = points.tolist()
        results.append(item)
    geometry = decode_geometry(outputs["warp_logits"])[0].tolist()
    return LayoutAnalysisResult({"input_path": None, "page_index": None, "input_img": image,
                                 "boxes": results, "warp_params": geometry})


def resolve_model_path(model_path, *, required=True):
    """Validate and resolve an explicit PP-DocLayoutV4 IR path without falling back to V3."""
    if isinstance(model_path, str):
        model_path = model_path.strip() or None
    if model_path is None:
        if required:
            raise ValueError("PP-DocLayoutV4 requires an explicit layout_model_path")
        return None
    resolved = Path(model_path)
    if resolved.is_dir():
        resolved = resolved / "model.xml"
    if resolved.suffix.lower() != ".xml" or not resolved.is_file() or not resolved.with_suffix(".bin").is_file():
        raise FileNotFoundError(f"PP-DocLayoutV4 IR XML and BIN not found: {resolved}")
    return str(resolved)


def load_model(core, model_path, device):
    """Read, validate I/O schema, and compile a PP-DocLayoutV4 OpenVINO IR."""
    model = core.read_model(model_path)
    names = {name for output in model.outputs for name in output.get_names()}
    if not set(OUTPUT_NAMES).issubset(names):
        raise ValueError("Invalid PP-DocLayoutV4 IR; export it with model_convert/ov_doclayoutv4_convert.py")
    if len(model.inputs) != 1 or "pixel_values" not in model.inputs[0].get_names():
        raise ValueError("Invalid PP-DocLayoutV4 IR input: expected pixel_values")
    compiled_model = core.compile_model(model, device)
    return compiled_model, compiled_model.create_infer_request()


def validate_infer_options(*, layout_unclip_ratio=None, layout_merge_bboxes_mode=None):
    """Reject V3-only layout postprocessing options that PP-DocLayoutV4 does not support."""
    if layout_merge_bboxes_mode is not None:
        raise ValueError("layout_merge_bboxes_mode is not supported for PP-DocLayoutV4")
    if layout_unclip_ratio is not None:
        unclip = np.asarray(layout_unclip_ratio)
        if unclip.size == 0 or not np.all(unclip == 1):
            raise ValueError("layout_unclip_ratio is not supported for PP-DocLayoutV4")


def infer(
    compiled_model,
    image,
    threshold=0.5,
    layout_shape_mode="auto",
    *,
    layout_unclip_ratio=None,
    layout_merge_bboxes_mode=None,
):
    validate_infer_options(
        layout_unclip_ratio=layout_unclip_ratio,
        layout_merge_bboxes_mode=layout_merge_bboxes_mode,
    )
    outputs = compiled_model({"pixel_values": preprocess(image)})
    return postprocess(outputs, image, threshold, layout_shape_mode)
