import ast
from pathlib import Path

import numpy as np
import pytest

from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL
from paddleocr_vl_openvino.pp_doclayoutv4.inference import (
    OUTPUT_NAMES,
    _remove_cycles,
    decode_geometry,
    decode_reading_order,
    postprocess,
    preprocess,
)


def sample_outputs():
    logits = np.full((1, 3, 25), -20, dtype=np.float32)
    logits[0, 0, 22] = 5
    logits[0, 1, 21] = 4
    logits[0, 2, 17] = 3
    box = [0.5, 0.5, 0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]
    successor = np.full((1, 3, 3), -1, dtype=np.float32)
    successor[0, 2, 0] = 1
    successor[0, 0, 1] = 1
    return {
        "logits": logits,
        "pred_boxes": np.array([[box, box, box]], dtype=np.float32),
        "relative_order_logits": np.zeros((1, 3, 3), dtype=np.float32),
        "successor_order_logits": successor,
        "warp_logits": np.zeros((1, 88), dtype=np.float32),
    }


def test_preprocessing_converts_bgr_and_scales():
    image = np.full((20, 30, 3), [10, 20, 30], dtype=np.uint8)
    tensor = preprocess(image)
    assert tensor.shape == (1, 3, 800, 800)
    np.testing.assert_allclose(tensor[0, :, 0, 0], np.array([30, 20, 10]) / 255, atol=1e-7)
    with pytest.raises(ValueError, match="uint8 BGR"):
        preprocess(image.astype(np.float32))


def test_postprocess_preserves_reading_order_and_quadrilaterals():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    result = postprocess(sample_outputs(), image)
    assert [box["label"] for box in result["boxes"]] == ["paragraph_title", "text", "table"]
    assert [box["order"] for box in result["boxes"]] == [1, 2, 3]
    assert result["boxes"][0]["coordinate"] == [30, 20, 90, 60]
    assert result["boxes"][0]["polygon_points"] == [[30, 20], [90, 20], [90, 60], [30, 60]]
    np.testing.assert_allclose(result["warp_params"], [0, 0.25, 0, 0, 0], atol=1e-6)


def test_per_class_threshold_and_rectangular_output():
    result = postprocess(sample_outputs(), np.zeros((80, 120, 3), dtype=np.uint8),
                         threshold={17: 0.96}, layout_shape_mode="rect")
    assert [box["label"] for box in result["boxes"]] == ["text", "table"]
    assert all("polygon_points" not in box for box in result["boxes"])


def test_cycles_drop_weakest_successor_edge():
    edges = {(0, 1): 3.0, (1, 2): 2.0, (2, 0): 1.0}
    assert _remove_cycles(3, edges) == [(0, 1), (1, 2)]
    successor = np.full((3, 3), -1.0)
    for edge, score in edges.items():
        successor[edge] = score
    assert decode_reading_order(np.zeros((3, 3)), successor).tolist() == [0, 1, 2]


def test_geometry_decodes_raw_logits_and_rejects_old_ir():
    raw = np.zeros((1, 88), dtype=np.float32)
    raw[0, 4:6] = [0.1, -0.2]
    np.testing.assert_allclose(decode_geometry(raw)[0], [4.5, 0.25, -9, 0, 0], atol=1e-6)
    with pytest.raises(ValueError, match="supplied V4 converter"):
        decode_geometry(np.zeros((1, 5)))


def test_v4_requires_explicit_ir_without_falling_back_to_v3(monkeypatch, tmp_path):
    monkeypatch.setattr(PaddleOCRVL, "_download_layout_model", lambda self: pytest.fail("unexpected V3 download"))
    with pytest.raises(ValueError, match="explicit layout_model_path"):
        PaddleOCRVL(layout_model_type="v4")
    for blank in ("", "   "):
        with pytest.raises(ValueError, match="explicit layout_model_path"):
            PaddleOCRVL(layout_model_type="v4", layout_model_path=blank)
    missing = tmp_path / "model.xml"
    missing.touch()
    with pytest.raises(FileNotFoundError, match="XML and BIN"):
        PaddleOCRVL(layout_model_type="v4", layout_model_path=str(missing))


def test_v3_remains_default_and_v4_can_be_disabled(monkeypatch, tmp_path):
    vlm = tmp_path / "vlm"
    vlm.mkdir()
    for name in ("vision.xml", "llm_stateful.xml", "llm_embd.xml"):
        (vlm / name).touch()
    monkeypatch.setattr(PaddleOCRVL, "_load_vlm_model", lambda self, **kwargs: None)
    monkeypatch.setattr(PaddleOCRVL, "_load_layout_model", lambda self: None)
    monkeypatch.setattr(PaddleOCRVL, "_download_layout_model", lambda self: "default-v3.xml")
    default = PaddleOCRVL(vlm_model_path=str(vlm))
    assert default.layout_model_type == "v3"
    assert default.layout_model_path == "default-v3.xml"
    assert default.merge_layout_blocks is True
    disabled = PaddleOCRVL(vlm_model_path=str(vlm), layout_model_type="v4", layout_model_path="", use_layout_detection=False)
    assert disabled.layout_model_path is None
    assert disabled.merge_layout_blocks is False


def test_v4_rejects_zero_unclip_ratio_through_process_cv():
    pipeline = PaddleOCRVL.__new__(PaddleOCRVL)
    pipeline.layout_model_type = "v4"
    pipeline.use_layout_detection = True
    pipeline.layout_compiled_model = lambda inputs: pytest.fail("should reject before inference")
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    for bad_ratio in (0, 0.0, [], [1.0, 1.5]):
        with pytest.raises(ValueError, match="layout_unclip_ratio is not supported"):
            pipeline._process_cv(
                image,
                input_path=None,
                page_index=0,
                use_layout_detection=True,
                layout_unclip_ratio=bad_ratio,
            )


def test_v4_converter_and_runtime_output_names_match():
    converter_path = Path(__file__).resolve().parents[1] / "model_convert" / "ov_doclayoutv4_convert.py"
    tree = ast.parse(converter_path.read_text(encoding="utf-8"))
    converter_outputs = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "OUTPUT_NAMES":
                    converter_outputs = ast.literal_eval(node.value)
    assert converter_outputs == OUTPUT_NAMES


def test_v4_rejects_ir_without_raw_geometry_logits():
    class Output:
        def get_names(self):
            return {"warp_params"}

    class Model:
        outputs = (Output(),)

    class Core:
        def read_model(self, path):
            return Model()

    pipeline = PaddleOCRVL.__new__(PaddleOCRVL)
    pipeline.layout_model_type = "v4"
    pipeline.layout_model_path = "old.xml"
    pipeline.core = Core()
    with pytest.raises(ValueError, match="ov_doclayoutv4_convert.py"):
        pipeline._load_layout_model()


def test_gradio_passes_v4_configuration(monkeypatch):
    import gradio_server

    captured = {}
    monkeypatch.setattr(gradio_server, "PaddleOCRVL", lambda **kwargs: captured.update(kwargs))
    response = gradio_server.initialize_pipeline("v4.xml", "vlm", "GPU", "GPU", False, False, False, False, "v4")
    assert "成功" in response
    assert captured["layout_model_type"] == "v4"
    assert captured["layout_model_path"] == "v4.xml"
    assert captured["merge_layout_blocks"] is False
