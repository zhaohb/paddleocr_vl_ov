import importlib
import json
from pathlib import Path

import pytest

from paddleocr_vl_openvino.paddleocr_vl.ov_paddleocr_vl import resolve_vlm_ir_stems
from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL


def make_ir(directory, *, vision="vision", llm="llm_stateful"):
    directory.mkdir()
    for name in (vision, "vision_mlp", "llm_embd", llm):
        for ext in ("xml", "bin"):
            (directory / f"{name}.{ext}").touch()
    (directory / "config.json").write_text(json.dumps({"model_type": "paddleocr_vl"}), encoding="utf-8")
    for name in ("configuration_paddleocr_vl.py", "tokenizer_config.json", "tokenizer.json"):
        (directory / name).touch()
    return directory


def test_18_requires_explicit_path_before_any_download(monkeypatch):
    monkeypatch.setattr(PaddleOCRVL, "_download_layout_model", lambda self: pytest.fail("unexpected layout download"))
    monkeypatch.setattr(PaddleOCRVL, "_download_vlm_model", lambda self: pytest.fail("unexpected 1.5 download"))
    with pytest.raises(ValueError, match="explicit converted vlm_model_path"):
        PaddleOCRVL(vlm_model_version="1.8")
    with pytest.raises(ValueError, match="explicit converted vlm_model_path"):
        PaddleOCRVL(vlm_model_version="1.8", vlm_model_path="   ")


def test_18_rejects_incomplete_ir_before_default_v3_layout_download(monkeypatch, tmp_path):
    ir = make_ir(tmp_path / "ir")
    (ir / "vision_mlp.bin").unlink()
    monkeypatch.setattr(PaddleOCRVL, "_download_layout_model", lambda self: pytest.fail("unexpected 1.5/V3 download"))
    monkeypatch.setattr(PaddleOCRVL, "_download_vlm_model", lambda self: pytest.fail("unexpected 1.5 download"))
    with pytest.raises(FileNotFoundError, match="vision_mlp.bin"):
        PaddleOCRVL(vlm_model_version="1.8", vlm_model_path=str(ir))


def test_resolve_vlm_ir_stems_variants():
    assert resolve_vlm_ir_stems() == ("vision", "llm_stateful")
    assert resolve_vlm_ir_stems(vision_int8_quant=True, llm_int8_compress=True) == ("vision_int8", "llm_stateful_int8")
    assert resolve_vlm_ir_stems(llm_int4_compress=True, llm_int8_compress=True) == ("vision", "llm_stateful_int4")


def test_18_rejects_incomplete_ir_without_fallback(monkeypatch, tmp_path):
    ir = make_ir(tmp_path / "ir")
    (ir / "vision_mlp.bin").unlink()
    monkeypatch.setattr(PaddleOCRVL, "_download_vlm_model", lambda self: pytest.fail("unexpected 1.5 download"))
    with pytest.raises(FileNotFoundError, match="vision_mlp.bin"):
        PaddleOCRVL(layout_model_type="v4", use_layout_detection=False,
                    vlm_model_version="1.8", vlm_model_path=str(ir))


def test_18_validates_selected_compressed_variants(monkeypatch, tmp_path):
    ir = make_ir(tmp_path / "ir", vision="vision_int8", llm="llm_stateful_int8")
    monkeypatch.setattr(PaddleOCRVL, "_download_vlm_model", lambda self: pytest.fail("unexpected 1.5 download"))
    monkeypatch.setattr(PaddleOCRVL, "_load_vlm_model", lambda self, **kwargs: None)
    pipeline = PaddleOCRVL(layout_model_type="v4", use_layout_detection=False,
                           vlm_model_version="1.8", vlm_model_path=str(ir),
                           llm_int8_compress=True, vision_int8_quant=True)
    assert pipeline.vlm_model_path == str(ir)
    assert pipeline.vlm_model_version == "1.8"
    with pytest.raises(FileNotFoundError, match="llm_stateful_int4"):
        PaddleOCRVL(layout_model_type="v4", use_layout_detection=False,
                    vlm_model_version="1.8", vlm_model_path=str(ir),
                    llm_int4_compress=True, vision_int8_quant=True)


def test_18_rejects_wrong_model_configuration(tmp_path):
    ir = make_ir(tmp_path / "ir")
    (ir / "config.json").write_text('{"model_type": "different"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a paddleocr_vl configuration"):
        PaddleOCRVL(layout_model_type="v4", use_layout_detection=False,
                    vlm_model_version="1.8", vlm_model_path=str(ir))


def test_legacy_default_still_downloads_15(monkeypatch):
    monkeypatch.setattr(PaddleOCRVL, "_download_layout_model", lambda self: "layout.xml")
    monkeypatch.setattr(PaddleOCRVL, "_download_vlm_model", lambda self: "default-15")
    monkeypatch.setattr(PaddleOCRVL, "_load_layout_model", lambda self: None)
    monkeypatch.setattr(PaddleOCRVL, "_load_vlm_model", lambda self, **kwargs: None)
    pipeline = PaddleOCRVL()
    assert pipeline.vlm_model_version is None
    assert pipeline.vlm_model_path == "default-15"


def test_converter_patches_checkpoint_safely(monkeypatch, tmp_path):
    converter_dir = Path(__file__).resolve().parents[1] / "model_convert"
    monkeypatch.syspath_prepend(str(converter_dir))
    converter = importlib.import_module("ov_model_convert")
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir()
    target = model_dir / "modeling_paddleocr_vl.py"
    target.write_text("original", encoding="utf-8")
    converter.patch_modeling_file(model_dir)
    assert (model_dir / "modeling_paddleocr_vl.py.bak").read_text(encoding="utf-8") == "original"
    assert target.read_bytes() == (converter_dir / target.name).read_bytes()
    converter.patch_modeling_file(model_dir)
    target.write_text("new edits", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Backup already exists"):
        converter.patch_modeling_file(model_dir)
    assert target.read_text(encoding="utf-8") == "new edits"


def test_gradio_passes_18_selection(monkeypatch):
    import gradio_server

    captured = {}
    monkeypatch.setattr(gradio_server, "PaddleOCRVL", lambda **kwargs: captured.update(kwargs))
    response = gradio_server.initialize_pipeline("v4.xml", "vlm", "GPU", "GPU", False, False, False, False, "v4", "1.8")
    assert "成功" in response
    assert captured["vlm_model_version"] == "1.8"
    assert captured["vlm_model_path"] == "vlm"
