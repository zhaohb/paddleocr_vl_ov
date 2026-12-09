"""
PaddleOCR-VL 模型模块
"""

SUPPORTED_LAYOUT_MODEL_TYPES = ("v3", "v4")
SUPPORTED_VLM_MODEL_VERSIONS = ("1.5", "1.8")


def default_merge_layout_blocks(layout_model_type: str) -> bool:
    """Return the default block-merging policy for a layout model type."""
    return layout_model_type != "v4"


__all__ = [
    "SUPPORTED_LAYOUT_MODEL_TYPES",
    "SUPPORTED_VLM_MODEL_VERSIONS",
    "default_merge_layout_blocks",
]


