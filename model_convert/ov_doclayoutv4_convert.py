"""Convert PP-DocLayoutV4 safetensors to the IR used by the V4 pipeline.

The geometry head follows Transformers' PP-DocLayoutV4 implementation:
https://github.com/huggingface/transformers/tree/v5.27.0/src/transformers/models/pp_doclayout_v4
Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc. team, Apache-2.0.
See LICENSES/Apache-2.0.txt.
"""

import argparse
from pathlib import Path

import openvino as ov
import torch
from transformers import AutoModelForObjectDetection

OUTPUT_NAMES = ("logits", "pred_boxes", "relative_order_logits", "successor_order_logits", "warp_logits")


class RawGeometryHead(torch.nn.Module):
    """Return geometry logits for CPU decoding after OpenVINO inference."""

    def __init__(self, original):
        super().__init__()
        self.body = original.body

    def forward(self, features):
        height, width = features.shape[-2:]
        ys = torch.linspace(-1, 1, height, device=features.device, dtype=features.dtype)
        xs = torch.linspace(-1, 1, width, device=features.device, dtype=features.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx, gy]).unsqueeze(0).expand(features.shape[0], -1, -1, -1)
        output = torch.cat([features, coords], dim=1)
        for layer in self.body:
            output = layer(output)
        output = output.flatten(2).float()
        return (output[:, :1].softmax(dim=-1) * output[:, 1:]).sum(-1)


class ExportModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        result = self.model(pixel_values=pixel_values)
        return (result.logits, result.pred_boxes, result.relative_order_logits,
                result.successor_order_logits, result.warp_params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained_model_path", type=Path, required=True)
    parser.add_argument("--ov_model_path", type=Path, required=True, help="Output directory for model.xml and model.bin")
    args = parser.parse_args()

    model = AutoModelForObjectDetection.from_pretrained(args.pretrained_model_path).eval()
    config = model.config
    if (config.model_type != "pp_doclayout_v4" or config.num_labels != 25 or config.num_coords != 10
            or config.deform_kbins != 41 or config.deform_krange != 1.5 or model.model.deform_head is None):
        raise ValueError("Expected PP-DocLayoutV4 with 25 classes, quadrilateral boxes and its geometry head")
    model.model.deform_head = RawGeometryHead(model.model.deform_head).eval()
    with torch.no_grad():
        converted = ov.convert_model(ExportModel(model).eval(), example_input=torch.zeros((1, 3, 800, 800)))
    if len(converted.outputs) != len(OUTPUT_NAMES):
        raise RuntimeError("Unexpected number of PP-DocLayoutV4 outputs")
    converted.input(0).get_tensor().set_names({"pixel_values"})
    for output, name in zip(converted.outputs, OUTPUT_NAMES):
        output.get_tensor().set_names({name})
    args.ov_model_path.mkdir(parents=True, exist_ok=True)
    output = args.ov_model_path / "model.xml"
    ov.save_model(converted, str(output), compress_to_fp16=False)
    print(f"PP-DocLayoutV4 OpenVINO IR saved to {output}")


if __name__ == "__main__":
    main()
