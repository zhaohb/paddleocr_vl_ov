## Manually convert to OpenVINO IR

### PaddleOCR_VL model
This folder contains scripts to convert a PaddleOCR-VL checkpoint into OpenVINO IR. The converter also supports the 1.8 checkpoint, which keeps the 1.5/1.6 recognition architecture. See [PaddleOCR-VL-1.8](#paddleocr-vl-18) for complete steps.

#### Step 1: Replace the Hugging Face `modeling_*.py`

Use the optimized implementation from this repo to overwrite the modeling file in your downloaded HF model directory.

##### Windows (PowerShell)

```powershell
copy .\modeling_paddleocr_vl.py "<PaddleOCR-VL model path>\modeling_paddleocr_vl.py"
```

##### Linux/macOS

```bash
cp ./modeling_paddleocr_vl.py "<PaddleOCR-VL model path>/modeling_paddleocr_vl.py"
```

#### Step 2: Run the conversion script

##### Windows (PowerShell)

```powershell
python .\ov_model_convert.py `
  --pretrained_model_path ..\test\PaddleOCR-VL `
  --ov_model_path ..\test\ov_paddleocr_vl_model
```

##### Linux

```bash
python ./ov_model_convert.py \
  --pretrained_model_path ../test/PaddleOCR-VL \
  --ov_model_path ../test/ov_paddleocr_vl_model
```

### PaddleOCR-VL-1.8

From the repository root, using the main project environment, download the official 1.8 checkpoint and convert it:

```bash
python -c "from modelscope import snapshot_download; snapshot_download('PaddlePaddle/PaddleOCR-VL-1.8', revision='401692b7da8d1ee35b2c2b68f2dc87582e01a634', local_dir='models/pretrained_1_8')"
python model_convert/ov_model_convert.py --pretrained_model_path models/pretrained_1_8 --ov_model_path models/ov_1_8 --patch_modeling
```

`--patch_modeling` replaces the checkpoint's modeling file with the repository's conversion-compatible version, preserving the original as `modeling_paddleocr_vl.py.bak`. Repeating the command is safe when the patched file is unchanged; if an existing backup and a different modeling file are found, conversion stops instead of overwriting them. The converter creates the output directory and writes `vision`, `vision_mlp`, `llm_embd`, and `llm_stateful` XML/BIN pairs plus configuration and tokenizer files. Without compression flags it does not apply INT4/INT8 quantization.

Use `vlm_model_version="1.8"` and `vlm_model_path="models/ov_1_8"` when constructing the pipeline. The version selector validates the required files, but cannot determine the checkpoint version from the IR weights; make sure the source checkpoint is 1.8.

### PP-DocLayout model

This section shows how to convert a PP-DocLayout Paddle model to OpenVINO IR.

#### DocLayout Step 1: Download the model

First, download the corresponding model.

#### DocLayout Step 2: Install Paddle2ONNX

```bash
pip install paddle2onnx
```

#### DocLayout Step 3: Convert Paddle model to ONNX

Convert the Paddle layout model to an ONNX model using the following command:

```bash
paddle2onnx --model_dir PP-DocLayoutV3 \
            --model_filename inference.json \
            --params_filename inference.pdiparams \
            --save_file PP-DocLayoutV3.onnx
```

#### DocLayout Step 4: Convert ONNX to OpenVINO IR

Then convert the ONNX model to OpenVINO IR:

```bash
ovc PP-DocLayoutV3.onnx --output_model DocLayoutV3.xml
```

### PP-DocLayoutV4

V4 uses a different architecture and output format from V3. Download the official safetensors checkpoint into a local directory, for example using ModelScope from the main project environment:

```bash
python -c "from modelscope import snapshot_download; snapshot_download('PaddlePaddle/PP-DocLayoutV4_safetensors', revision='e2c64a91592781c31736a7b78914738c019bdf9e', local_dir='models/pretrained_layout_v4')"
```

Use a **separate conversion environment**: the V4 model requires Transformers 5.27, while the inference package pins Transformers 4.54. From the repository root on Windows:

```powershell
python -m venv .venv-v4-export
.\.venv-v4-export\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
.\.venv-v4-export\Scripts\python.exe -m pip install transformers==5.27.0 openvino==2026.5.0
.\.venv-v4-export\Scripts\python.exe .\model_convert\ov_doclayoutv4_convert.py --pretrained_model_path .\models\pretrained_layout_v4 --ov_model_path .\models\layout_v4
```

On Linux or macOS, use `.venv-v4-export/bin/python` in place of the Windows executable. Conversion writes `model.xml` and `model.bin` with FP32 weights; it does not perform INT4/INT8 quantization. The generated IR exposes `warp_logits` instead of the original decoded `warp_params`: the pipeline decodes them on CPU to avoid a GPU graph-decoding discrepancy observed on the tested Intel Arc 140V. Use this converter's IR with `layout_model_type="v4"`; an unmodified V4 export is not interchangeable.

The V4 processor is implemented inside the inference package and does not require Transformers 5.27 at runtime. Page deformation correction is not applied by the current pipeline; see the [V4 usage notes](../README.md#pp-doclayoutv4-experimental).


