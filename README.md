# PaddleOCR-VL-1.5 / 1.8 OpenVINO

![PaddleOCR-VL APP](./client_app/images/gui.png)

A document understanding pipeline based on OpenVINO for PaddleOCR-VL-1.5 and PaddleOCR-VL-1.8, supporting document layout detection and Vision Language Model (VLM) inference. Automatic downloads use the existing 1.5 models; 1.8 requires an explicitly converted local VLM IR.

## 📋 Table of Contents

- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [PaddleOCR-VL-1.8](#paddleocr-vl-18)
- [PP-DocLayoutV4](#pp-doclayoutv4-experimental)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Model Download](#model-download)
- [Contact](#contact)

## 📁 Project Structure

```
paddleocr_vl_ov/
├── client_app/                     # Desktop GUI client (PySide6) - see client_app/README.md
├── paddleocr_vl_openvino/          # Main package
│   ├── paddleocr_vl/               # VLM model related code
│   │   ├── ov_paddleocr_vl.py     # OpenVINO VLM model implementation
│   │   └── image_processing_paddleocr_vl.py  # Image preprocessing
│   ├── paddleocr_vl_pipeline/      # Pipeline implementation
│   │   └── ov_paddleocr_vl_pipeline.py  # Main Pipeline class
│   ├── pp_doclayoutv2/            # Existing layout detection code
│   │   └── ov_pp_layoutv2_infer.py
│   └── pp_doclayoutv4/            # V4 layout and reading-order decoding
│       └── inference.py
├── ov_pipeline_test.py             # Test script
├── gradio_server.py                # Gradio web interface
├── requirements.txt                # Dependencies list
├── pyproject.toml                  # Package configuration
├── build_wheel.py                  # Build script for whl package
└── README.md                       # This file
```

## 🖥️ Desktop GUI (Optional)

If you want a desktop GUI (task queue + history + settings), see:

- `client_app/README.md`

## 🔧 Installation

### Requirements

- Python 3.10+
- OpenVINO 2025.4+

### Installation Methods

#### Method 1: Install from Wheel Package (Recommended)

The easiest way to install is using the pre-built wheel package:

```bash
# Method 1: Install from GitHub Release (Recommended)
# Direct install from GitHub Release (replace v0.3.0 with the actual release version)
pip install https://github.com/zhaohb/paddleocr_vl_ov/releases/download/v0.3.0/paddleocr_vl_openvino-0.3.0-py3-none-any.whl

# Or download manually from GitHub Releases:
# 1. Visit: https://github.com/opendatalab/PaddleOCR-VL/releases
# 2. Download the .whl file from the latest release
# 3. Install locally:
pip install paddleocr_vl_openvino-0.3.0-py3-none-any.whl

# Method 2: Install from local build
# Build and install from source code:
cd paddleocr_vl_ov
python -m build --wheel
pip install dist/paddleocr_vl_openvino-*.whl
```

This will automatically install all required dependencies.

#### Method 2: Build and Install from Source

1. **Clone the repository**

```bash
git clone <repository_url>
cd paddleocr_vl_ov
```

2. **Build the wheel package**

```bash
# Install build tools
pip install --upgrade setuptools wheel build

# Build the package
python -m build --wheel

# Or use the provided build script
python build_wheel.py
```

3. **Install the built package**

```bash
pip install dist/paddleocr_vl_openvino-*.whl
```

#### Method 3: Install in Development Mode

For development, you can install the package in editable mode:

```bash
# Install in development mode
pip install -e .

# This allows you to modify the code without reinstalling
```

**Note:** When installing from wheel package, all dependencies including OpenVINO will be automatically installed.

## 🚀 Quick Start

### Simplest Usage (Automatic Model Download)

```python
from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL

# Initialize (automatic model download)
pipeline = PaddleOCRVL(
    layout_model_path=None,  # Automatically download layout detection model
    vlm_model_path=None,      # Automatically download VLM model
    vlm_device="GPU", 
    layout_device="CPU",
    layout_precision="fp16",  
    llm_int4_compress=False,  # LLM INT4 quantization compression
    vision_int8_quant=False,  # Vision model INT8 quantization
    llm_int8_compress=False,  # LLM INT8 quantization compression
    llm_int8_quant=False,     # LLM INT8 quantization
)

# Predict
print("Starting recognition...")
output = pipeline.predict("./test_images/paddleocr_vl_demo.png")  

# Process results
for res in output:
    res.print()
    res.save_to_json(save_path="output")
    res.save_to_markdown(save_path="output")
```

**It's that simple!** The default 1.5 models are automatically downloaded from ModelScope on first run, and cached models are used on subsequent runs.

## PaddleOCR-VL-1.8

The 1.8 recognition model keeps the 1.5/1.6 network architecture with updated weights. Download and convert the [official 1.8 checkpoint](https://modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8) using the [1.8 conversion steps](model_convert/README.md#paddleocr-vl-18), or manually download the pre-converted FP16 OpenVINO IR from [aiplayground/PaddleOCR-VL-1.8-ov-fp16](https://modelscope.cn/models/aiplayground/PaddleOCR-VL-1.8-ov-fp16), then explicitly select the resulting IR:

```python
from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL

pipeline = PaddleOCRVL(
    vlm_model_version="1.8",
    vlm_model_path="./models/ov_1_8",
    vlm_device="GPU",
    layout_device="GPU",
)
```

Selecting `"1.8"` requires a non-empty local model path and validates the selected IR variants, configuration, and tokenizer before any default V3/1.5 auto-download. A missing, blank, or incomplete path raises an error instead of downloading 1.5. The selector does not identify the checkpoint from its weights: use the official 1.8 checkpoint when converting. Existing calls without a version retain the 1.5 auto-download behavior. See [PP-DocLayoutV4](#pp-doclayoutv4-experimental) to pair 1.8 with the newer layout model.

## PP-DocLayoutV4 (experimental)

The pipeline can use PP-DocLayoutV4 for layout detection and reading order while retaining the existing VLM inference. V3 remains the default. V4 requires an explicit IR converted with this repository's V4 converter; it will not silently download the default V3 model.

Download the [PP-DocLayoutV4 safetensors checkpoint](https://modelscope.cn/models/PaddlePaddle/PP-DocLayoutV4_safetensors) and convert it as described in [model_convert/README.md](model_convert/README.md#pp-doclayoutv4) (conversion requires a separate environment because V4 uses Transformers 5.27 while the inference package pins Transformers 4.54), or manually download the pre-converted FP32 OpenVINO IR from [aiplayground/PP-DocLayoutV4-ov-fp32](https://modelscope.cn/models/aiplayground/PP-DocLayoutV4-ov-fp32).

Then select V4 in the existing pipeline:

```python
from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL

pipeline = PaddleOCRVL(
    layout_model_type="v4",
    layout_model_path="./models/layout_v4/model.xml",  # or "./models/layout_v4"
    vlm_model_version="1.8",
    vlm_model_path="./models/ov_1_8",
    layout_device="GPU",
    vlm_device="GPU",
)
for result in pipeline.predict("./document.png", max_new_tokens=1024, vlm_batch_size=1):
    result.save_to_json("output")
    result.save_to_markdown("output")
```

Use the repository's [1.8 VLM converter](model_convert/README.md#paddleocr-vl-18) (or the pre-converted IR above) to provide the four-part `vlm_model_path` directory. Leaving `vlm_model_path=None` without selecting 1.8 still downloads the repository's default 1.5 model.

V4 returns quadrilateral points and decoded reading order; `layout_det_res` in the JSON also includes page `warp_params`. The current recognition pipeline crops axis-aligned bounding rectangles and does **not** apply page deformation correction. V4 uses its own decoder rather than V3 NMS; `layout_nms` has no effect, while non-default `layout_unclip_ratio` and `layout_merge_bboxes_mode` are not supported. Set `layout_shape_mode="rect"` if polygons are not needed. `merge_layout_blocks` defaults to `False` for V4 to keep detected blocks separate in reading order (pass `merge_layout_blocks=True` to override).

The Gradio server exposes both the layout model type and VLM version in its configuration tab. Select `1.8`, provide the converted VLM path, and disable INT4/INT8 options for an unquantized IR. For PDF processing, add `--layout-model-type v4 --layout-model-path ./models/layout_v4/model.xml --vlm-model-version 1.8 --vlm-model-path ./models/ov_1_8` to `pdf_ocr.py`; both entry points follow the V4 default with block merging disabled. The optional desktop client still uses V3.

The V4 IR exposes raw geometry logits and the final geometry decoding runs on CPU: on the tested Intel GPU, decoding that head entirely inside the graph did not match the PyTorch reference. The V4 model itself can run on GPU or CPU.

## 📖 Usage

### Quantization & Compression Options

The pipeline supports various quantization and compression options to optimize model size, memory usage, and inference speed:

- **`llm_int4_compress`** (default: `False`): INT4 quantization compression for LLM model. Significantly reduces model size and memory usage, but may slightly affect accuracy.
- **`vision_int8_quant`** (default: `False`): INT8 quantization for Vision model. Balances accuracy and performance.
- **`llm_int8_compress`** (default: `False`): INT8 quantization compression for LLM model. Reduces model size while maintaining good accuracy.
- **`llm_int8_quant`** (default: `False`): INT8 quantization for LLM model. Improves inference speed with minimal accuracy loss.

**Recommendations:**
- For **maximum accuracy**: Set all quantization options to `False` (default)
- For **balanced performance**: Use settings (`vision_int8_quant=True`, `llm_int8_compress=True`, `llm_int8_quant=True`, `llm_int4_compress=False`)
- For **maximum compression**: Use settings (`llm_int4_compress=True`, `llm_int8_quant=True`, `llm_int8_compress=False`) (smallest model size, but may affect accuracy)

### Method 1: Fully Automatic Download (Recommended)

When model paths are set to `None`, models will be automatically downloaded from ModelScope:

```python
from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL

pipeline = PaddleOCRVL(
    layout_model_path=None,  # Automatic download
    vlm_model_path=None,     # Automatic download
    vlm_device="GPU", 
    layout_device="CPU",
    layout_precision="fp16",
    llm_int4_compress=False,  # LLM INT4 quantization compression
    vision_int8_quant=False,  # Vision model INT8 quantization
    llm_int8_compress=False,  # LLM INT8 quantization compression
    llm_int8_quant=False,     # LLM INT8 quantization
)
```

### Method 2: Use Existing Models (No Download)

If models already exist, use them directly:

```python
pipeline = PaddleOCRVL(
    layout_model_path="C:/path/to/existing/model.xml",
    vlm_model_path="C:/path/to/existing/vlm_model",
    vlm_device="GPU", 
    layout_device="CPU",
    llm_int4_compress=False,
    vision_int8_quant=False,
    llm_int8_compress=False,
    llm_int8_quant=False,
)
```

### Complete Example

```python
from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL

# Initialize Pipeline
pipeline = PaddleOCRVL(
    layout_model_path=None,  # Automatically download layout detection model
    vlm_model_path=None,     # Automatically download VLM model
    vlm_device="GPU",        # Use GPU for VLM model
    layout_device="CPU",     # Use CPU for layout detection model
    layout_precision="fp16",
    llm_int4_compress=False,  # LLM INT4 quantization compression (default: False)
    vision_int8_quant=False,  # Vision model INT8 quantization (default: False)
    llm_int8_compress=False,  # LLM INT8 quantization compression (default: False)
    llm_int8_quant=False,     # LLM INT8 quantization (default: False)
)

# Execute prediction
print("Starting recognition...")
output = pipeline.predict("./test_images/paddleocr_vl_demo.png")  

# Process results
for res in output:
    # Print result summary
    res.print()
    
    # Save JSON format results
    res.save_to_json(save_path="output")
    
    # Save Markdown format results
    res.save_to_markdown(save_path="output")
```

## 📚 API Documentation

### `PaddleOCRVL` Class

#### Initialization Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `layout_model_path` | `Optional[str]` | `None` | Layout IR XML or directory. V3 downloads a default if `None`; V4 requires an explicit path. |
| `layout_model_type` | `str` | `"v3"` | Layout model type: `"v3"` or `"v4"`. V4 requires an explicit converted IR path. |
| `vlm_model_path` | `Optional[str]` | `None` | VLM IR directory. The default 1.5 model downloads if `None`; 1.8 requires a local directory. |
| `vlm_model_version` | `Optional[str]` | `None` | VLM version: `"1.5"`, `"1.8"`, or `None` (keeps the existing 1.5 default). Selecting `"1.8"` requires and validates an explicit local IR path before any download. |
| `vlm_device` | `str` | `"CPU"` | VLM model inference device: `"CPU"`, `"GPU"`, `"AUTO"` |
| `layout_device` | `str` | `"CPU"` | Layout detection model inference device: `"CPU"`, `"GPU"`, `"NPU"`, `"AUTO"` |
| `use_layout_detection` | `bool` | `True` | Whether to use layout detection |
| `use_chart_recognition` | `bool` | `False` | Whether to use chart recognition |
| `merge_layout_blocks` | `Optional[bool]` | `None` | Whether to merge layout blocks (defaults to `True` for `"v3"`, `False` for `"v4"`) |
| `markdown_ignore_labels` | `List[str]` | `None` | List of labels to ignore in Markdown output |
| `cache_dir` | `Optional[str]` | `None` | ModelScope model cache directory, uses default cache directory if `None` |
| `layout_precision` | `str` | `"fp16"` | Layout detection model precision selection: currently only `"fp16"` (DocLayoutV3.xml single-file model). This parameter is kept for backward compatibility and will be ignored. |
| `llm_int4_compress` | `bool` | `False` | Enable LLM INT4 quantization compression (significantly reduces model size and memory usage, may slightly affect accuracy) |
| `vision_int8_quant` | `bool` | `False` | Enable Vision model INT8 quantization (balances accuracy and performance) |
| `llm_int8_compress` | `bool` | `False` | Enable LLM INT8 quantization compression (reduces model size, may slightly affect accuracy) |
| `llm_int8_quant` | `bool` | `False` | Enable LLM INT8 quantization (improves inference speed, may slightly affect accuracy) |

#### `predict` Method

```python
def predict(
    self,
    input: Union[str, List[str], np.ndarray, List[np.ndarray]],
    use_layout_detection: Optional[bool] = None,
    layout_threshold: Optional[Union[float, dict]] = None,
    layout_nms: Optional[bool] = None,
    layout_unclip_ratio: Optional[Union[float, tuple]] = None,
    layout_merge_bboxes_mode: Optional[str] = None,
    max_new_tokens: Optional[int] = None,
    vlm_batch_size: int = 8,
    early_stop_ratio: float = 0.0,
    **kwargs,
) -> List[PaddleOCRVLResult]
```

**Parameter Description:**

- `input`: Input image (file path, list of paths, numpy array, or list of numpy arrays)
- `use_layout_detection`: Whether to use layout detection (overrides initialization setting)
- `layout_threshold`: Layout detection threshold (float or dict, dict format: `{category_id: threshold}`)
- `layout_nms`: Whether to use NMS for deduplication
- `layout_unclip_ratio`: Layout box expansion ratio (float or tuple `(w_ratio, h_ratio)`)
- `layout_merge_bboxes_mode`: Layout box merge mode (`"union"`, `"large"`, `"small"`)
- `max_new_tokens`: Maximum number of tokens to generate for VLM
- `vlm_batch_size`: Number of image blocks processed in a single VLM batch (default: `8`). Increasing this can speed up inference for documents with many blocks, at the cost of higher memory usage.
- `early_stop_ratio`: Batch early-termination ratio (default: `0.0`, disabled). When set to a value such as `0.7`, the batch loop will stop and flush remaining results once 70% of the current batch's slots have finished, reducing tail-latency on uneven batches.

**Return Value:**

Returns `List[PaddleOCRVLResult]`, each result contains:
- `parsing_res_list`: Parsing result list (`PaddleOCRVLBlock` objects)
- `input_path`: Input image path
- `json`: JSON format result
- `img`: Visualization image
- `markdown`: Markdown format result

#### `PaddleOCRVLResult` Class Methods

- `print()`: Print result summary
- `save_to_json(save_path)`: Save JSON format results
- `save_to_img(save_path)`: Save visualization image
- `save_to_markdown(save_path)`: Save Markdown format results

## 📥 Model Download

### Automatic Download (Recommended)

Models will be automatically downloaded from ModelScope on first use, no manual operation required.

### Manual Download

If you need to manually download models, you can use the following methods:

#### PaddleOCR-VL-1.8 (VLM)

This repository does not automatically download a 1.8 IR. Either convert the [official 1.8 checkpoint](https://modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8) via the [conversion steps](model_convert/README.md#paddleocr-vl-18), or manually download the pre-converted FP16 OpenVINO IR from [aiplayground/PaddleOCR-VL-1.8-ov-fp16](https://modelscope.cn/models/aiplayground/PaddleOCR-VL-1.8-ov-fp16):

```bash
python -c "from modelscope import snapshot_download; snapshot_download('aiplayground/PaddleOCR-VL-1.8-ov-fp16', local_dir='./models/ov_1_8')"
```

Then set `vlm_model_version="1.8"` and `vlm_model_path="./models/ov_1_8"`.

#### PP-DocLayoutV4 (Layout)

This repository does not automatically download a V4 IR. Either convert the [official V4 safetensors checkpoint](https://modelscope.cn/models/PaddlePaddle/PP-DocLayoutV4_safetensors) via the [V4 conversion steps](model_convert/README.md#pp-doclayoutv4), or manually download the pre-converted FP32 OpenVINO IR from [aiplayground/PP-DocLayoutV4-ov-fp32](https://modelscope.cn/models/aiplayground/PP-DocLayoutV4-ov-fp32):

```bash
python -c "from modelscope import snapshot_download; snapshot_download('aiplayground/PP-DocLayoutV4-ov-fp32', local_dir='./models/layout_v4')"
```

Then set `layout_model_type="v4"` and `layout_model_path="./models/layout_v4/model.xml"` (or `"./models/layout_v4"`).

#### PaddleOCR-VL-1.5-ov (Layout + VLM)

Both the layout model and the VLM model are provided under the same ModelScope repository:

**ModelScope**: [PaddleOCR-VL-1.5-ov](https://www.modelscope.cn/models/zhaohb/PaddleOCR-VL-1.5-ov)

Repository structure (subdirectories):

- **Layout (DocLayoutV3-ov)**: `PP-DoclayoutV3-ov/DocLayoutV3.xml`
  - Currently only a single-file model is provided (**no precision variants**)
  - The `layout_precision` parameter is kept for backward compatibility and will be ignored
- **VLM (PaddleOCR-VL-1.5-ov)**: `PaddleOCR-VL-1.5-ov/` (contains `vision.xml`, `llm_stateful.xml`, `llm_embd.xml`, etc.)

```bash
# Using ModelScope SDK
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('zhaohb/PaddleOCR-VL-1.5-ov')"
```

After downloading, set:

- `layout_model_path` to `.../PP-DoclayoutV3-ov/DocLayoutV3.xml` (or the `PP-DoclayoutV3-ov` directory)
- `vlm_model_path` to `.../PaddleOCR-VL-1.5-ov` (directory)

**Windows note:** ModelScope may warn about failing to create symbolic links. This does not affect usage; use the real cache directory path printed in logs.

### Model Caching

Downloaded models are cached in ModelScope's default cache directory (usually `~/.cache/modelscope/hub`). Subsequent runs will directly use cached models without re-downloading.

You can specify a custom cache directory using the `cache_dir` parameter:

```python
pipeline = PaddleOCRVL(
    layout_model_path=None,
    vlm_model_path=None,
    cache_dir="./models_cache",  # Custom cache directory
    vlm_device="GPU",
    layout_device="CPU",
    llm_int4_compress=False,
    vision_int8_quant=False,
    llm_int8_compress=False,
    llm_int8_quant=False,
)
```

### PDF OCR Script

The `pdf_ocr.py` script provides a cross-page dynamic batching OCR pipeline for PDF files. It converts each PDF page to an image and processes them through the PaddleOCR-VL pipeline.

Install its PDF dependency with `pip install PyMuPDF`.

**Basic usage:**

```bash
# Minimal – process a PDF with default settings
python pdf_ocr.py --pdf input.pdf

# Specify output directory and rendering DPI
python pdf_ocr.py --pdf input.pdf --output pdf_output --dpi 150

# Use GPU for VLM, CPU for layout detection
python pdf_ocr.py --pdf input.pdf --device GPU --layout-device CPU

# Tune batch size and enable early-stop
python pdf_ocr.py --pdf input.pdf --vlm-batch-size 40 --early-stop-ratio 0.7
```

**Key arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--pdf` | *(required)* | Input PDF file path |
| `--output` | `pdf_output` | Output directory |
| `--dpi` | `100` | PDF rendering DPI |
| `--device` | `GPU` | VLM inference device (`CPU`/`GPU`/`AUTO`) |
| `--layout-device` | `CPU` | Layout detection device (`CPU`/`GPU`/`NPU`/`AUTO`) |
| `--vlm-batch-size` | `40` | VLM batch size (number of blocks per batch) |
| `--max-new-tokens` | `1024` | Maximum tokens to generate per block |
| `--window-pages` | `10` | Pages per processing window (`0` = all pages at once) |
| `--early-stop-ratio` | `0.0` | Batch early-termination ratio (`0` = disabled, e.g. `0.7` stops when 70% of a batch is done) |
| `--layout-model-path` | `None` | Layout model path (auto-download for `v3` if `None`; required for `v4`) |
| `--layout-model-type` | `v3` | Layout model type (`v3` or `v4`); V4 requires `--layout-model-path` |
| `--vlm-model-path` | `None` | VLM model path (auto-download for `1.5` if `None`; required for `1.8`) |
| `--vlm-model-version` | `None` | VLM version (`1.5` or `1.8`); 1.8 requires `--vlm-model-path` |
| `--layout-threshold` | `0.4` | Layout detection confidence threshold |

Results are saved under `<output>/<pdf_stem>/results/` as per-page `.json` and `.md` files.

### Gradio Server

We provide an interactive Gradio web interface for easy document understanding. Launch the server with:

```bash
python gradio_server.py
```

The server will start at `http://localhost:7860` and automatically open in your browser.

**Usage:**

1. Go to the "Pipeline 配置" tab to initialize the pipeline
2. Upload an image in the "文档识别" tab
3. Configure parameters (layout detection threshold, max tokens, etc.)
4. Click "开始识别" to process the image
5. View results in multiple formats (Markdown, JSON, visualization)


## 📧 Contact

For questions or suggestions, please submit an Issue or Pull Request.
