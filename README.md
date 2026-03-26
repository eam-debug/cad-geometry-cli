# CAD Geometry Analysis CLI

Analyze 3D CAD model geometry using CNN-based classification (MVCNN, YOLO-inspired, or a custom PyTorch model).

## Installation

```bash
pip install -r requirements.txt
```

**STEP file support** (optional) requires pythonocc-core, which is only available via conda:

```bash
conda install -c conda-forge pythonocc-core
```

## Usage

```bash
python main.py --input model.stl --model mvcnn
```

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--input`, `-i` | *(required)* | Path to `.stl`, `.obj`, or `.step` file |
| `--model`, `-m` | `mvcnn` | Model name (`mvcnn`, `yolo`) or path to a `.pt` file |
| `--weights`, `-w` | — | Path or URL to pretrained weights (`.pt`/`.pth`) |
| `--output-format`, `-f` | `text` | Output format: `text` or `json` |
| `--device` | `cpu` | Inference device: `cpu` or `cuda` |
| `--num-classes` | `10` | Number of output classes |
| `--views` | `12` | Number of views to render (MVCNN only) |
| `--image-size` | `224` | Rendered image resolution in pixels |
| `--save-renders DIR` | — | Save rendered view images to DIR |
| `--verbose`, `-v` | — | Show all class confidence scores |
| `--quiet`, `-q` | — | Suppress log output |

### Examples

```bash
# JSON output with CUDA
python main.py --input part.stl --model mvcnn --output-format json --device cuda

# YOLO model, save renders, verbose
python main.py --input gear.obj --model yolo --save-renders ./renders --verbose

# Custom pretrained weights
python main.py --input housing.stl --model mvcnn --weights ./weights/mvcnn_modelnet40.pt
```

## Project Structure

```
cad-geometry-cli/
├── main.py               # CLI entry point (argparse only)
├── models/
│   ├── __init__.py       # Model registry and get_model() factory
│   ├── base.py           # BaseGeometryModel ABC
│   ├── mvcnn.py          # Multi-View CNN (ResNet-18 backbone)
│   └── yolo_geometry.py  # YOLO-inspired single-view CNN
├── preprocessing/
│   ├── loader.py         # load_mesh() — STL/OBJ/STEP dispatch
│   ├── validator.py      # validate_mesh(), normalize_mesh()
│   ├── renderer.py       # render_views() — matplotlib 3D → RGB images
│   └── voxelizer.py      # mesh_to_voxel_grid(), mesh_to_point_cloud()
├── inference/
│   ├── pipeline.py       # run_inference() — end-to-end pipeline
│   └── formatter.py      # InferenceResult, build_result(), format_output()
└── tests/
    ├── conftest.py        # Shared fixtures (tetrahedron mesh, mock model)
    ├── test_loader.py
    ├── test_validator.py
    ├── test_renderer.py
    ├── test_voxelizer.py
    ├── test_models.py
    ├── test_formatter.py
    └── test_pipeline.py   # Integration tests (CLI + full pipeline)
```

## Models

### MVCNN
Renders N views of the mesh (default 12), encodes each with a shared ResNet-18 backbone, then aggregates features via element-wise max pooling before a classification head. Input shape: `(N, 3, H, W)`.

### YOLOGeometry
Takes the canonical isometric view only. Uses a Darknet-style backbone (alternating 3×3 and 1×1 conv blocks) with global average pooling. Faster inference than MVCNN. Input shape: `(1, 3, H, W)`.

### Custom Model
Pass a path to a `.pt` file containing a serialised `BaseGeometryModel` subclass:

```bash
python main.py --input model.stl --model ./my_model.pt
```

## Running Tests

```bash
# All tests
python -m pytest

# Single test
python -m pytest tests/test_models.py::test_mvcnn_forward_12_views

# With coverage
python -m pytest --cov=. --cov-report=term-missing
```
