# Intelligent Image Super Resolution System

## Overview
CPU-based intelligent image super resolution system using PyTorch with smart image type routing.

## Project Structure

```
image-upscaller/
├── AGENTS.md
├── requirements.txt
├── image_classifier.py      # Image type detection using OpenCV heuristics
├── upscaling/
│   ├── __init__.py
│   ├── base.py              # Base upscaler interface
│   ├── esrgan.py            # ESRGAN for natural images
│   ├── interpolation.py     # Bicubic/Lanczos for text/logos
│   ├── srcnn.py             # SRCNN fallback
│   └── face_enhancer.py     # Face enhancement
├── post_processing.py       # Sharpening, denoising
├── main.py                  # Main pipeline
└── demo.py                  # Demo script
```

## Image Classification (OpenCV Heuristics)

Method: Analyze image characteristics to determine type:
- **Photos**: High color variance, smooth gradients, organic shapes
- **Text/Logos**: High edge density, low unique colors, sharp transitions
- **Graphics**: High saturation, geometric shapes, reduced colors
- **Faces**: Skin tone detection, elliptical regions

## Upscaling Methods

| Image Type | Primary Method | Fallback |
|-----------|---------------|----------|
| Photos | ESRGAN | SRCNN |
| Text/Logos | Lanczos + Edge Enhancement | Bicubic |
| Graphics | Lanczos | SRCNN |
| Faces | Face Enhancer | ESRGAN |

## Post-Processing

- Sharpening: Unsharp mask filter
- Denoising: Non-local means or bilateral filter
- Optional: Color correction, contrast adjustment

## Usage

```python
from main import ImageSuperResolution

isr = ImageSuperResolution(scale_factor=2)
result = isr.upscale("input.jpg", output_path="output.jpg")
```

## Batch Processing

```python
from main import ImageSuperResolution

isr = ImageSuperResolution(scale_factor=2)
results = isr.batch_upscale(["img1.jpg", "img2.jpg"], output_dir="output/")
```

## Optimization

- All models run on CPU only
- Batch inference supported
- Memory-efficient with chunked processing for large images
- Lazy model loading (load on first use)