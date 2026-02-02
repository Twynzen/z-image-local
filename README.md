# Z-Image-Turbo Dashboard

A complete image generation dashboard for **Z-Image-Turbo GGUF**, optimized for RTX 3070 (8GB VRAM).

Z-Image-Turbo is a 6 billion parameter diffusion model from Tongyi-MAI (Alibaba) that generates high-quality images in just **8 inference steps** using the S3-DiT (Scalable Single-Stream Diffusion Transformer) architecture.

## Features

- **Fast Generation**: 8-step inference with distilled model
- **Memory Efficient**: GGUF quantization (8 variants from Q3_K_S to Q8_0)
- **Configurable Variants**: Switch GGUF quantization via environment variable
- **torch.compile Support**: Optional up to 60% faster inference
- **Gradio Dashboard**: Full-featured web interface with 5 tabs
- **Preset System**: Save and load generation configurations
- **Metadata Embedding**: PNG files with embedded generation parameters
- **Automatic Downloads**: HuggingFace model downloader

## Requirements

- **GPU**: NVIDIA RTX 3070 or equivalent (8GB+ VRAM)
- **CUDA**: 12.6+ recommended
- **Python**: 3.10+
- **Disk Space**: ~13 GB for models (varies by GGUF variant)

## Installation

### 1. Clone and setup environment

```bash
git clone <repository-url>
cd z-image-local

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### 2. Install PyTorch with CUDA 12.6

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** diffusers >= 0.36.0 includes ZImagePipeline in the stable release.
> For the latest features, you can optionally install from source:
> `pip install git+https://github.com/huggingface/diffusers`

### 4. Configure environment (optional)

```bash
# Optimized CUDA kernels
export DIFFUSERS_GGUF_CUDA_KERNELS=true

# Memory allocation tuning
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:464

# Switch GGUF variant (default: Q4_K_S)
export ZIMAGE_GGUF_VARIANT=Q4_K_S

# Enable torch.compile for faster inference (experimental)
export ZIMAGE_TORCH_COMPILE=true
```

## Quick Start

### 1. Launch the dashboard

```bash
python app.py
```

### 2. Open in browser

Navigate to `http://localhost:7860`

### 3. Download models

Click "Download Models" in the Settings tab (first-time setup).

### 4. Initialize pipeline

Click "Initialize Pipeline" to load the model.

### 5. Generate images

Enter a prompt and click "Generate Image"!

## Model Architecture

Z-Image-Turbo uses **S3-DiT** (Single-Stream Diffusion Transformer):

| Component | Details |
|-----------|---------|
| Architecture | S3-DiT (single-stream) |
| Parameters | 6 billion |
| Text Encoder | Qwen3 4B (replaces CLIP/T5) |
| VAE | FLUX.1 compatible |
| Inference Steps | 8 NFEs optimal |
| License | Apache 2.0 |

### Key Innovations

- **Single-Stream Processing**: Concatenates text, visual semantic, and VAE image tokens in one unified stream
- **Decoupled-DMD**: Separates CFG Augmentation from Distribution Matching during distillation
- **DMDR**: Combines DMD with Reinforcement Learning for better semantic alignment

## GGUF Quantization Options

Switch variants with `ZIMAGE_GGUF_VARIANT` environment variable. For 8GB VRAM, Q4_K_S offers optimal balance:

| Variant | Size | VRAM Est. | Quality | Recommendation |
|---------|------|-----------|---------|----------------|
| Q3_K_S | 3.79 GB | ~5 GB | 60-70% | Minimum viable |
| Q3_K_M | 4.12 GB | ~5.5 GB | 65-75% | Extra headroom |
| **Q4_K_S** | **4.66 GB** | **~7 GB** | **85-90%** | **Recommended (default)** |
| Q4_K_M | 4.98 GB | ~7.5 GB | 85-90% | For LoRAs |
| Q5_K_S | 5.19 GB | ~7.5 GB | 90-92% | Practical limit |
| Q5_K_M | 5.52 GB | ~8 GB | 92-95% | Aggressive offload |
| Q6_K | 5.91 GB | ~8.5 GB | 93-95% | High quality |
| Q8_0 | 7.22 GB | >10 GB | 95-99% | Not viable 8GB |

### Alternative GGUF Sources

- [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) - Dynamic 2.0 per-layer quantization
- [gguf-org/z-image-gguf](https://huggingface.co/gguf-org/z-image-gguf) - IQ4_XS (4.34 GB) + quantized text encoders

## Generation Parameters

### Optimal Settings

| Parameter | Value | Notes |
|-----------|-------|-------|
| Steps | 5-9 | 9 = optimal quality |
| CFG | 0.0 | Distilled model ignores CFG |
| Sampler | euler | Most tested |
| Scheduler | beta | Best with euler |
| Resolution | 1024x1024 | Max for 8GB stable |

### Presets

- **Standard**: 9 steps, euler/beta, 1024x1024
- **Fast**: 5 steps, euler/simple, 896x896
- **Quality**: 12 steps, dpmpp_2m/sgm_uniform, 1024x1024
- **Portrait**: 9 steps, euler/beta, 896x1152

## Resolution Limits (8GB VRAM)

| Resolution | Megapixels | VRAM | Status |
|------------|------------|------|--------|
| 896x896 | 0.8 MP | ~6 GB | Safe |
| 1024x1024 | 1.0 MP | ~7 GB | Recommended |
| 1152x896 | 1.0 MP | ~7 GB | OK |
| 1024x1536 | 1.6 MP | ~8 GB | Limit |
| 1440x1440 | 2.0 MP | >8 GB | Requires offload |

## Project Structure

```
z-image-local/
├── app.py                    # Main Gradio application
├── config.py                 # Global configuration + GGUF variants
├── requirements.txt          # Dependencies (pinned for compatibility)
├── README.md                 # This file
│
├── core/
│   ├── __init__.py
│   └── pipeline.py           # Inference pipeline + torch.compile
│
├── ui/
│   ├── __init__.py
│   ├── components.py         # Reusable Gradio components
│   └── styles.css            # Custom CSS
│
├── utils/
│   ├── __init__.py
│   ├── image_utils.py        # Image saving with metadata
│   ├── preset_manager.py     # Preset system
│   └── model_downloader.py   # HuggingFace downloader (multi-variant)
│
├── models/                   # Downloaded models (git-ignored)
│   ├── diffusion_models/
│   │   └── z_image_turbo-Q4_K_S.gguf
│   ├── text_encoders/
│   │   └── qwen_3_4b.safetensors
│   └── vae/
│       └── ae.safetensors
│
└── outputs/                  # Generated images (git-ignored)
```

## RTX 3070 Optimizations

The pipeline applies several optimizations for 8GB VRAM:

```python
# TF32 for faster matrix operations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# FP16 precision (RTX 3070 has limited BF16 support)
torch_dtype = torch.float16

# Memory management
pipe.enable_model_cpu_offload()  # Moves models to CPU when idle
pipe.enable_vae_slicing()        # Process VAE in slices
pipe.enable_vae_tiling()         # Tile large images

# Optional: torch.compile for up to 60% faster inference
# Set ZIMAGE_TORCH_COMPILE=true to enable
pipe.transformer = torch.compile(pipe.transformer, mode="reduce-overhead")
```

## Troubleshooting

### Out of Memory (OOM)

1. Reduce resolution to 896x896
2. Use a smaller GGUF variant: `export ZIMAGE_GGUF_VARIANT=Q3_K_S`
3. Close other GPU applications
4. Add environment variable:
   ```bash
   export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:464
   ```

### Slow Generation

1. Use `euler + simple` scheduler with 5 steps
2. Enable torch.compile: `export ZIMAGE_TORCH_COMPILE=true`
3. Enable CUDA optimized kernels:
   ```bash
   export DIFFUSERS_GGUF_CUDA_KERNELS=true
   ```
4. Install xformers for memory-efficient attention

### Low Quality Results

1. Increase steps to 12-15
2. Use `dpmpp_2m + sgm_uniform` scheduler
3. Keep CFG at 0.0 (higher values degrade quality)
4. Use a higher quality GGUF variant: `export ZIMAGE_GGUF_VARIANT=Q6_K`
5. Use detailed, descriptive prompts

### Model Not Found

Run the model downloader from Settings tab, or manually download:

```bash
# Transformer GGUF (default variant)
huggingface-cli download jayn7/Z-Image-Turbo-GGUF z_image_turbo-Q4_K_S.gguf --local-dir models/diffusion_models

# Text Encoder
huggingface-cli download Comfy-Org/z_image_turbo split_files/text_encoders/qwen_3_4b.safetensors --local-dir models/text_encoders

# VAE
huggingface-cli download Comfy-Org/z_image_turbo split_files/vae/ae.safetensors --local-dir models/vae
```

## Prompting Tips

Z-Image-Turbo uses **Qwen3 4B** as its text encoder, providing:

- Excellent prompt adherence
- Bilingual support (English/Chinese)
- Text rendering capability
- Natural language understanding

**Effective prompts:**
- Use detailed descriptions in natural language
- Describe scene composition, lighting, style
- Specify artistic medium (oil painting, photograph, etc.)

**Note:** Negative prompts are ignored when CFG=0.0 (recommended setting).

## API Usage

```python
from core.pipeline import get_pipeline

# Initialize
pipeline = get_pipeline(use_gguf=True)
pipeline.load_pipeline()

# Generate
image, seed = pipeline.generate(
    prompt="A serene mountain landscape at sunset, oil painting style",
    steps=9,
    cfg=0.0,
    width=1024,
    height=1024,
    seed=-1,
)

# Save with metadata
from utils.image_utils import save_image_with_metadata
filepath = save_image_with_metadata(
    image=image,
    prompt="...",
    seed=seed,
    # ... other params
)
```

## License

- **This Dashboard**: MIT License
- **Z-Image-Turbo Model**: Apache 2.0 (Tongyi-MAI / Alibaba)
- **Qwen3 4B**: Apache 2.0 (Alibaba)

## Credits

- Model: [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
- GGUF Conversion: [jayn7/Z-Image-Turbo-GGUF](https://huggingface.co/jayn7/Z-Image-Turbo-GGUF)
- Alternative GGUF: [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF)
- Pipeline: [Hugging Face Diffusers](https://github.com/huggingface/diffusers)

## Contributing

Contributions welcome! Please open an issue or pull request.
