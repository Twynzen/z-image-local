"""
config.py - Global configuration for Z-Image-Turbo Dashboard

Z-Image-Turbo is a 6B parameter diffusion model using S3-DiT architecture
from Tongyi-MAI (Alibaba), optimized for 8 inference steps.
"""
import os
import torch

# ============ PATHS ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ============ GGUF VARIANTS ============
GGUF_VARIANTS = {
    "Q3_K_S": {"size_gb": 3.79, "vram_est": "~5 GB",   "quality": "60-70%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
    "Q3_K_M": {"size_gb": 4.12, "vram_est": "~5.5 GB", "quality": "65-75%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
    "Q4_K_S": {"size_gb": 4.66, "vram_est": "~7 GB",   "quality": "85-90%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
    "Q4_K_M": {"size_gb": 4.98, "vram_est": "~7.5 GB", "quality": "85-90%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
    "Q5_K_S": {"size_gb": 5.19, "vram_est": "~7.5 GB", "quality": "90-92%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
    "Q5_K_M": {"size_gb": 5.52, "vram_est": "~8 GB",   "quality": "92-95%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
    "Q6_K":   {"size_gb": 5.91, "vram_est": "~8.5 GB", "quality": "93-95%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
    "Q8_0":   {"size_gb": 7.22, "vram_est": ">10 GB",  "quality": "95-99%",  "repo": "jayn7/Z-Image-Turbo-GGUF"},
}

# Active GGUF variant (change this to switch quantization)
ACTIVE_GGUF_VARIANT = os.environ.get("ZIMAGE_GGUF_VARIANT", "Q4_K_S")

# Model paths (derived from active variant)
_gguf_filename = f"z_image_turbo-{ACTIVE_GGUF_VARIANT}.gguf"
TRANSFORMER_PATH = os.path.join(MODELS_DIR, "diffusion_models", _gguf_filename)
TEXT_ENCODER_PATH = os.path.join(MODELS_DIR, "text_encoders", "qwen_3_4b.safetensors")
VAE_PATH = os.path.join(MODELS_DIR, "vae", "ae.safetensors")

# ============ HARDWARE CONFIG ============
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# RTX 3070 doesn't have full native BF16 support, use FP16
DTYPE = torch.float16
VRAM_LIMIT_GB = 8

# ============ PERFORMANCE CONFIG ============
# torch.compile: up to 60% faster after first warmup run
# Set to False if you get errors or prefer faster startup
ENABLE_TORCH_COMPILE = os.environ.get("ZIMAGE_TORCH_COMPILE", "false").lower() == "true"
TORCH_COMPILE_MODE = "reduce-overhead"  # Options: "default", "reduce-overhead", "max-autotune"

# ============ GENERATION DEFAULTS ============
DEFAULT_STEPS = 9  # Optimal for Z-Image-Turbo (trained with 8 NFEs)
DEFAULT_CFG = 0.0  # Z-Image-Turbo is distilled, doesn't use CFG
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_SAMPLER = "euler"
DEFAULT_SCHEDULER = "beta"
MAX_SEQUENCE_LENGTH = 256  # Reduce if OOM occurs

# ============ SAMPLERS AND SCHEDULERS ============
SAMPLERS = [
    "euler",           # Recommended
    "euler_ancestral",
    "dpm_2",
    "dpm_2_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_sde",
]

SCHEDULERS = [
    "beta",            # Recommended with euler
    "simple",
    "sgm_uniform",
]

# ============ PRECONFIGURED RESOLUTIONS ============
RESOLUTIONS = {
    "1:1 Square": (1024, 1024),
    "3:4 Portrait": (896, 1152),
    "4:3 Landscape": (1152, 896),
    "2:3 Portrait Tall": (832, 1216),
    "3:2 Landscape Wide": (1216, 832),
    "9:16 Mobile": (576, 1024),
    "16:9 Widescreen": (1024, 576),
}

# ============ UI CONFIG ============
UI_THEME = "soft"
MAX_HISTORY = 50
QUEUE_SIZE = 20
CONCURRENCY_LIMIT = 1  # RTX 3070 can only process 1 image at a time

# ============ PRESETS ============
DEFAULT_PRESETS = {
    "Standard": {
        "steps": 9,
        "cfg": 0.0,
        "sampler": "euler",
        "scheduler": "beta",
        "width": 1024,
        "height": 1024,
    },
    "Fast": {
        "steps": 5,
        "cfg": 0.0,
        "sampler": "euler",
        "scheduler": "simple",
        "width": 896,
        "height": 896,
    },
    "Quality": {
        "steps": 12,
        "cfg": 0.0,
        "sampler": "dpmpp_2m",
        "scheduler": "sgm_uniform",
        "width": 1024,
        "height": 1024,
    },
    "Portrait": {
        "steps": 9,
        "cfg": 0.0,
        "sampler": "euler",
        "scheduler": "beta",
        "width": 896,
        "height": 1152,
    },
}

# ============ MODEL INFO ============
MODEL_INFO = {
    "name": "Z-Image-Turbo",
    "architecture": "S3-DiT (Scalable Single-Stream Diffusion Transformer)",
    "parameters": "6B",
    "text_encoder": "Qwen3 4B",
    "vae": "FLUX.1 compatible",
    "license": "Apache 2.0",
    "source": "Tongyi-MAI (Alibaba)",
    "gguf_variant": ACTIVE_GGUF_VARIANT,
    "gguf_size_gb": GGUF_VARIANTS.get(ACTIVE_GGUF_VARIANT, {}).get("size_gb", 4.66),
}
