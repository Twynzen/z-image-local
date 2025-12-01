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

# Model paths
TRANSFORMER_PATH = os.path.join(MODELS_DIR, "diffusion_models", "z_image_turbo-Q4_K_S.gguf")
TEXT_ENCODER_PATH = os.path.join(MODELS_DIR, "text_encoders", "qwen_3_4b.safetensors")
VAE_PATH = os.path.join(MODELS_DIR, "vae", "ae.safetensors")

# ============ HARDWARE CONFIG ============
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# RTX 3070 doesn't have full native BF16 support, use FP16
DTYPE = torch.float16
VRAM_LIMIT_GB = 8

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
    "gguf_variant": "Q4_K_S",
    "gguf_size_gb": 4.66,
}
