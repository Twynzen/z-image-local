"""
utils/model_downloader.py - Automatic model download from HuggingFace

Downloads required models for Z-Image-Turbo:
- GGUF quantized transformer (configurable variant)
- Qwen3 4B text encoder (~8 GB)
- VAE encoder/decoder (~335 MB)
"""
import os
import shutil
from typing import Dict, Any, Optional, Callable

from config import MODELS_DIR, ACTIVE_GGUF_VARIANT, GGUF_VARIANTS


def _get_model_repos() -> Dict[str, Dict[str, Any]]:
    """Build model repos config based on active GGUF variant."""
    variant_info = GGUF_VARIANTS.get(ACTIVE_GGUF_VARIANT, GGUF_VARIANTS["Q4_K_S"])
    gguf_filename = f"z_image_turbo-{ACTIVE_GGUF_VARIANT}.gguf"

    return {
        "transformer_gguf": {
            "repo_id": variant_info["repo"],
            "filename": gguf_filename,
            "subfolder": "diffusion_models",
            "hf_subfolder": None,
            "size_gb": variant_info["size_gb"],
            "description": f"GGUF quantized transformer ({ACTIVE_GGUF_VARIANT})",
        },
        "text_encoder": {
            "repo_id": "Comfy-Org/z_image_turbo",
            "filename": "qwen_3_4b.safetensors",
            "subfolder": "text_encoders",
            "hf_subfolder": "split_files/text_encoders",
            "size_gb": 8.0,
            "description": "Qwen3 4B text encoder",
        },
        "vae": {
            "repo_id": "Comfy-Org/z_image_turbo",
            "filename": "ae.safetensors",
            "subfolder": "vae",
            "hf_subfolder": "split_files/vae",
            "size_gb": 0.335,
            "description": "VAE encoder/decoder (FLUX.1 compatible)",
        },
    }


def get_model_path(model_key: str) -> str:
    """Get local path for a model

    Args:
        model_key: Model key (transformer_gguf, text_encoder, vae)

    Returns:
        Local file path
    """
    repos = _get_model_repos()
    if model_key not in repos:
        raise ValueError(f"Unknown model: {model_key}")

    config = repos[model_key]
    return os.path.join(MODELS_DIR, config["subfolder"], config["filename"])


def download_model(
    model_key: str,
    progress_callback: Optional[Callable] = None
) -> str:
    """Download a specific model

    Args:
        model_key: Model key (transformer_gguf, text_encoder, vae)
        progress_callback: Optional callback function(progress: float, message: str)

    Returns:
        Local path of downloaded file
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("huggingface_hub required. Install with: pip install huggingface-hub")

    repos = _get_model_repos()
    if model_key not in repos:
        raise ValueError(f"Unknown model: {model_key}")

    config = repos[model_key]

    # Destination directory
    dest_dir = os.path.join(MODELS_DIR, config["subfolder"])
    os.makedirs(dest_dir, exist_ok=True)

    dest_path = os.path.join(dest_dir, config["filename"])

    # Skip if already exists
    if os.path.exists(dest_path):
        if progress_callback:
            progress_callback(1.0, f"Already downloaded: {config['filename']}")
        return dest_path

    if progress_callback:
        progress_callback(0, f"Downloading {config['filename']} ({config['size_gb']:.2f} GB)...")

    # Download from HuggingFace
    downloaded_path = hf_hub_download(
        repo_id=config["repo_id"],
        filename=config["filename"],
        subfolder=config.get("hf_subfolder"),
        local_dir=MODELS_DIR,
    )

    # Move to correct directory if necessary
    if downloaded_path != dest_path:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        shutil.move(downloaded_path, dest_path)

        # Clean up empty directories
        try:
            parent = os.path.dirname(downloaded_path)
            while parent != MODELS_DIR:
                if not os.listdir(parent):
                    os.rmdir(parent)
                parent = os.path.dirname(parent)
        except Exception:
            pass

    if progress_callback:
        progress_callback(1.0, f"Downloaded: {config['filename']}")

    return dest_path


def download_all_models(
    progress_callback: Optional[Callable] = None
) -> Dict[str, str]:
    """Download all required models

    Args:
        progress_callback: Optional callback(progress: float, message: str)

    Returns:
        Dict mapping model keys to local paths
    """
    repos = _get_model_repos()
    paths = {}
    total = len(repos)

    for i, (key, config) in enumerate(repos.items()):
        if progress_callback:
            progress_callback(i / total, f"Downloading {key}...")

        paths[key] = download_model(key)

    if progress_callback:
        progress_callback(1.0, "All models downloaded!")

    return paths


def check_models_exist() -> Dict[str, Dict[str, Any]]:
    """Check which models are downloaded

    Returns:
        Dict with status for each model
    """
    repos = _get_model_repos()
    status = {}

    for key, config in repos.items():
        dest_path = os.path.join(
            MODELS_DIR,
            config["subfolder"],
            config["filename"]
        )

        exists = os.path.exists(dest_path)
        size_mb = 0
        if exists:
            size_mb = os.path.getsize(dest_path) / (1024 * 1024)

        status[key] = {
            "exists": exists,
            "path": dest_path,
            "filename": config["filename"],
            "expected_size_gb": config["size_gb"],
            "actual_size_mb": round(size_mb, 2) if exists else 0,
            "description": config["description"],
        }

    return status


def get_model_sizes() -> Dict[str, str]:
    """Get estimated model sizes

    Returns:
        Dict with size info for each model
    """
    variant_info = GGUF_VARIANTS.get(ACTIVE_GGUF_VARIANT, GGUF_VARIANTS["Q4_K_S"])
    return {
        "transformer_gguf": f"{variant_info['size_gb']} GB ({ACTIVE_GGUF_VARIANT})",
        "text_encoder": "~8 GB",
        "vae": "335 MB",
        "total": f"~{variant_info['size_gb'] + 8.335:.1f} GB",
    }


def get_missing_models() -> list:
    """Get list of missing models

    Returns:
        List of missing model keys
    """
    status = check_models_exist()
    return [key for key, info in status.items() if not info["exists"]]


def verify_model_integrity(model_key: str) -> bool:
    """Verify model file integrity (basic check)

    Args:
        model_key: Model key to verify

    Returns:
        True if file exists and has reasonable size
    """
    status = check_models_exist()

    if model_key not in status:
        return False

    info = status[model_key]
    if not info["exists"]:
        return False

    # Check if size is at least 50% of expected (crude corruption check)
    expected_mb = info["expected_size_gb"] * 1024
    actual_mb = info["actual_size_mb"]

    return actual_mb >= expected_mb * 0.5


def get_available_variants() -> Dict[str, Dict[str, Any]]:
    """Get all available GGUF variants with their info

    Returns:
        Dict of variant name to info (size, vram, quality)
    """
    return GGUF_VARIANTS.copy()
