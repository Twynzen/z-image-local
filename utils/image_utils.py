"""
utils/image_utils.py - Utilities for saving images with embedded metadata

Supports PNG metadata in formats compatible with:
- Custom JSON parameters
- Automatic1111 WebUI format
- Standard PNG text chunks
"""
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, List
from PIL import Image, PngImagePlugin

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import OUTPUT_DIR


def save_image_with_metadata(
    image: Image.Image,
    prompt: str,
    negative_prompt: str = "",
    steps: int = 9,
    cfg: float = 0.0,
    sampler: str = "euler",
    scheduler: str = "beta",
    seed: int = 0,
    width: int = 1024,
    height: int = 1024,
    filename: Optional[str] = None,
) -> str:
    """Save PNG image with embedded metadata

    Args:
        image: PIL Image to save
        prompt: Prompt used for generation
        negative_prompt: Negative prompt used
        steps: Number of inference steps
        cfg: Guidance scale
        sampler: Sampler used
        scheduler: Scheduler used
        seed: Seed used
        width: Image width
        height: Image height
        filename: Optional custom filename

    Returns:
        str: Path of saved file
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Create metadata
    params = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "steps": steps,
        "cfg_scale": cfg,
        "sampler": sampler,
        "scheduler": scheduler,
        "seed": seed,
        "width": width,
        "height": height,
        "model": "Z-Image-Turbo GGUF Q4_K_S",
        "timestamp": datetime.now().isoformat(),
    }

    # Create PngInfo
    pnginfo = PngImagePlugin.PngInfo()

    # Add metadata in format compatible with other tools
    pnginfo.add_text("parameters", json.dumps(params, indent=2))
    pnginfo.add_text("prompt", prompt)
    pnginfo.add_text("negative_prompt", negative_prompt)
    pnginfo.add_text("Software", "Z-Image-Turbo Dashboard")

    # Automatic1111 compatible metadata format
    auto1111_format = (
        f"{prompt}\n"
        f"Negative prompt: {negative_prompt}\n"
        f"Steps: {steps}, Sampler: {sampler}, "
        f"CFG scale: {cfg}, Seed: {seed}, "
        f"Size: {width}x{height}, Model: Z-Image-Turbo GGUF"
    )
    pnginfo.add_text("generation_info", auto1111_format)

    # Generate filename
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"zimage_{timestamp}_{seed}.png"

    filepath = os.path.join(OUTPUT_DIR, filename)

    # Save image
    image.save(filepath, pnginfo=pnginfo)

    return filepath


def read_image_metadata(filepath: str) -> Dict[str, Any]:
    """Read metadata from PNG image

    Args:
        filepath: Path to the image file

    Returns:
        Dict with found metadata
    """
    try:
        img = Image.open(filepath)
        metadata = {}

        # Read PNG text chunks
        if hasattr(img, 'text'):
            for key, value in img.text.items():
                metadata[key] = value

        # Parse parameters JSON if exists
        if "parameters" in img.info:
            try:
                metadata["params"] = json.loads(img.info["parameters"])
            except json.JSONDecodeError:
                pass

        return metadata
    except Exception as e:
        return {"error": str(e)}


def get_output_files(limit: Optional[int] = None) -> List[str]:
    """Get list of files in output directory

    Args:
        limit: Optional maximum number of files to return

    Returns:
        List of PNG file paths sorted by date (newest first)
    """
    if not os.path.exists(OUTPUT_DIR):
        return []

    files = [
        os.path.join(OUTPUT_DIR, f)
        for f in os.listdir(OUTPUT_DIR)
        if f.endswith('.png')
    ]

    # Sort by modification time (newest first)
    files.sort(key=os.path.getmtime, reverse=True)

    if limit:
        files = files[:limit]

    return files


def cleanup_old_outputs(max_files: int = 100) -> int:
    """Clean up old files if there are more than max_files

    Args:
        max_files: Maximum number of files to keep

    Returns:
        Number of files deleted
    """
    files = get_output_files()
    deleted = 0

    if len(files) > max_files:
        for filepath in files[max_files:]:
            try:
                os.remove(filepath)
                deleted += 1
            except Exception:
                pass

    return deleted


def get_image_info(filepath: str) -> Dict[str, Any]:
    """Get basic image information

    Args:
        filepath: Path to image file

    Returns:
        Dict with image info (size, mode, format)
    """
    try:
        with Image.open(filepath) as img:
            return {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "format": img.format,
                "filename": os.path.basename(filepath),
                "size_kb": os.path.getsize(filepath) / 1024,
            }
    except Exception as e:
        return {"error": str(e)}
