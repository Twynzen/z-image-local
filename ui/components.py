"""
ui/components.py - Reusable Gradio components for Z-Image-Turbo Dashboard

Provides modular UI components that can be combined to build the interface.
"""
import gradio as gr
from typing import Tuple, List

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DEFAULT_STEPS, DEFAULT_CFG, DEFAULT_SAMPLER, DEFAULT_SCHEDULER,
    DEFAULT_WIDTH, DEFAULT_HEIGHT, SAMPLERS, SCHEDULERS, RESOLUTIONS,
)
from utils.preset_manager import get_preset_manager


def create_prompt_inputs() -> Tuple[gr.Textbox, gr.Textbox]:
    """Create prompt input components

    Returns:
        Tuple of (prompt_textbox, negative_prompt_textbox)
    """
    prompt = gr.Textbox(
        label="Prompt",
        placeholder="Describe the image you want to generate...",
        lines=3,
        max_lines=6,
    )

    negative_prompt = gr.Textbox(
        label="Negative Prompt (ignored with CFG=0)",
        placeholder="What you DON'T want in the image...",
        lines=2,
        value="",
    )

    return prompt, negative_prompt


def create_preset_selectors() -> Tuple[gr.Dropdown, gr.Dropdown]:
    """Create preset and resolution selector components

    Returns:
        Tuple of (preset_dropdown, resolution_dropdown)
    """
    preset_dropdown = gr.Dropdown(
        choices=get_preset_manager().get_preset_names(),
        label="Load Preset",
    )

    resolution_dropdown = gr.Dropdown(
        choices=list(RESOLUTIONS.keys()),
        label="Resolution",
        value="1:1 Square",
    )

    return preset_dropdown, resolution_dropdown


def create_parameter_controls() -> dict:
    """Create generation parameter control components

    Returns:
        Dict with all parameter components
    """
    with gr.Accordion("Generation Parameters", open=True):
        with gr.Row():
            steps = gr.Slider(
                minimum=1, maximum=20, value=DEFAULT_STEPS,
                step=1, label="Steps",
                info="5-9 recommended for Turbo",
            )
            cfg = gr.Slider(
                minimum=0, maximum=5, value=DEFAULT_CFG,
                step=0.1, label="CFG Scale",
                info="0.0 recommended (distilled model)",
            )

        with gr.Row():
            sampler = gr.Dropdown(
                choices=SAMPLERS,
                value=DEFAULT_SAMPLER,
                label="Sampler",
            )
            scheduler = gr.Dropdown(
                choices=SCHEDULERS,
                value=DEFAULT_SCHEDULER,
                label="Scheduler",
            )

        with gr.Row():
            width = gr.Slider(
                minimum=512, maximum=1536, value=DEFAULT_WIDTH,
                step=64, label="Width",
            )
            height = gr.Slider(
                minimum=512, maximum=1536, value=DEFAULT_HEIGHT,
                step=64, label="Height",
            )

        seed = gr.Slider(
            minimum=-1, maximum=2147483647, value=-1,
            step=1, label="Seed (-1 = random)",
        )

    return {
        "steps": steps,
        "cfg": cfg,
        "sampler": sampler,
        "scheduler": scheduler,
        "width": width,
        "height": height,
        "seed": seed,
    }


def create_output_display() -> dict:
    """Create output display components

    Returns:
        Dict with output components
    """
    output_image = gr.Image(
        label="Generated Image",
        type="pil",
        show_download_button=True,
        show_share_button=True,
    )

    with gr.Row():
        used_seed = gr.Number(
            label="Seed Used",
            interactive=False,
            scale=1,
        )
        mem_info = gr.Textbox(
            label="VRAM",
            interactive=False,
            scale=1,
        )

    output_path = gr.Textbox(
        label="Saved File",
        interactive=False,
    )

    return {
        "image": output_image,
        "seed": used_seed,
        "mem_info": mem_info,
        "path": output_path,
    }


def create_generation_buttons() -> Tuple[gr.Button, gr.Button]:
    """Create generation action buttons

    Returns:
        Tuple of (generate_button, clear_button)
    """
    with gr.Row():
        generate_btn = gr.Button(
            "Generate Image",
            variant="primary",
            elem_classes=["generate-btn"],
        )
        clear_btn = gr.Button("Clear", variant="secondary")

    return generate_btn, clear_btn


def create_gallery() -> gr.Gallery:
    """Create image gallery component

    Returns:
        Gallery component
    """
    return gr.Gallery(
        label="Generated Images",
        columns=4,
        rows=4,
        height="auto",
        object_fit="contain",
        show_download_button=True,
        allow_preview=True,
    )


def create_preset_manager_ui() -> dict:
    """Create preset management UI components

    Returns:
        Dict with preset management components
    """
    gr.Markdown("### Preset Management")

    with gr.Row():
        with gr.Column():
            gr.Markdown("#### Available Presets")
            presets_json = gr.JSON(
                value=get_preset_manager().presets,
                label="",
            )

        with gr.Column():
            gr.Markdown("#### Save New Preset")
            new_preset_name = gr.Textbox(
                label="Preset Name",
                placeholder="My custom preset",
            )
            save_preset_btn = gr.Button("Save Current Configuration")
            save_status = gr.Textbox(
                label="Status",
                interactive=False,
            )

    return {
        "presets_json": presets_json,
        "new_name": new_preset_name,
        "save_btn": save_preset_btn,
        "status": save_status,
    }
