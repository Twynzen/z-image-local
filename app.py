"""
app.py - Z-Image-Turbo Dashboard Main Application

A complete Gradio dashboard for image generation using Z-Image-Turbo GGUF.
Optimized for RTX 3070 with 8GB VRAM.

Usage:
    python app.py

The application will start on http://localhost:7860
"""
import gradio as gr
import os
from typing import Optional, List

from config import (
    DEVICE, VRAM_LIMIT_GB, DTYPE, MODEL_INFO,
    DEFAULT_STEPS, DEFAULT_CFG, DEFAULT_SAMPLER, DEFAULT_SCHEDULER,
    DEFAULT_WIDTH, DEFAULT_HEIGHT, MAX_HISTORY, QUEUE_SIZE,
    CONCURRENCY_LIMIT, SAMPLERS, SCHEDULERS, RESOLUTIONS,
    ACTIVE_GGUF_VARIANT, GGUF_VARIANTS,
    ENABLE_TORCH_COMPILE,
)
from core.pipeline import get_pipeline, ZImageTurboPipeline
from utils.image_utils import (
    save_image_with_metadata,
    read_image_metadata,
    get_output_files,
)
from utils.preset_manager import get_preset_manager
from utils.model_downloader import check_models_exist, download_all_models


# ============ GLOBAL STATE ============
pipeline: Optional[ZImageTurboPipeline] = None


# ============ GENERATION FUNCTIONS ============

def initialize_pipeline(progress=gr.Progress()):
    """Initialize the generation pipeline"""
    global pipeline

    progress(0.1, desc="Checking models...")

    status = check_models_exist()
    missing = [k for k, v in status.items() if not v["exists"]]

    if missing:
        return f"Missing models: {', '.join(missing)}. Click 'Download Models' first."

    progress(0.3, desc="Loading pipeline...")

    try:
        pipeline = get_pipeline()
        pipeline.load_pipeline(
            progress_callback=lambda p, m: progress(0.3 + p * 0.6, desc=m)
        )

        progress(1.0, desc="Pipeline ready!")
        compile_status = " (torch.compile enabled)" if ENABLE_TORCH_COMPILE else ""
        return f"Pipeline loaded successfully! [{ACTIVE_GGUF_VARIANT}]{compile_status}"
    except Exception as e:
        return f"Error: {str(e)}"


def generate_image(
    prompt: str,
    negative_prompt: str,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    width: int,
    height: int,
    seed: int,
    history: List,
    progress=gr.Progress(track_tqdm=True),
):
    """Generate an image with specified parameters"""
    global pipeline

    if pipeline is None or not pipeline.is_loaded:
        gr.Warning("Pipeline not loaded. Initializing...")
        init_result = initialize_pipeline(progress)
        if "Error" in init_result:
            raise gr.Error(init_result)

    if not prompt.strip():
        raise gr.Error("Prompt cannot be empty")

    progress(0.1, desc="Preparing generation...")

    try:
        # Generate image
        image, used_seed = pipeline.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            cfg=cfg,
            width=width,
            height=height,
            seed=seed,
            sampler=sampler,
            scheduler=scheduler,
            progress_callback=lambda p, m: progress(0.1 + p * 0.8, desc=m),
        )

        progress(0.9, desc="Saving image...")

        # Save with metadata
        filepath = save_image_with_metadata(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            scheduler=scheduler,
            seed=used_seed,
            width=width,
            height=height,
        )

        # Update history
        history_entry = (image, f"Seed: {used_seed}\n{prompt[:100]}...")
        history.insert(0, history_entry)
        history = history[:MAX_HISTORY]

        progress(1.0, desc="Complete!")

        # Get memory stats
        mem_stats = pipeline.get_memory_stats()
        mem_info = f"VRAM: {mem_stats['allocated_gb']:.2f} GB"

        return (
            image,
            history,
            history,
            used_seed,
            filepath,
            mem_info,
        )

    except Exception as e:
        raise gr.Error(f"Generation error: {str(e)}")


def load_preset(preset_name: str):
    """Load configuration from a preset"""
    if not preset_name:
        return (
            gr.Slider(value=DEFAULT_STEPS),
            gr.Slider(value=DEFAULT_CFG),
            gr.Dropdown(value=DEFAULT_SAMPLER),
            gr.Dropdown(value=DEFAULT_SCHEDULER),
            gr.Slider(value=DEFAULT_WIDTH),
            gr.Slider(value=DEFAULT_HEIGHT),
        )

    preset = get_preset_manager().get_preset(preset_name)
    if preset is None:
        return (
            gr.Slider(value=DEFAULT_STEPS),
            gr.Slider(value=DEFAULT_CFG),
            gr.Dropdown(value=DEFAULT_SAMPLER),
            gr.Dropdown(value=DEFAULT_SCHEDULER),
            gr.Slider(value=DEFAULT_WIDTH),
            gr.Slider(value=DEFAULT_HEIGHT),
        )

    return (
        preset.get("steps", DEFAULT_STEPS),
        preset.get("cfg", DEFAULT_CFG),
        preset.get("sampler", DEFAULT_SAMPLER),
        preset.get("scheduler", DEFAULT_SCHEDULER),
        preset.get("width", DEFAULT_WIDTH),
        preset.get("height", DEFAULT_HEIGHT),
    )


def save_preset(name: str, steps: int, cfg: float, sampler: str,
                scheduler: str, width: int, height: int):
    """Save current configuration as a preset"""
    if not name.strip():
        gr.Warning("Enter a preset name")
        return "Name required", gr.Dropdown(choices=get_preset_manager().get_preset_names())

    success = get_preset_manager().save_preset(
        name=name.strip(),
        steps=steps,
        cfg=cfg,
        sampler=sampler,
        scheduler=scheduler,
        width=width,
        height=height,
    )

    if success:
        return (
            f"Preset '{name}' saved!",
            gr.Dropdown(choices=get_preset_manager().get_preset_names()),
        )
    else:
        return "Error saving preset", gr.Dropdown(choices=get_preset_manager().get_preset_names())


def apply_resolution(resolution_name: str):
    """Apply a preconfigured resolution"""
    if resolution_name in RESOLUTIONS:
        w, h = RESOLUTIONS[resolution_name]
        return w, h
    return gr.Slider(), gr.Slider()


def clear_outputs():
    """Clear all outputs"""
    return None, [], [], None, "", ""


def refresh_gallery():
    """Refresh gallery with existing files"""
    files = get_output_files(limit=MAX_HISTORY)
    return [(f, os.path.basename(f)) for f in files]


def download_models_handler(progress=gr.Progress()):
    """Download all required models"""
    try:
        paths = download_all_models(
            progress_callback=lambda p, m: progress(p, desc=m)
        )
        return "Models downloaded:\n" + "\n".join(
            f"- {k}: {os.path.basename(v)}" for k, v in paths.items()
        )
    except Exception as e:
        return f"Error: {str(e)}"


def check_models_status():
    """Check and display model status"""
    status = check_models_exist()
    lines = []
    for key, info in status.items():
        icon = "" if info["exists"] else ""
        size = f"({info['actual_size_mb']:.0f} MB)" if info["exists"] else "(not downloaded)"
        lines.append(f"{icon} {info['description']}: {size}")
    return "\n".join(lines)


# ============ GRADIO INTERFACE ============

def create_ui():
    """Create the Gradio user interface"""

    # Load external CSS
    css_path = os.path.join(os.path.dirname(__file__), "ui", "styles.css")
    custom_css = ""
    if os.path.exists(css_path):
        with open(css_path, 'r') as f:
            custom_css = f.read()

    # Custom theme
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="gray",
    ).set(
        button_primary_background_fill="*primary_500",
        button_primary_background_fill_hover="*primary_600",
    )

    with gr.Blocks(
        title="Z-Image-Turbo Dashboard",
        theme=theme,
        css=custom_css,
    ) as demo:

        # Session state
        history_state = gr.State([])

        # ============ HEADER ============
        gr.Markdown(f"""
        # Z-Image-Turbo Dashboard
        ### S3-DiT diffusion optimized for RTX 3070 | GGUF {ACTIVE_GGUF_VARIANT}
        """)

        # ============ TAB: GENERATION ============
        with gr.Tab("Generation"):
            with gr.Row():
                # LEFT COLUMN - Controls
                with gr.Column(scale=1):
                    # Prompt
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

                    # Presets
                    with gr.Row():
                        preset_dropdown = gr.Dropdown(
                            choices=get_preset_manager().get_preset_names(),
                            label="Load Preset",
                            scale=2,
                        )
                        resolution_dropdown = gr.Dropdown(
                            choices=list(RESOLUTIONS.keys()),
                            label="Resolution",
                            value="1:1 Square",
                            scale=1,
                        )

                    # Parameters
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

                    # Buttons
                    with gr.Row():
                        generate_btn = gr.Button(
                            "Generate Image",
                            variant="primary",
                            elem_classes=["generate-btn"],
                        )
                        clear_btn = gr.Button("Clear", variant="secondary")

                # RIGHT COLUMN - Output
                with gr.Column(scale=1):
                    output_image = gr.Image(
                        label="Generated Image",
                        type="pil",
                        elem_classes=["output-image"],
                        show_download_button=True,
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

        # ============ TAB: HISTORY ============
        with gr.Tab("History"):
            with gr.Row():
                refresh_btn = gr.Button("Refresh", scale=1)

            gallery = gr.Gallery(
                label="Generated Images",
                columns=4,
                rows=4,
                height="auto",
                object_fit="contain",
                show_download_button=True,
                allow_preview=True,
            )

        # ============ TAB: PRESETS ============
        with gr.Tab("Presets"):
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

        # ============ TAB: SETTINGS ============
        with gr.Tab("Settings"):
            gr.Markdown("### System Status")

            with gr.Row():
                with gr.Column():
                    init_btn = gr.Button("Initialize Pipeline", variant="primary")
                    init_status = gr.Textbox(label="Pipeline Status", interactive=False)

                with gr.Column():
                    download_btn = gr.Button("Download Models")
                    download_status = gr.Textbox(label="Download Status", interactive=False)

            with gr.Row():
                check_btn = gr.Button("Check Models")
                model_status = gr.Textbox(
                    label="Model Status",
                    interactive=False,
                    lines=4,
                )

            gr.Markdown("### Hardware Information")

            _variant_info = GGUF_VARIANTS.get(ACTIVE_GGUF_VARIANT, {})
            _compile_str = "Enabled" if ENABLE_TORCH_COMPILE else "Disabled"
            gr.Markdown(f"""
            - **Device:** {DEVICE}
            - **Target VRAM:** {VRAM_LIMIT_GB} GB
            - **Precision:** FP16 (optimal for RTX 3070)
            - **GGUF Variant:** {ACTIVE_GGUF_VARIANT} ({MODEL_INFO['gguf_size_gb']} GB)
            - **Est. VRAM Usage:** {_variant_info.get('vram_est', 'N/A')}
            - **Quality Rating:** {_variant_info.get('quality', 'N/A')}
            - **torch.compile:** {_compile_str}
            """)

            gr.Markdown("### Available GGUF Variants")
            gr.Markdown(
                "Set `ZIMAGE_GGUF_VARIANT` environment variable to switch. "
                "Current: **" + ACTIVE_GGUF_VARIANT + "**"
            )

            variants_table = "| Variant | Size | VRAM Est. | Quality |\n|---|---|---|---|\n"
            for name, info in GGUF_VARIANTS.items():
                marker = " **(active)**" if name == ACTIVE_GGUF_VARIANT else ""
                variants_table += f"| {name}{marker} | {info['size_gb']} GB | {info['vram_est']} | {info['quality']} |\n"
            gr.Markdown(variants_table)

        # ============ TAB: HELP ============
        with gr.Tab("Help"):
            gr.Markdown("""
            ### Usage Guide

            **Optimal Parameters for Z-Image-Turbo:**
            - **Steps:** 5-9 (distilled model doesn't need more)
            - **CFG:** 0.0 (Turbo model ignores guidance)
            - **Sampler:** euler + beta scheduler
            - **Resolution:** Up to 1024x1024 on 8GB VRAM

            **Prompting Tips:**
            - Use detailed descriptions in natural language
            - Works well in English and Chinese
            - Negative prompt not needed with CFG=0

            **Troubleshooting:**
            - **OOM:** Reduce resolution or use Q3_K variant
            - **Slow:** Use `euler + simple` with 5 steps
            - **Low quality:** Increase steps to 12-15

            ### Performance Tips

            - **torch.compile:** Set `ZIMAGE_TORCH_COMPILE=true` for up to 60% faster inference
              (first generation will be slow due to compilation warmup)
            - **GGUF variant:** Set `ZIMAGE_GGUF_VARIANT=Q6_K` for higher quality if VRAM allows
            - **CUDA kernels:** Set `DIFFUSERS_GGUF_CUDA_KERNELS=true` for optimized kernels

            ### Model Architecture

            Z-Image-Turbo uses **S3-DiT** (Single-Stream Diffusion Transformer):
            - 6 billion parameters
            - Qwen3 4B text encoder (no CLIP/T5)
            - 8 NFEs for complete generation
            - Apache 2.0 license
            """)

        # ============ EVENT HANDLERS ============

        # Load preset
        preset_dropdown.change(
            fn=load_preset,
            inputs=[preset_dropdown],
            outputs=[steps, cfg, sampler, scheduler, width, height],
        )

        # Apply resolution
        resolution_dropdown.change(
            fn=apply_resolution,
            inputs=[resolution_dropdown],
            outputs=[width, height],
        )

        # Generate image
        generate_btn.click(
            fn=generate_image,
            inputs=[
                prompt, negative_prompt, steps, cfg,
                sampler, scheduler, width, height, seed, history_state,
            ],
            outputs=[
                output_image, gallery, history_state,
                used_seed, output_path, mem_info,
            ],
            concurrency_limit=CONCURRENCY_LIMIT,
            concurrency_id="generation_queue",
        )

        # Clear
        clear_btn.click(
            fn=clear_outputs,
            outputs=[output_image, gallery, history_state, used_seed, output_path, mem_info],
        )

        # Refresh gallery
        refresh_btn.click(
            fn=refresh_gallery,
            outputs=[gallery],
        )

        # Save preset
        save_preset_btn.click(
            fn=save_preset,
            inputs=[new_preset_name, steps, cfg, sampler, scheduler, width, height],
            outputs=[save_status, preset_dropdown],
        )

        # Initialize pipeline
        init_btn.click(
            fn=initialize_pipeline,
            outputs=[init_status],
        )

        # Download models
        download_btn.click(
            fn=download_models_handler,
            outputs=[download_status],
        )

        # Check models
        check_btn.click(
            fn=check_models_status,
            outputs=[model_status],
        )

        return demo


# ============ ENTRY POINT ============

if __name__ == "__main__":
    demo = create_ui()
    demo.queue(
        default_concurrency_limit=1,
        max_size=QUEUE_SIZE,
    ).launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        max_file_size="50mb",
    )
