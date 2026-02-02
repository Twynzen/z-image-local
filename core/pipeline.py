"""
core/pipeline.py - Inference pipeline for Z-Image-Turbo GGUF
Optimized for RTX 3070 8GB VRAM

Z-Image-Turbo uses S3-DiT architecture with:
- Single-stream processing of text and image tokens
- Qwen3 4B text encoder (replaces CLIP/T5)
- 8 NFEs (Number of Function Evaluations) for optimal results
- Distilled model that doesn't require CFG guidance
"""
import gc
import logging
import torch
from typing import Optional, Tuple, Callable
from PIL import Image

from config import (
    DEVICE, DTYPE, TRANSFORMER_PATH, MAX_SEQUENCE_LENGTH,
    DEFAULT_STEPS, DEFAULT_CFG, DEFAULT_WIDTH, DEFAULT_HEIGHT,
    DEFAULT_SAMPLER, DEFAULT_SCHEDULER,
    ENABLE_TORCH_COMPILE, TORCH_COMPILE_MODE,
    ACTIVE_GGUF_VARIANT,
)

logger = logging.getLogger(__name__)


class ZImageTurboPipeline:
    """Optimized pipeline for Z-Image-Turbo with memory management"""

    def __init__(self, use_gguf: bool = True):
        self.pipe = None
        self.use_gguf = use_gguf
        self.device = DEVICE
        self.dtype = DTYPE
        self._is_loaded = False
        self._compiled = False

    @property
    def is_loaded(self) -> bool:
        """Check if pipeline is loaded"""
        return self._is_loaded and self.pipe is not None

    def load_pipeline(self, progress_callback: Optional[Callable] = None):
        """Load pipeline with memory optimizations

        Args:
            progress_callback: Optional callback function(progress: float, message: str)
        """
        if progress_callback:
            progress_callback(0.1, "Cleaning memory...")
        self._flush_memory()

        if progress_callback:
            progress_callback(0.2, "Configuring PyTorch...")

        # PyTorch optimizations for RTX 3070
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        if progress_callback:
            progress_callback(0.3, "Loading model...")

        if self.use_gguf:
            self._load_gguf_pipeline()
        else:
            self._load_standard_pipeline()

        if progress_callback:
            progress_callback(0.7, "Applying memory optimizations...")

        self._apply_memory_optimizations()

        # torch.compile for faster inference (optional)
        if ENABLE_TORCH_COMPILE and not self._compiled:
            if progress_callback:
                progress_callback(0.85, "Compiling model (first run will be slow)...")
            self._apply_torch_compile()

        self._is_loaded = True

        if progress_callback:
            progress_callback(1.0, "Pipeline ready!")

        return self.pipe

    def _load_standard_pipeline(self):
        """Load pipeline from HuggingFace (full model)"""
        try:
            from diffusers import ZImagePipeline
        except ImportError:
            raise ImportError(
                "ZImagePipeline not found. Install diffusers >= 0.36.0:\n"
                "pip install diffusers>=0.36.0"
            )

        self.pipe = ZImagePipeline.from_pretrained(
            "Tongyi-MAI/Z-Image-Turbo",
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        )

    def _load_gguf_pipeline(self):
        """Load pipeline with quantized GGUF transformer"""
        import os

        try:
            from diffusers import ZImagePipeline
            from diffusers import GGUFQuantizationConfig
            from diffusers.models import AutoModel
        except ImportError:
            raise ImportError(
                "Required diffusers components not found. Install diffusers >= 0.36.0:\n"
                "pip install diffusers>=0.36.0"
            )

        # Verify GGUF file exists
        if not os.path.exists(TRANSFORMER_PATH):
            raise FileNotFoundError(
                f"GGUF model not found at {TRANSFORMER_PATH}\n"
                f"Active variant: {ACTIVE_GGUF_VARIANT}\n"
                "Run the model downloader or download manually from:\n"
                "https://huggingface.co/jayn7/Z-Image-Turbo-GGUF"
            )

        # GGUF quantization configuration
        quantization_config = GGUFQuantizationConfig(
            compute_dtype=self.dtype
        )

        # Load GGUF transformer
        transformer = AutoModel.from_single_file(
            TRANSFORMER_PATH,
            quantization_config=quantization_config,
            torch_dtype=self.dtype,
            config="Tongyi-MAI/Z-Image-Turbo",
            subfolder="transformer",
        )

        # Load pipeline with custom transformer
        self.pipe = ZImagePipeline.from_pretrained(
            "Tongyi-MAI/Z-Image-Turbo",
            transformer=transformer,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        )

    def _apply_memory_optimizations(self):
        """Apply memory optimizations for 8GB VRAM"""
        if self.pipe is None:
            return

        # CPU offload - moves models to CPU when not in use
        self.pipe.enable_model_cpu_offload()

        # VAE optimizations
        self.pipe.enable_vae_slicing()
        self.pipe.enable_vae_tiling()

        # Attention optimization (if available)
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
            logger.info("xformers memory efficient attention enabled")
        except Exception:
            logger.debug("xformers not available, using default attention")

    def _apply_torch_compile(self):
        """Apply torch.compile to transformer for faster inference.

        First generation after compile will be slower due to compilation,
        but subsequent generations can be up to 60% faster.
        """
        if self.pipe is None or self._compiled:
            return

        try:
            self.pipe.transformer = torch.compile(
                self.pipe.transformer,
                mode=TORCH_COMPILE_MODE,
            )
            self._compiled = True
            logger.info(f"torch.compile applied with mode={TORCH_COMPILE_MODE}")
        except Exception as e:
            logger.warning(f"torch.compile failed (non-fatal): {e}")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = DEFAULT_STEPS,
        cfg: float = DEFAULT_CFG,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int = -1,
        sampler: str = DEFAULT_SAMPLER,
        scheduler: str = DEFAULT_SCHEDULER,
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[Image.Image, int]:
        """Generate an image with specified parameters

        Args:
            prompt: Text description of desired image
            negative_prompt: What to avoid (ignored with CFG=0)
            steps: Number of inference steps (5-15, optimal 9)
            cfg: Guidance scale (use 0.0 for distilled model)
            width: Image width in pixels
            height: Image height in pixels
            seed: Random seed (-1 for random)
            sampler: Sampler algorithm
            scheduler: Scheduler type
            progress_callback: Optional callback(progress: float, message: str)

        Returns:
            Tuple[PIL.Image, int]: Generated image and seed used
        """
        if not self.is_loaded:
            raise RuntimeError("Pipeline not loaded. Call load_pipeline() first.")

        # Clean memory before generating
        self._flush_memory()

        # Configure seed
        if seed == -1:
            seed = torch.randint(0, 2**32 - 1, (1,)).item()

        generator = torch.Generator(self.device).manual_seed(seed)

        if progress_callback:
            progress_callback(0.1, "Generating image...")

        # Generate image
        # NOTE: Z-Image-Turbo ignores negative_prompt with CFG=0
        output = self.pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=cfg,
            generator=generator,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
        )

        image = output.images[0]

        # Clean memory after generating
        self._flush_memory()

        if progress_callback:
            progress_callback(1.0, "Complete!")

        return image, seed

    def _flush_memory(self):
        """Clean GPU memory"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def get_memory_stats(self) -> dict:
        """Return GPU memory statistics"""
        if not torch.cuda.is_available():
            return {"error": "CUDA not available"}

        return {
            "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
            "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
            "max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
        }

    def unload(self):
        """Unload pipeline and free memory"""
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        self._is_loaded = False
        self._compiled = False
        self._flush_memory()


# Singleton for global use
_pipeline_instance: Optional[ZImageTurboPipeline] = None


def get_pipeline(use_gguf: bool = True) -> ZImageTurboPipeline:
    """Get singleton pipeline instance

    Args:
        use_gguf: Whether to use GGUF quantized model (recommended for 8GB VRAM)

    Returns:
        ZImageTurboPipeline instance
    """
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = ZImageTurboPipeline(use_gguf=use_gguf)
    return _pipeline_instance
