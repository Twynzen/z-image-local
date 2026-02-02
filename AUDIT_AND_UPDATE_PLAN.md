# Auditoría Completa y Plan de Actualización - Z-Image-Turbo Dashboard

**Fecha:** 2 de febrero de 2026
**Repositorio:** z-image-local
**Commit auditado:** 3c6b576

---

## 1. Resumen Ejecutivo

El repositorio Z-Image-Turbo Dashboard es un proyecto funcional y bien estructurado. Sin embargo, desde su creación, **múltiples dependencias han tenido releases mayores con breaking changes** que pueden causar que el proyecto deje de funcionar si se instala con versiones nuevas. Se identifican **3 problemas críticos**, **4 problemas medios** y **8 oportunidades de mejora**.

### Tabla de Riesgos

| Nivel | Problema | Impacto |
|-------|----------|---------|
| CRITICO | transformers 5.0.0 (breaking) | App no arranca |
| CRITICO | gradio 6.x (breaking) | UI no renderiza |
| CRITICO | PyTorch CUDA 12.4 ya no existe | Instalación falla |
| MEDIO | numpy 2.x (ABI break) | Errores runtime |
| MEDIO | `gr.update()` deprecado | Warnings/errores futuros |
| MEDIO | Sin seguridad (auth, file_size) | Vulnerable en red |
| MEDIO | `local_dir_use_symlinks` deprecado | Warnings en descarga |
| BAJO | diffusers from source ya no necesario | Documentación incorrecta |
| BAJO | Nuevas variantes GGUF disponibles | Oportunidad perdida |
| BAJO | torch.compile no implementado | ~60% más lento |

---

## 2. Auditoría de Dependencias

### 2.1 CRITICO: transformers >= 4.45.0 -> 5.0.0 disponible

**Estado actual:** `requirements.txt` dice `transformers>=4.45.0`
**Última versión:** 5.0.0 (26 enero 2026) - **MAJOR VERSION con breaking changes**

**Breaking changes de transformers 5.0:**
- Soporte TensorFlow y JAX/Flax **eliminado completamente**
- Safetensors ahora **obligatorio** (`safe_serialization=False` ya no aceptado)
- `load_in_4bit`/`load_in_8bit` **eliminados** de `from_pretrained` (usar `quantization_config`)
- `use_auth_token` **reemplazado** por `token`
- `AutoFeatureExtractor` **deprecado** (usar `AutoImageProcessor`)
- `TRANSFORMERS_CACHE` env var **deprecado** (usar `HF_HOME`)
- Tamaño de shard por defecto cambiado de 5GB a 50GB

**Impacto en este proyecto:** El floor `>=4.45.0` permite que pip instale 5.0.0 automáticamente. Si alguna dependencia interna (diffusers, etc.) usa APIs removidas, **la app se romperá**.

**Fix inmediato:**
```
transformers>=4.45.0,<5.0.0
```

**Fix completo (migración a v5):**
1. Auditar todo uso de `use_auth_token` -> cambiar a `token`
2. Verificar que `quantization_config` se use en lugar de `load_in_Xbit`
3. Confirmar compatibilidad de diffusers con transformers 5.0
4. Probar pipeline completo tras migración

---

### 2.2 CRITICO: gradio >= 5.0.0 -> 6.5.1 disponible

**Estado actual:** `requirements.txt` dice `gradio>=5.0.0`
**Última versión:** 6.5.1 (29 enero 2026) - **MAJOR VERSION con breaking changes**
**Última Gradio 5.x:** 5.50.0 (21 noviembre 2025) - ya no recibe soporte

**Breaking changes de Gradio 6.0:**
- `show_share_button` **eliminado** (usar `buttons=["share"]`)
- `show_download_button` **eliminado** (usar `buttons=["download"]`)
- `show_copy_button` **eliminado**
- `theme=` y `css=` movidos de `gr.Blocks()` a `.launch()`
- `api_name=False` **eliminado** (usar `api_visibility="private"`)
- `show_api` en `.launch()` reemplazado por `footer_links`
- Formato chatbot tuple **eliminado**
- Python >= 3.10 requerido

**Código afectado en `app.py`:**
- Línea 359: `show_download_button=True` -> necesita `buttons=["download"]`
- Línea 360: `show_share_button=True` -> necesita `buttons=["share", "download"]`
- Línea 391: `show_download_button=True` en Gallery
- Líneas 249-258: `theme=` y `css=` en `gr.Blocks()`
- Líneas 149, 170, 188, 196: `gr.update()` deprecado

**Fix inmediato:**
```
gradio>=5.30.0,<6.0.0
```

**Fix completo (migración a Gradio 6):**
1. Reemplazar `show_download_button`/`show_share_button` por `buttons=[...]`
2. Mover `theme=` y `css=` de `gr.Blocks()` a `.launch()`
3. Reemplazar `gr.update()` por instancias de componentes (ej: `gr.Dropdown(choices=...)`)
4. Verificar `show_error` en `.launch()` contra API de Gradio 6
5. Probar todos los event handlers y callbacks

---

### 2.3 CRITICO: PyTorch CUDA 12.4 ya no disponible

**Estado actual:** README y requirements.txt dicen `--index-url .../cu124`
**Realidad:** PyTorch 2.8+ ya no publica wheels para CUDA 12.4

**Wheels CUDA disponibles actualmente:**
- `cu126` (CUDA 12.6)
- `cu128` (CUDA 12.8)
- `cu130` (CUDA 13.0)

**RTX 3070 (Ampere/sm_86):** Sigue completamente soportada. Solo cambiar la URL.

**Fix:**
```bash
# En README.md y requirements.txt cambiar:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

---

### 2.4 MEDIO: numpy >= 1.24.0 -> 2.4.2 disponible

**Breaking changes de NumPy 2.0:**
- **ABI break** - paquetes compilados contra 1.x no funcionan con 2.x
- ~100 APIs removidas/movidas del namespace `np`
- Cambios en type promotion (NEP 50)
- NumPy 2.4 requiere Python >= 3.11

**Impacto:** El proyecto usa numpy mínimamente (a través de PIL y torch), pero las dependencias pueden tener conflictos ABI.

**Fix:**
```
numpy>=1.24.0,<3.0.0
```

---

### 2.5 BAJO: Otras dependencias (sin breaking changes)

| Paquete | Versión actual en repo | Última disponible | Estado |
|---------|----------------------|-------------------|--------|
| diffusers | >=0.32.0 | 0.36.0 | OK - compatible |
| accelerate | >=1.0.0 | 1.12.0 | OK - sin breaking |
| huggingface-hub | >=0.26.0 | 1.3.5 | OK - 1.x es estable |
| safetensors | >=0.4.5 | 0.7.0 | OK |
| gguf | >=0.10.0 | 0.17.1 | OK |
| Pillow | >=10.0.0 | 12.1.0 | OK (requiere Py 3.10+) |
| tqdm | >=4.66.0 | actual | OK |
| pyyaml | >=6.0.0 | actual | OK |
| xformers | >=0.0.28 | 0.0.34 | OK (requiere PyTorch 2.10) |

---

## 3. Auditoría del Código Fuente

### 3.1 `app.py` - Problemas identificados

| Línea | Problema | Severidad |
|-------|----------|-----------|
| 149 | `gr.update()` deprecado, retorna lista de updates | MEDIO |
| 153 | `gr.update()` deprecado | MEDIO |
| 170 | `gr.update()` en save_preset | MEDIO |
| 188 | `gr.update()` en save_preset | MEDIO |
| 196 | `gr.update()` en apply_resolution | MEDIO |
| 359-360 | `show_download_button`/`show_share_button` (Gradio 6 breaking) | CRITICO |
| 391 | `show_download_button` en Gallery | CRITICO |
| 557 | Sin `max_file_size` en `.launch()` | MEDIO |
| 557 | Sin `auth=` para deploy en `0.0.0.0` | MEDIO |
| 256 | `footer { display: none !important; }` oculta atribución | BAJO |

### 3.2 `core/pipeline.py` - Problemas identificados

| Línea | Problema | Severidad |
|-------|----------|-----------|
| 153-155 | `enable_xformers_memory_efficient_attention()` silenciada | BAJO |
| - | No usa `torch.compile()` (hasta 60% más rápido) | MEJORA |
| - | No soporta selección de variante GGUF | MEJORA |
| - | No soporta text encoder cuantizado | MEJORA |

### 3.3 `utils/model_downloader.py` - Problemas identificados

| Línea | Problema | Severidad |
|-------|----------|-----------|
| 108 | `local_dir_use_symlinks=False` posiblemente deprecado en hf_hub 1.x | MEDIO |
| - | Solo soporta Q4_K_S, no otras variantes | MEJORA |
| - | No ofrece opción de text encoder cuantizado | MEJORA |
| - | No tiene hash verification (solo tamaño) | BAJO |

### 3.4 `config.py` - Problemas identificados

| Línea | Problema | Severidad |
|-------|----------|-----------|
| - | Solo referencia Q4_K_S, ignorando Q6_K y IQ4_XS | MEJORA |
| - | No tiene configuración para torch.compile | MEJORA |
| - | VRAM_LIMIT_GB hardcodeado a 8 | BAJO |

### 3.5 `README.md` - Problemas identificados

| Sección | Problema | Severidad |
|---------|----------|-----------|
| Requirements | CUDA 12.4 ya no disponible | CRITICO |
| Installation paso 2 | URL `cu124` obsoleta | CRITICO |
| Installation paso 3 | Dice "required from source" pero v0.36.0 ya lo incluye | MEDIO |
| GGUF table | Falta Q6_K (5.91 GB) | BAJO |
| GGUF table | No menciona IQ4_XS ni text encoders cuantizados | BAJO |
| Credits | No menciona variantes alternativas (unsloth, gguf-org) | BAJO |

---

## 4. Auditoría del Ecosistema Z-Image

### 4.1 Nuevos modelos disponibles

| Modelo | Fecha | Relevancia |
|--------|-------|------------|
| **Z-Image (full base)** | 27 ene 2026 | Alta - 50 steps, soporta CFG y LoRA |
| **Z-Image-Edit** | Dic 2025 | Media - edición de imágenes |
| **Z-Image-Omni-Base** | Próximo | Alta - generación + edición unificada |
| **FLUX.2 [klein] 4B** | 15 ene 2026 | Competidor - 4B params, 4 steps |

### 4.2 Nuevas cuantizaciones GGUF

**Repo jayn7/Z-Image-Turbo-GGUF (usado por este proyecto):**

| Variante | Tamaño | Estado en repo | Notas |
|----------|--------|----------------|-------|
| Q3_K_S | 3.79 GB | NO listada | VRAM mínimo |
| Q3_K_M | 4.12 GB | Listada | OK |
| **Q4_K_S** | **4.66 GB** | **USADA** | OK |
| Q4_K_M | 4.98 GB | Listada | OK |
| Q5_K_S | 5.19 GB | Listada | OK |
| Q5_K_M | 5.52 GB | Listada | OK |
| **Q6_K** | **5.91 GB** | **NO listada** | NUEVA - falta en README |
| Q8_0 | 7.22 GB | Listada | OK |

**Nuevos repos de cuantización:**
- `gguf-org/z-image-gguf` - IQ4_XS (4.34 GB), IQ4_NL, **text encoders cuantizados** (2.14-4.27 GB)
- `unsloth/Z-Image-Turbo-GGUF` - Dynamic 2.0 (cuantización inteligente por capa)
- `nunchaku-ai/nunchaku-z-image-turbo` - SVDQuant W4A4 (20-30% más rápido)

### 4.3 Nuevas técnicas de optimización

| Técnica | Beneficio | Implementada? |
|---------|-----------|---------------|
| `torch.compile(mode='reduce-overhead')` | Hasta 60% más rápido | NO |
| Text encoder GGUF (IQ4_XS = 2.14 GB) | Reduce 6 GB de RAM | NO |
| Flash Attention 3 (xformers 0.0.34) | Mejor atención en Ampere | NO |
| Nunchaku SVDQuant INT4 | 20-30% más rápido | NO |
| SageAttention | ~4% más rápido | NO (mínimo impacto en Turbo) |

---

## 5. Auditoría de Seguridad

| Problema | Severidad | Ubicación |
|----------|-----------|-----------|
| Sin autenticación en `0.0.0.0` | ALTO | `app.py:557` |
| Sin `max_file_size` en `.launch()` | MEDIO | `app.py:556-561` |
| CVE-2025-5320 (CORS bypass) afecta Gradio <5.30 | MEDIO | `requirements.txt` |
| Sin rate limiting en generación | BAJO | `app.py:495-507` |
| `sys.path.insert(0, ...)` en múltiples archivos | BAJO | `core/pipeline.py:17-18`, `utils/*.py` |

---

## 6. Plan de Actualización Detallado

### Fase 1: Fixes Críticos (Prioridad Máxima)

Estos cambios **deben hacerse inmediatamente** para que el proyecto funcione correctamente con `pip install`.

#### 1.1 Pinear dependencias con breaking changes

**Archivo:** `requirements.txt`

```python
# ANTES:
transformers>=4.45.0
gradio>=5.0.0
numpy>=1.24.0

# DESPUÉS:
transformers>=4.45.0,<5.0.0    # v5 tiene breaking changes
gradio>=5.30.0,<6.0.0          # v6 tiene breaking changes, >=5.30 para CVE fix
numpy>=1.24.0,<3.0.0           # v2 tiene ABI break
```

#### 1.2 Actualizar URLs de CUDA

**Archivo:** `requirements.txt` (líneas 2, 5)

```python
# ANTES:
# Optimized for RTX 3070 with CUDA 12.4
# Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# DESPUÉS:
# Optimized for RTX 3070 with CUDA 12.6+
# Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

**Archivo:** `README.md` (sección Installation paso 2)

```bash
# ANTES:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# DESPUÉS:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

#### 1.3 Actualizar instrucciones de diffusers

**Archivo:** `README.md` (sección Installation paso 3)

```markdown
# ANTES:
### 3. Install diffusers from source (required for ZImagePipeline)

# DESPUÉS:
### 3. Install diffusers (v0.36.0+ incluye ZImagePipeline)
pip install diffusers>=0.36.0
# O desde source para la última versión:
pip install git+https://github.com/huggingface/diffusers
```

---

### Fase 2: Fixes de Código (Prioridad Alta)

#### 2.1 Reemplazar `gr.update()` deprecado

**Archivo:** `app.py`

```python
# ANTES (línea 149):
def load_preset(preset_name: str):
    if not preset_name:
        return [gr.update()] * 6

# DESPUÉS:
def load_preset(preset_name: str):
    if not preset_name:
        return (
            gr.Slider(value=DEFAULT_STEPS),
            gr.Slider(value=DEFAULT_CFG),
            gr.Dropdown(value=DEFAULT_SAMPLER),
            gr.Dropdown(value=DEFAULT_SCHEDULER),
            gr.Slider(value=DEFAULT_WIDTH),
            gr.Slider(value=DEFAULT_HEIGHT),
        )
```

```python
# ANTES (línea 188):
return "Error saving preset", gr.update()

# DESPUÉS:
return "Error saving preset", gr.Dropdown(choices=get_preset_manager().get_preset_names())
```

```python
# ANTES (línea 196):
return gr.update(), gr.update()

# DESPUÉS:
return gr.Slider(), gr.Slider()
```

#### 2.2 Agregar seguridad básica

**Archivo:** `app.py` (líneas 556-561)

```python
# ANTES:
demo.queue(
    default_concurrency_limit=1,
    max_size=QUEUE_SIZE,
).launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=False,
    show_error=True,
)

# DESPUÉS:
demo.queue(
    default_concurrency_limit=1,
    max_size=QUEUE_SIZE,
).launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=False,
    show_error=True,
    max_file_size="50mb",
    # auth=("user", "password"),  # Descomentar para deploy en red
)
```

#### 2.3 Corregir `local_dir_use_symlinks`

**Archivo:** `utils/model_downloader.py` (línea 108)

```python
# ANTES:
downloaded_path = hf_hub_download(
    repo_id=config["repo_id"],
    filename=config["filename"],
    subfolder=config.get("hf_subfolder"),
    local_dir=MODELS_DIR,
    local_dir_use_symlinks=False,
)

# DESPUÉS:
downloaded_path = hf_hub_download(
    repo_id=config["repo_id"],
    filename=config["filename"],
    subfolder=config.get("hf_subfolder"),
    local_dir=MODELS_DIR,
)
```

#### 2.4 Eliminar `sys.path` hacks

**Archivos:** `core/pipeline.py`, `utils/model_downloader.py`, `utils/image_utils.py`, `utils/preset_manager.py`

Reemplazar los hacks de `sys.path.insert` con imports relativos o un `pyproject.toml` apropiado.

---

### Fase 3: Mejoras de Rendimiento (Prioridad Media)

#### 3.1 Agregar torch.compile

**Archivo:** `core/pipeline.py`

```python
def _apply_memory_optimizations(self):
    if self.pipe is None:
        return

    self.pipe.enable_model_cpu_offload()
    self.pipe.enable_vae_slicing()
    self.pipe.enable_vae_tiling()

    # NUEVO: torch.compile para ~60% más rápido
    try:
        self.pipe.transformer = torch.compile(
            self.pipe.transformer,
            mode="reduce-overhead",
        )
    except Exception:
        pass  # torch.compile no disponible o incompatible

    try:
        self.pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
```

#### 3.2 Soporte para múltiples variantes GGUF

**Archivo:** `config.py`

```python
GGUF_VARIANTS = {
    "Q3_K_S": {"size_gb": 3.79, "vram_est": "~5 GB", "quality": "60-70%"},
    "Q4_K_S": {"size_gb": 4.66, "vram_est": "~7 GB", "quality": "85-90%"},
    "Q4_K_M": {"size_gb": 4.98, "vram_est": "~7.5 GB", "quality": "85-90%"},
    "Q5_K_S": {"size_gb": 5.19, "vram_est": "~7.5 GB", "quality": "90-92%"},
    "Q6_K":   {"size_gb": 5.91, "vram_est": "~8.5 GB", "quality": "93-95%"},
    "Q8_0":   {"size_gb": 7.22, "vram_est": ">10 GB", "quality": "95-99%"},
}
DEFAULT_GGUF_VARIANT = "Q4_K_S"
```

#### 3.3 Soporte para text encoder cuantizado

**Archivo:** `utils/model_downloader.py`

Agregar opción de descargar text encoder GGUF de `gguf-org/z-image-gguf`:
- `qwen3_4b_f32-iq4_xs.gguf` (2.14 GB vs 8 GB safetensors)
- Libera ~6 GB de RAM durante encoding del prompt

#### 3.4 Actualizar versiones mínimas de diffusers

**Archivo:** `requirements.txt`

```
diffusers>=0.36.0  # Z-Image support incluido en stable
```

Esto elimina la necesidad de instalar desde source para la mayoría de usuarios.

---

### Fase 4: Mejoras de UI/UX (Prioridad Baja)

#### 4.1 Preparar migración a Gradio 6

Cuando se decida migrar a Gradio 6:

```python
# Cambiar gr.Image
output_image = gr.Image(
    label="Generated Image",
    type="pil",
    buttons=["download", "share"],  # Reemplaza show_download_button/show_share_button
)

# Mover theme/css a launch()
with gr.Blocks(title="Z-Image-Turbo Dashboard") as demo:
    ...
demo.launch(theme=theme, css=custom_css)
```

#### 4.2 Considerar gr.Sidebar para controles

```python
with gr.Sidebar(position="left"):
    prompt = gr.Textbox(...)
    # ... controles de generación
```

#### 4.3 Considerar multi-page routing

```python
with gr.Blocks() as demo:
    demo.route("/", generation_page)
    demo.route("/history", history_page)
    demo.route("/settings", settings_page)
```

---

### Fase 5: Documentación (Prioridad Baja)

#### 5.1 Actualizar README.md

- Cambiar CUDA 12.4 -> 12.6+
- Actualizar tabla GGUF con Q6_K y Q3_K_S
- Mencionar que diffusers v0.36.0 ya incluye ZImagePipeline
- Agregar sección sobre Z-Image (modelo base completo)
- Mencionar variantes de cuantización alternativas (unsloth, gguf-org)
- Agregar sección de text encoders cuantizados

#### 5.2 Agregar CHANGELOG.md

Documentar el historial de cambios del proyecto.

---

## 7. requirements.txt Propuesto

```txt
# Z-Image-Turbo Dashboard Requirements
# Optimized for RTX 3070 with CUDA 12.6+

# Core ML Libraries - CUDA 12.6 for RTX 3070
# Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
torch>=2.5.0
torchvision>=0.20.0
torchaudio>=2.5.0

# Diffusion pipeline (v0.36.0 includes ZImagePipeline)
diffusers>=0.36.0
transformers>=4.45.0,<5.0.0    # Pin: v5.0 has breaking changes
accelerate>=1.0.0
safetensors>=0.4.5

# GGUF support
gguf>=0.10.0

# HuggingFace Hub for model downloads
huggingface-hub>=0.26.0

# UI Framework
gradio>=5.30.0,<6.0.0          # Pin: v6.0 has breaking changes, >=5.30 for CVE fix

# Image processing
Pillow>=10.0.0
numpy>=1.24.0,<3.0.0           # Pin: v2.0 has ABI breaking changes

# Utilities
tqdm>=4.66.0
pyyaml>=6.0.0

# Optional: Optimized CUDA kernels (+10% speed)
# kernels>=0.1.0

# Optional: Memory efficient attention
# xformers>=0.0.28
```

---

## 8. Orden de Implementación Recomendado

```
Fase 1 (Crítica - hacer inmediatamente):
  ├── 1.1 Pinear transformers<5.0.0, gradio<6.0.0, numpy<3.0.0
  ├── 1.2 Actualizar CUDA URL de cu124 a cu126
  └── 1.3 Actualizar instrucciones de diffusers

Fase 2 (Alta - hacer esta semana):
  ├── 2.1 Reemplazar gr.update() deprecado
  ├── 2.2 Agregar max_file_size y auth opcional
  ├── 2.3 Corregir local_dir_use_symlinks
  └── 2.4 Eliminar sys.path hacks

Fase 3 (Media - hacer este mes):
  ├── 3.1 Agregar torch.compile
  ├── 3.2 Soporte multi-variante GGUF
  ├── 3.3 Text encoder cuantizado
  └── 3.4 Actualizar diffusers>=0.36.0

Fase 4 (Baja - planificar):
  ├── 4.1 Migración a Gradio 6
  ├── 4.2 Sidebar para controles
  └── 4.3 Multi-page routing

Fase 5 (Documentación):
  ├── 5.1 Actualizar README completo
  └── 5.2 Agregar CHANGELOG
```

---

## 9. Modelos y Ecosistema - Oportunidades Futuras

### Z-Image Full Base Model (nuevo, 27 enero 2026)
- 50 steps en lugar de 8
- Soporta CFG guidance_scale=4
- Soporta negative prompts
- Mejor para fine-tuning y LoRA
- Disponible en GGUF: `jayn7/Z-Image-GGUF`

### Competidores a monitorear
- **FLUX.2 [klein] 4B** - 4B params, 4 steps, sub-segundo en consumer GPUs
- **LongCat-Image** - Mejor rendering de texto chino
- **Qwen-Image-2512** - Top open-source diciembre 2025

### Z-Image-Turbo sigue siendo competitivo
- #1 en Artificial Analysis leaderboard para open-source
- El más rápido entre modelos de tamaño similar
- Excelente balance calidad/velocidad

---

## 10. Conclusión

El proyecto está **funcionalmente correcto** pero tiene **vulnerabilidades de instalación críticas** debido a breaking changes en transformers 5.0, Gradio 6.0 y PyTorch CUDA URLs. Las correcciones de Fase 1 son **urgentes** ya que cualquier instalación nueva del proyecto puede fallar. Las mejoras de rendimiento (torch.compile, text encoders cuantizados) representan ganancias significativas que deberían implementarse pronto.
