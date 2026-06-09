# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A ComfyUI custom node pack that adds GGUF quantization support for diffusion/transformer models (Flux, SD3, SDXL, etc.) and text encoders (T5, LLaMA, Gemma3, etc.). It enables running large models at reduced VRAM by dequantizing weights on-the-fly during inference rather than loading full-precision weights.

## Installation & Setup

This is a ComfyUI custom node — it runs inside ComfyUI, not as a standalone package. To develop and test:

```bash
# Clone into ComfyUI's custom_nodes directory
git clone <repo> ComfyUI/custom_nodes/ComfyUI-GGUF

# Install inference dependency
pip install --upgrade gguf

# Optional (for tokenizer recreation from GGUF metadata)
pip install sentencepiece protobuf
```

Place `.gguf` model files in `ComfyUI/models/unet` (for diffusion models) or `ComfyUI/models/clip` (for text encoders).

## No Tests or Linting

There are no test files, no test runner configuration, and no linting setup in this repository. Validation is done by loading models in ComfyUI and running inference.

## Architecture: How It All Fits Together

The core idea is **lazy dequantization**: GGUF files store weights in quantized formats (Q4_0, Q8_0, K-quants, etc.). Rather than dequantizing everything at load time, this library:

1. **Loads tensors as memory-mapped `GGMLTensor` objects** (a `torch.Tensor` subclass that carries `tensor_type` and `tensor_shape` metadata)
2. **Replaces standard PyTorch ops** with `GGMLOps` variants that call `dequantize_tensor()` immediately before each forward pass
3. **Hooks into ComfyUI's model patching system** via `GGUFModelPatcher` to handle LoRA patches and mmap release

### Data flow for loading a UNET

```
UnetLoaderGGUF.load_unet()
  → gguf_sd_loader()          # reads GGUF, returns dict of GGMLTensor
  → comfy.sd.load_diffusion_model_state_dict()  # with GGMLOps as custom_operations
  → GGUFModelPatcher.clone()  # wraps the model patcher
```

### Data flow for loading CLIP/text encoders

```
CLIPLoaderGGUF.load_clip()
  → gguf_clip_loader()        # gguf_sd_loader + arch-specific key remapping
  → comfy.sd.load_text_encoder_state_dicts()
  → GGUFModelPatcher.clone()
```

### Key files

| File | Responsibility |
|---|---|
| `nodes.py` | ComfyUI node class definitions; registers `unet_gguf` and `clip_gguf` folder paths |
| `loader.py` | GGUF file parsing, architecture detection, state dict key remapping for each arch |
| `ops.py` | `GGMLTensor`, `GGMLLayer`, `GGMLOps` — the on-the-fly dequantization machinery |
| `dequant.py` | Pure dequantization math for all 13 supported GGML quantization types |
| `tools/convert.py` | Standalone script to convert `.safetensors`/`.ckpt` → `.gguf` (not used at runtime) |

## Key Classes and Their Roles

**`GGMLTensor` (`ops.py`)** — Subclasses `torch.Tensor`. Stores `tensor_type` (the GGML quant format enum) and `tensor_shape` (original unquantized shape). The raw data is the packed quantized bytes. Overrides `clone()`/`detach()` to be no-ops (quantized tensors shouldn't be deep-copied), and `shape` as a property returning `tensor_shape`.

**`GGMLLayer` (`ops.py`)** — Base `torch.nn.Module` mixin. Overrides `_load_from_state_dict` to accept `GGMLTensor` weights without shape validation. `get_weight()` calls `dequantize_tensor()` and then applies any stored LoRA patches. `cast_bias_weight()` is the main entry point called by `forward_ggml_cast_weights()`.

**`GGMLOps` (`ops.py`)** — Subclasses `comfy.ops.manual_cast`. Contains inner classes `Linear`, `Conv2d`, `Embedding`, `LayerNorm`, `GroupNorm` that each inherit from both `GGMLLayer` and the corresponding `comfy.ops.manual_cast` class. Passed as `custom_operations` to ComfyUI's model loader so every layer in the model uses these ops.

**`GGUFModelPatcher` (`nodes.py`)** — Subclasses `comfy.model_patcher.ModelPatcher`. Overrides `patch_weight_to_device()` to store LoRA patches on the `GGMLTensor` (rather than eagerly applying them), and overrides `load()` to release mmap references after the first load to avoid keeping the file handle.

## Architecture Detection and Key Remapping

`loader.py` detects model architecture from the GGUF `general.architecture` field:
- **Image models** (`IMG_ARCH_LIST`): flux, sd1, sdxl, sd3, aura, hidream, cosmos, ltxv, hyvid, wan, lumina2, qwen_image
- **Text models** (`TXT_ARCH_LIST`): t5, t5encoder, llama, qwen2vl, qwen3, qwen3vl, gemma3

For text models, llama.cpp uses different key naming conventions than ComfyUI/HuggingFace. The `*_SD_MAP` dicts in `loader.py` (T5_SD_MAP, LLAMA_SD_MAP, GEMMA3_SD_MAP, CLIP_VISION_SD_MAP) define string replacements to remap keys. `sd_map_replace()` applies them. For LLaMA-family models, `llama_permute()` additionally reverses the Q/K weight permutation applied by the llama.cpp conversion script.

## Adding Support for a New Model Architecture

1. Add the arch string to `IMG_ARCH_LIST` or `TXT_ARCH_LIST` in `loader.py`
2. If key names differ from ComfyUI's expectations, add a `*_SD_MAP` dict and call `sd_map_replace()` in `gguf_clip_loader()`
3. If the model needs norm corrections or weight reshaping, add it to `gguf_clip_loader()` (following the Gemma3 pattern)
4. Add conversion support in `tools/convert.py` by creating a `ModelTemplate` subclass

## Adding a New Quantization Format

All dequantization lives in `dequant.py`. Add a `dequantize_blocks_QTYPE()` function following existing patterns, then register it in the dispatch logic inside `dequantize_tensor()`. Check `is_quantized()` and `is_torch_compatible()` to see if the new type needs to be added there too.

## ComfyUI Node Conventions

- Every node class needs `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, `CATEGORY`, and `TITLE` class attributes
- `NODE_CLASS_MAPPINGS` in `nodes.py` maps string keys to node classes; `__init__.py` exports it
- The `bootleg` category is used for all nodes in this pack
- Custom folder paths for `.gguf` files are registered at module import time via `update_folder_names_and_paths()`

## Known Constraints

- Conv2d quantization is technically supported but not recommended (designed for transformer/DiT models)
- Scaled FP8 cannot be mixed with GGUF tensors in the same model — `CLIPLoaderGGUF.load_data()` raises `NotImplementedError` if it detects `scaled_fp8` in a non-GGUF file
- On macOS Sequoia, torch 2.4.1 is required (2.6.x nightly causes a buffer size error)
- 5D tensors in video models require a post-conversion fix via `tools/fix_5d_tensors.py`
- `GGMLTensor.clone()` and `.detach()` are intentional no-ops — don't change them
