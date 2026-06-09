# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ComfyUI-GGUF is a ComfyUI custom node pack that enables loading and running diffusion models (UNETs) and text encoders stored in GGUF format. It implements on-the-fly dequantization via custom PyTorch ops, allowing quantized models (Q4_K, Q8_0, etc.) to run without pre-dequantizing to disk.

## Installation

```bash
# Install into ComfyUI/custom_nodes and install dependencies
pip install --upgrade gguf sentencepiece protobuf
```

There are no tests, no linter configuration, and no CI pipeline. Development is validated manually through ComfyUI workflows.

## Architecture

The codebase has four layers that interact at load time and inference time:

### 1. ComfyUI Node Layer (`nodes.py`)

Registers six nodes under the `bootleg` category. All CLIP loaders inherit from `CLIPLoaderGGUF`; the multi-encoder variants (`DualCLIPLoaderGGUF`, `TripleCLIPLoaderGGUF`, `QuadrupleCLIPLoaderGGUF`) just override `load_clip` to pass multiple paths to the shared `load_patcher` method.

`GGUFModelPatcher` extends `comfy.model_patcher.ModelPatcher` with two key behaviors:
- **mmap release**: On the first `load()` call it forces all still-mmapped offload-device tensors through a round-trip to `load_device` and back to break the mmap link. Without this, the memory-mapped file handle stays open.
- **Patch interception**: `patch_weight_to_device` stores LoRA patches directly on the `GGMLTensor` object (as `tensor.patches`) instead of eagerly applying them, so dequantization and patching happen together during the forward pass.

### 2. State Dict Loading (`loader.py`)

`gguf_sd_loader(path, handle_prefix, is_text_model)` reads a GGUF file and returns a dict of `GGMLTensor` objects — fake tensors that store quantized bytes with metadata. No dequantization happens at load time.

Architecture detection flow:
1. Read `general.architecture` from GGUF header
2. If `None`/`"pig"`/`"cow"` (sd.cpp compat mode), call `tools/convert.py`'s `detect_arch()` against tensor key patterns
3. Validate against `IMG_ARCH_LIST`, `TXT_ARCH_LIST`, or `VIS_TYPE_LIST`

For text models, `gguf_clip_loader` applies architecture-specific key remapping after loading:
- T5/T5Encoder → `T5_SD_MAP` replacements
- Llama/Qwen variants → `LLAMA_SD_MAP` + `llama_permute` (reverses llama.cpp's attention head permutation)
- Gemma3 → `GEMMA3_SD_MAP` + `gemma3_norm_corrections` (subtracts 1.0 from norm weights, reversing a llama.cpp-specific modification)
- Qwen2VL → also loads a matching `mmproj` (multimodal projection) file from the same directory via `gguf_mmproj_loader`

Tokenizer recreation: when `token_embd.weight` is larger than 64k vocab, the tokenizer is reconstructed from GGUF metadata and stored in the state dict as `spiece_model` (T5/Gemma3) or `tekken_model` (Mistral/Llama). The token embedding is also eagerly dequantized to float16 at this point to prevent OOM during later use.

The largest quantized tensor gets `is_largest_weight = True` flagged on it; `GGMLLayer.ggml_save_to_state_dict` uses this for accurate VRAM estimation (it adds a temporary buffer the size of one dequantized tensor).

### 3. Quantized Tensor Representation (`ops.py`)

`GGMLTensor` is a `torch.Tensor` subclass that stores:
- `tensor_type`: the `gguf.GGMLQuantizationType` enum value
- `tensor_shape`: original unpacked shape (GGUF stores tensors in a packed flat layout)
- `patches`: list of pending LoRA patches `[(patch_data, key)]`

It overrides `clone` and `detach` to return `self` (patches must not be silently dropped), and overrides `shape` as a property returning `tensor_shape` rather than the actual storage shape.

`GGMLLayer` is the base for all quantized layer types. The critical method is `cast_bias_weight`, called in every `forward_ggml_cast_weights`:
```python
# simplified
weight = dequantize_tensor(tensor, dtype, self.dequant_dtype)
weight = comfy.lora.calculate_weight(patch_list, weight, key)
```
`dequant_dtype=None` means dequantize to whatever dtype the forward pass requests. `dequant_dtype="target"` passes that same value through. An explicit dtype (e.g. `torch.float32`) forces that precision regardless of inference dtype.

`GGMLOps` subclasses `comfy.ops.manual_cast` and overrides `Linear`, `Conv2d`, `Embedding`, `LayerNorm`, and `GroupNorm` to use `GGMLLayer`.

`torch_compiler_disable` is a compatibility shim: it returns `torch.compiler.disable` for torch <2.8 (where `GGMLTensor` subclassing breaks torch.compile), or a no-op decorator for ≥2.8.

### 4. Dequantization (`dequant.py`)

All dequantization is pure PyTorch (no numpy, no C extensions) for GPU acceleration. The dispatch table `dequantize_functions` maps each `GGMLQuantizationType` to a block-based function.

Supported types:
- **Full precision**: F16, BF16, F32
- **Legacy quants**: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0
- **K-quants**: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (use a super-block of 256 values with per-block scales)
- **IQ quants**: IQ4_NL, IQ4_XS (use a non-linear lookup table `KVALUES`)

Fallback: if a qtype is missing from `dequantize_functions`, `dequantize_tensor` falls back to `gguf.quants.dequantize` (numpy on CPU — very slow, logs a warning).

## Key Conventions

### Adding a new image model architecture

1. Add the architecture string to `IMG_ARCH_LIST` in `loader.py`
2. Add a detection class to `tools/convert.py` with `keys_detect`, `keys_banned`, `keys_hiprec`, `keys_ignore`, and `shape_fix`
3. If the GGUF uses llama.cpp key naming, add a key map (like `T5_SD_MAP`) and call `sd_map_replace` inside `gguf_sd_loader` or `gguf_clip_loader`

### Adding a new text model architecture

1. Add to `TXT_ARCH_LIST` in `loader.py`
2. Handle remapping and any tokenizer reconstruction in the `arch in {...}` block inside `gguf_clip_loader`
3. If the model uses attention head permutation (like Llama), apply `llama_permute` after remapping
4. If norm weights are offset (like Gemma3), add a correction function and apply it

### Adding a new quantization type

1. Implement `dequantize_blocks_<TYPE>(blocks, block_size, type_size, dtype)` in `dequant.py`
2. Add the mapping to `dequantize_functions` dict at the bottom of `dequant.py`
3. If it requires torch-incompatible storage (i.e. not F32/F16/None), it will automatically be handled by `GGMLLayer` via `is_quantized()`

### ComfyUI node conventions

- `INPUT_TYPES` is a classmethod returning a dict with `"required"` key
- `RETURN_TYPES`, `FUNCTION`, `CATEGORY`, `TITLE` are class-level attributes
- The function named by `FUNCTION` is the entry point called by ComfyUI
- Nodes are registered via `NODE_CLASS_MAPPINGS` in `nodes.py`, exported from `__init__.py` only when `comfy.utils` is importable (i.e. running inside ComfyUI)

## Model Conversion (`tools/convert.py`)

Standalone script to convert safetensors/checkpoint files to GGUF. Run with:
```bash
python tools/convert.py --src model.safetensors --dst model.gguf [--type q8_0]
```

Quantization rules applied automatically:
- 1D tensors → F32 (no quantization)
- Tensors ≤1024 elements → F32
- Keys in `keys_hiprec` for the detected architecture → F32
- 5D+ tensors → handled separately or written as-is (see `tools/fix_5d_tensors.py` for video models)

For models requiring llama.cpp quantization (beyond FP16/BF16), export to FP16 GGUF first, then use `llama-quantize` from llama.cpp with the patch at `tools/lcpp.patch` applied.
