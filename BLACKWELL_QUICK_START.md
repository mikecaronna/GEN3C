# GEN3C Blackwell GPU - Quick Start Guide

**Status:** ✅ Working on NVIDIA RTX Pro 6000 Blackwell GPU (sm_120)

## Quick Summary

GEN3C successfully runs on Blackwell GPUs using CPU-based T5 text encoding while keeping all video generation on GPU. Total generation time: ~5-6 minutes for 121 frames.

## Installation (One-Time Setup)

```bash
# 1. Install PyTorch nightly with CUDA 12.8
conda activate cosmos-predict1
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# 2. Install transformer-engine 2.8.0 nightly
pip uninstall -y transformer_engine transformer_engine_torch
pip install --pre transformer_engine_torch --extra-index-url https://pypi.nvidia.com

# 3. Rebuild APEX (takes 10-15 minutes)
cd /home/jj/GEN3C/apex
pip uninstall -y apex
source ../setup_blackwell.sh
CUDA_HOME=$CONDA_PREFIX pip install -v --disable-pip-version-check --no-cache-dir \
    --no-build-isolation \
    --config-settings '--build-option=--cpp_ext' \
    --config-settings '--build-option=--cuda_ext' .
```

## Usage

```bash
cd /home/jj/GEN3C
conda activate cosmos-predict1
source setup_blackwell.sh

python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
    --checkpoint_dir checkpoints \
    --input_image_path assets/diffusion/000000.png \
    --video_save_name my_video \
    --guidance 7 \
    --num_video_frames 121 \
    --num_steps 10 \
    --foreground_masking \
    --trajectory left
```

## Key Changes Made

### 1. New CPU-based T5 Encoder
- **File:** `cosmos_predict1/auxiliary/t5_text_encoder.py`
- **Added:** `CosmosT5TextEncoderCPU` class
- **Why:** Bypasses Blackwell CUDA kernel limitations
- **Performance:** ~15-17s per prompt (acceptable for single-shot inference)

### 2. Pipeline Integration
- **File:** `cosmos_predict1/utils/base_world_generation_pipeline.py`
- **Change:** Uses CPU-based T5 encoder instead of GPU-based

### 3. transformer-engine 2.8.0 API Fixes
Updated imports in 4 files for API changes:

**Files:**
- `cosmos_predict1/autoregressive/training/modules/attention.py`
- `cosmos_predict1/autoregressive/utils/parallel.py`
- `cosmos_predict1/diffusion/module/attention.py`
- `cosmos_predict1/diffusion/training/utils/peft/lora_attn.py`

**Changes:**
- `apply_rotary_pos_emb` moved to `rope` module
- `_SplitAlongDim` removed (added local implementation)
- `check_set_window_size` removed (added local implementation)
- `_RMSNorm` renamed to `_RMSNormOp`

### 4. Environment Setup
- **File:** `setup_blackwell.sh`
- **Added:** cuDNN library path for transformer-engine

## Verification

```bash
# Check GPU detection
python -c "import torch; print(torch.cuda.get_device_name(0))"
# Expected: NVIDIA RTX PRO 6000 Blackwell Workstation Edition

# Check PyTorch version
python -c "import torch; print(torch.__version__)"
# Expected: 2.10.0.dev20251021+cu128

# Check CUDA version
python -c "import torch; print(torch.version.cuda)"
# Expected: 12.8
```

## Performance Metrics

| Operation | Device | Time |
|-----------|--------|------|
| T5 Text Encoding | CPU | ~30s |
| Video Generation | GPU | ~4-5min |
| **Total (121 frames)** | | **~5-6min** |

## Expected Output

```
[INFO] Using CPU-based T5 encoder for Blackwell GPU compatibility
[INFO] Loading T5 encoder on CPU (Blackwell compatibility mode)
[INFO] Encoding 1 prompt(s) on CPU...
[INFO] Moving encoded text embeddings to cuda
Warp: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition" (95 GiB, sm_120)
[INFO] Run generation
[INFO] Finish generation
[INFO] Saved video to outputs/my_video.mp4
```

## Troubleshooting

### Issue: Missing cuDNN library
```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
```

### Issue: Import errors
Clear Python cache:
```bash
cd /home/jj/GEN3C
rm -rf cosmos_predict1/__pycache__ cosmos_predict1/*/__pycache__ cosmos_predict1/*/*/__pycache__
```

### Issue: APEX errors
Rebuild APEX (see Installation step 3)

## Files Modified

All code modifications are backward compatible and documented:

1. `cosmos_predict1/auxiliary/t5_text_encoder.py` - Added CosmosT5TextEncoderCPU
2. `cosmos_predict1/utils/base_world_generation_pipeline.py` - Use CPU encoder
3. `cosmos_predict1/autoregressive/training/modules/attention.py` - API fixes
4. `cosmos_predict1/autoregressive/utils/parallel.py` - RMSNorm fix
5. `cosmos_predict1/diffusion/module/attention.py` - Import fixes
6. `cosmos_predict1/diffusion/training/utils/peft/lora_attn.py` - Import fixes
7. `cosmos_predict1/diffusion/module/blocks.py` - Import fixes
8. `setup_blackwell.sh` - Environment configuration

## Documentation

For detailed information, see: [BLACKWELL_ADAPTATION.md](BLACKWELL_ADAPTATION.md)

## Success Confirmation

First successful video: `outputs/BLACKWELL_VICTORY.mp4` ✅

Generated on: October 22, 2025
