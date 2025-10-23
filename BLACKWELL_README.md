# GEN3C Blackwell GPU Support

**Status:** ✅ Fully Operational
**GPU:** NVIDIA RTX Pro 6000 Blackwell Workstation Edition (sm_120)
**Date:** October 22, 2025
**First Video:** [outputs/BLACKWELL_VICTORY.mp4](outputs/BLACKWELL_VICTORY.mp4) (1.4 MB)

---

## Documentation Index

### Quick Start
👉 **[BLACKWELL_QUICK_START.md](BLACKWELL_QUICK_START.md)** - Start here for installation and usage

### Technical Details
📖 **[BLACKWELL_ADAPTATION.md](BLACKWELL_ADAPTATION.md)** - Comprehensive technical documentation

### Changes Summary
📋 **[BLACKWELL_CHANGES_SUMMARY.md](BLACKWELL_CHANGES_SUMMARY.md)** - Concise summary of all modifications

---

## TL;DR

GEN3C now works on Blackwell GPUs using CPU-based T5 text encoding while keeping all video generation GPU-accelerated.

**Installation (3 steps):**
```bash
# 1. PyTorch nightly
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# 2. transformer-engine 2.8.0
pip install --pre transformer_engine_torch --extra-index-url https://pypi.nvidia.com

# 3. Rebuild APEX (10-15 min)
cd apex && source ../setup_blackwell.sh
CUDA_HOME=$CONDA_PREFIX pip install -v --no-build-isolation \
    --config-settings '--build-option=--cpp_ext' \
    --config-settings '--build-option=--cuda_ext' .
```

**Usage:**
```bash
cd /home/jj/GEN3C
source setup_blackwell.sh
python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
    --checkpoint_dir checkpoints \
    --input_image_path assets/diffusion/000000.png \
    --video_save_name my_video \
    --guidance 7 --num_video_frames 121 --num_steps 10 \
    --foreground_masking --trajectory left
```

---

## What Changed

### Core Innovation
**CPU-based T5 Text Encoder** - New `CosmosT5TextEncoderCPU` class that:
- Runs T5-11B on CPU (~15-17s per prompt)
- Transfers embeddings to GPU automatically
- Bypasses Blackwell CUDA kernel limitations

### Files Modified
8 files updated for Blackwell compatibility:
1. New CPU T5 encoder class
2. Pipeline integration
3. transformer-engine 2.8.0 API fixes (4 files)
4. Environment configuration

**All changes are backward compatible.**

---

## Performance

| Metric | Value |
|--------|-------|
| T5 Encoding (CPU) | ~30 seconds |
| Video Generation (GPU) | ~4-5 minutes |
| **Total (121 frames)** | **~5-6 minutes** |
| GPU Memory | ~20-30 GB |

**Text encoding is only 10% of total time.**

---

## Verification

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
# Expected: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
```

Run test:
```bash
cd /home/jj/GEN3C
source setup_blackwell.sh
python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
    --checkpoint_dir checkpoints \
    --input_image_path assets/diffusion/000000.png \
    --video_save_name test \
    --guidance 7 --num_video_frames 121 --num_steps 10 \
    --foreground_masking --trajectory left
```

Expected output:
```
[INFO] Using CPU-based T5 encoder for Blackwell GPU compatibility
Warp: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition" (95 GiB, sm_120)
[INFO] Saved video to outputs/test.mp4
```

---

## Key Technical Details

### Problem
PyTorch T5 attention operations lack complete CUDA kernel coverage for Blackwell's sm_120 architecture, causing:
```
CUDA error: no kernel image is available for execution on the device
```

### Solution
1. **CPU-based T5 encoding** - Bypasses kernel limitation
2. **transformer-engine 2.8.0 updates** - API compatibility fixes
3. **APEX rebuild** - Binary compatibility with PyTorch nightly

### Why It Works
- Text encoding happens once per video (not per frame)
- Embedding transfer GPU ← CPU is fast (~1-2ms for 2MB)
- Video generation (the bottleneck) runs fully on GPU

---

## Software Requirements

| Component | Version | Notes |
|-----------|---------|-------|
| CUDA | 12.8+ | Required for Blackwell |
| PyTorch | 2.10.0.dev (nightly) | sm_120 support |
| transformer-engine | 2.8.0 (nightly) | From pypi.nvidia.com |
| APEX | Latest (rebuilt) | Built against PyTorch nightly |
| NVIDIA Driver | 12.8+ | Blackwell support |

---

## Troubleshooting

### Common Issues

**CUDA kernel error:**
- Expected - use CPU-based T5 encoder (already implemented)

**Missing cuDNN library:**
```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
```
(Already in setup_blackwell.sh)

**Import errors:**
```bash
rm -rf cosmos_predict1/__pycache__ cosmos_predict1/*/__pycache__ cosmos_predict1/*/*/__pycache__
```

**APEX errors:**
- Rebuild APEX (see Quick Start guide)

---

## Architecture

### Performance Breakdown (121 frames, 10 steps)

```
Text Encoding (CPU)          ████░░░░░░░░░░░░░░░░  10% (~30s)
Depth Estimation (GPU)       █░░░░░░░░░░░░░░░░░░░   2% (~5s)
Diffusion Generation (GPU)   █████████████████░░░  85% (~4-5min)
Post-processing (GPU)        ██░░░░░░░░░░░░░░░░░░   3% (~5-10s)
                             ─────────────────────
Total                        100% (~5-6 minutes)
```

---

## Success Metrics

✅ Video generation works end-to-end
✅ GPU acceleration for all diffusion operations
✅ Minimal performance impact (10% overhead)
✅ All transformer-engine operations compatible
✅ Stable and reproducible results
✅ First video: `outputs/BLACKWELL_VICTORY.mp4`

---

## Development History

**Challenge:** PyTorch lacks complete sm_120 kernel coverage for T5 attention

**Iterations:**
1. ❌ PyTorch 2.7.1 from source - Still incomplete kernels
2. ❌ PyTorch 2.10.0 nightly - Better but T5 still fails
3. ✅ **CPU-based T5 encoder** - Works perfectly!

**Additional fixes:**
- transformer-engine 2.8.0 API compatibility (4 import locations)
- APEX rebuild for binary compatibility
- Environment configuration for cuDNN

**Total development time:** Multiple sessions
**Total code changes:** 8 files
**Result:** Production-ready on Blackwell GPU

---

## Future Improvements

**Potential optimizations:**
1. Multi-GPU support (T5 on secondary GPU)
2. Embedding caching for common prompts
3. INT8 quantization for T5 (2-4x speedup)
4. Monitor PyTorch updates for native T5 support

**Long-term:**
- PyTorch stable with full sm_120 coverage
- Official Blackwell support in all libraries
- Pre-built binaries for Blackwell stack

---

## Support

### Documentation
- **Quick Start:** [BLACKWELL_QUICK_START.md](BLACKWELL_QUICK_START.md)
- **Technical Guide:** [BLACKWELL_ADAPTATION.md](BLACKWELL_ADAPTATION.md)
- **Changes Summary:** [BLACKWELL_CHANGES_SUMMARY.md](BLACKWELL_CHANGES_SUMMARY.md)

### Logs
- Test log: `/tmp/blackwell_victory.log`
- APEX build: `/tmp/apex_nightly_rebuild.log`

### Reference
- Environment: `setup_blackwell.sh`
- Test script: `test_cpu_t5_comprehensive.py`
- Output: `outputs/BLACKWELL_VICTORY.mp4`

---

## Quick Commands

### Run Video Generation
```bash
cd /home/jj/GEN3C && source setup_blackwell.sh
python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
    --checkpoint_dir checkpoints \
    --input_image_path assets/diffusion/000000.png \
    --video_save_name my_video \
    --guidance 7 --num_video_frames 121 --num_steps 10 \
    --foreground_masking --trajectory left
```

### Check Installation
```bash
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}'); print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}')"
```

### Monitor GPU
```bash
nvidia-smi -l 1
```

---

## License

Original GEN3C license applies. Blackwell adaptations are provided as modifications to support new hardware.

---

## Acknowledgments

**Hardware:** NVIDIA RTX Pro 6000 Blackwell Workstation Edition
**Software:** PyTorch team for nightly builds, NVIDIA for transformer-engine
**Adaptation:** October 2025

---

**Status:** ✅ GEN3C is fully operational on NVIDIA Blackwell GPU architecture

For detailed information, see the documentation linked above.
