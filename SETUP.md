# Quick Setup Guide

## Files You Need

### 1. New Files (I created these)
Place these in your project root:
```
mutual-faceswap-3d/
├── gs_model.py               ← Simplified 3DGS (from gsplat)
├── diffusion_refiner.py      ← Diffusion wrapper
├── pipeline.py               ← Main orchestrator
├── run_mutual_refinement.py ← CLI script
├── requirements.txt          ← Dependencies
└── README.md                 ← Documentation
```

### 2. Existing Files (from your code)
You already have these:
```
mutual-faceswap-3d/
├── face_swap.py              ← Your existing face swap pipeline
├── compose_and_render.py     ← (not used in mutual refinement)
├── dataset.py                ← (not used)
├── extract_3d_params.py      ← (not used)
└── ...other files...
```

### 3. External Dependencies
Clone these into your project directory:

```bash
# Face parsing model
git clone https://github.com/zllrunning/face-parsing.PyTorch
# Then download model from https://drive.google.com/open?id=154JgKpzCPW82qINcVieuPH3fZ2e0P812
# Place at: face-parsing.PyTorch/res/cp/79999_iter.pth

# IP-Adapter
git clone https://github.com/tencent-ailab/IP-Adapter.git
cd IP-Adapter/models
wget https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-faceid-plusv2_sd15.bin
cd ../..
```

Final structure:
```
mutual-faceswap-3d/
├── gs_model.py
├── diffusion_refiner.py
├── pipeline.py
├── run_mutual_refinement.py
├── requirements.txt
├── README.md
├── face_swap.py
├── face-parsing.PyTorch/
│   └── res/cp/79999_iter.pth
└── IP-Adapter/
    └── models/ip-adapter-faceid-plusv2_sd15.bin
```

## Installation

```bash
# 1. Create environment
conda create -n mutual-fs python=3.10
conda activate mutual-fs

# 2. Install PyTorch with CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup external repos (see above)
```

## Data Preparation

Your COLMAP dataset should look like:
```
your_dataset/
├── images/
│   ├── 00000.jpg
│   ├── 00001.jpg
│   └── ...
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

## Usage

```bash
python run_mutual_refinement.py \
    --source source_identity.jpg \
    --target_dir ./your_dataset \
    --output_dir ./output \
    --num_iterations 5
```

## What Each File Does

### Core Pipeline Files

**`gs_model.py`** - 3D Gaussian Splatting
- Simplified from gsplat's `simple_trainer.py`
- Classes: `SimplifiedGaussianModel`, `GaussianRenderer`, `GaussianTrainer`
- Handles: Gaussian parameters, rasterization, training loop

**`diffusion_refiner.py`** - Diffusion Face Swap
- Wraps your `face_swap.py` functionality
- Class: `DiffusionRefiner`
- Key methods:
  - `initial_generation()` - First pass face swap
  - `refine_with_latent_reg()` - Refinement with regularization
  - `encode_image()` / `decode_latent()` - VAE encoding/decoding

**`pipeline.py`** - Main Orchestrator
- Class: `MutualRefinementPipeline`
- Orchestrates the iterative refinement loop:
  1. Initial diffusion generation
  2. For each iteration:
     - Train 3DGS on current images
     - Render from 3DGS
     - Refine with diffusion + latent reg

**`run_mutual_refinement.py`** - CLI Entry Point
- Command-line interface
- Parses arguments and runs pipeline

### Supporting Files

**`face_swap.py`** - Your existing code
- Used by `diffusion_refiner.py`
- Functions used:
  - `FaceParser`
  - `process_target_image()`
  - `prepare_heatmap_image()`
  - `prepare_parsing_image()`
  - `pad_to_multiple()` / `crop_to_original()`

**Other files** (not used in mutual refinement):
- `compose_and_render.py` - Not used
- `dataset.py` - Not used (we use gsplat's Parser)
- `extract_3d_params.py` - Not used (COLMAP provides poses)

## Import Dependencies

The files import from each other like this:
```
run_mutual_refinement.py
    └── pipeline.py
        ├── gs_model.py
        │   └── from gsplat.rendering import rasterization
        │   └── from gsplat.strategy import DefaultStrategy
        │   └── from gsplat.datasets import Parser
        └── diffusion_refiner.py
            └── face_swap.py
                ├── face-parsing.PyTorch/
                └── (mediapipe, insightface, diffusers, etc.)
```

## Verification Checklist

Before running, verify:
- [ ] All Python files in project root
- [ ] `face-parsing.PyTorch/res/cp/79999_iter.pth` exists
- [ ] `IP-Adapter/models/ip-adapter-faceid-plusv2_sd15.bin` exists
- [ ] COLMAP dataset has `images/` and `sparse/0/` directories
- [ ] PyTorch with CUDA 12.1 installed
- [ ] All pip packages from `requirements.txt` installed

## Test Run

```bash
# Quick test (3 iterations, reduced steps)
python run_mutual_refinement.py \
    --source test_source.jpg \
    --target_dir ./test_dataset \
    --output_dir ./test_output \
    --num_iterations 3 \
    --gs_train_steps 1000 \
    --diffusion_steps 20
```

Expected output structure:
```
test_output/
├── iteration_0/
│   ├── images/         # Initial diffusion
│   └── latents/
├── iteration_1/
│   ├── rendered/       # 3DGS renders
│   ├── refined/        # Diffusion-refined
│   ├── latents/
│   └── gaussian_model.pth
├── iteration_2/
│   └── ...
└── final/
    ├── images/         # Best results
    └── gaussian_model.pth
```

## Quick Troubleshooting

**Import error: "No module named 'gsplat'"**
```bash
pip install gsplat
```

**Import error: "No module named 'face_swap'"**
- Ensure `face_swap.py` is in the same directory

**Import error: "No module named 'model'" (from face parsing)**
- Ensure `face-parsing.PyTorch` directory exists
- Add to Python path: `export PYTHONPATH=$PYTHONPATH:./face-parsing.PyTorch`

**"No face detected"**
- Check source image has a clear face
- Try a different source image

**CUDA out of memory**
- Reduce: `--gs_train_steps 1000`
- Or use smaller COLMAP dataset

## Next Steps

1. **Prepare your data**: Get COLMAP dataset ready
2. **Choose source**: Pick a good frontal face image
3. **Test run**: Start with 2-3 iterations
4. **Full run**: Use 5 iterations for best results
5. **Iterate**: Adjust parameters based on results

Happy face swapping! 🎭