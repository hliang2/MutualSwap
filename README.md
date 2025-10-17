# Mutual 3D Face Swap

**Iterative refinement between diffusion models and 3D Gaussian Splatting for 3D-consistent, photorealistic face swapping.**

## Overview

This project combines the strengths of:
- **Diffusion Models**: Photorealistic image generation with IP-Adapter FaceID
- **3D Gaussian Splatting**: Hard 3D consistency through explicit 3D representation

Through iterative mutual refinement, we achieve both photorealism AND multi-view consistency.

## Method

```
Initial Diffusion → Train 3DGS → Render 3DGS → Refine with Diffusion → Update 3DGS → ...
     (quality)      (consistency)   (consistent  (quality + reg)      (better model)
                                     but blurry)
```

Each iteration:
1. **3DGS Rendering**: Generate 3D-consistent (but potentially blurry) images
2. **Diffusion Refinement**: Enhance quality while maintaining structure via latent regularization
3. **3DGS Update**: Re-train with refined high-quality images
4. **Converge**: Repeat until both quality and consistency are optimal

## Installation

### Requirements
- Python 3.8+
- CUDA 12.1
- 16GB+ GPU VRAM recommended

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/mutual-faceswap-3d.git
cd mutual-faceswap-3d
```

### Step 2: Install Dependencies
```bash
# Create conda environment
conda create -n mutual-fs python=3.10
conda activate mutual-fs

# Install PyTorch (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install gsplat
pip install gsplat

# Install diffusion dependencies
pip install diffusers transformers accelerate safetensors
pip install opencv-python pillow numpy

# Install face analysis
pip install mediapipe insightface onnxruntime-gpu

# Install COLMAP parser
pip install pycolmap

# Clone face parsing repo
git clone https://github.com/zllrunning/face-parsing.PyTorch
cd face-parsing.PyTorch
# Download model: https://drive.google.com/open?id=154JgKpzCPW82qINcVieuPH3fZ2e0P812
# Place at: face-parsing.PyTorch/res/cp/79999_iter.pth
cd ..
```

### Step 3: Clone IP-Adapter
```bash
git clone https://github.com/tencent-ailab/IP-Adapter.git
cd IP-Adapter
# Download FaceID model
mkdir -p models
cd models
wget https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-faceid-plusv2_sd15.bin
cd ../..
```

## Project Structure

```
mutual-faceswap-3d/
├── gs_model.py                  # Simplified 3DGS model (extracted from gsplat)
├── diffusion_refiner.py         # Diffusion wrapper with latent regularization
├── pipeline.py                  # Main mutual refinement orchestrator
├── run_mutual_refinement.py    # CLI entry point
├── requirements.txt
├── README.md
├── face_swap.py                 # (from your existing code)
├── face-parsing.PyTorch/        # (git clone + download model)
└── IP-Adapter/                  # (git clone + download model)
```

## Data Preparation

Your dataset should follow standard COLMAP structure:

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

If you have images and need to run COLMAP:
```bash
colmap feature_extractor --database_path database.db --image_path images/
colmap exhaustive_matcher --database_path database.db
mkdir sparse
colmap mapper --database_path database.db --image_path images/ --output_path sparse/
```

## Usage

### Quick Start

```bash
python run_mutual_refinement.py \
    --source source_identity.jpg \
    --target_dir ./your_dataset \
    --output_dir ./output \
    --num_iterations 5
```

### Full Options

```bash
python run_mutual_refinement.py \
    --source source_identity.jpg \
    --target_dir ./your_dataset \
    --output_dir ./output \
    --num_iterations 5 \
    --diffusion_steps 30 \
    --gs_train_steps 3000 \
    --latent_reg_weight 0.5 \
    --seed 42
```

### Arguments

**Required:**
- `--source`: Path to source identity image (the face to swap in)
- `--target_dir`: Path to COLMAP dataset directory (contains `images/` and `sparse/`)
- `--output_dir`: Where to save results

**Optional:**
- `--num_iterations`: Number of mutual refinement iterations (default: 5)
- `--diffusion_steps`: Diffusion inference steps (default: 30)
- `--diffusion_strength`: img2img strength for refinement (default: 0.5)
- `--gs_train_steps`: 3DGS training steps per iteration (default: 3000)
- `--latent_reg_weight`: Weight for latent regularization (default: 0.5)
- `--faceid_scale`: FaceID conditioning strength (default: 1.0)
- `--seed`: Random seed (default: 42)

## Output Structure

```
output_dir/
├── iteration_0/              # Initial diffusion generation
│   ├── images/
│   │   ├── 00000.png
│   │   ├── 00001.png
│   │   └── ...
│   └── latents/
│       ├── 00000.pt
│       └── ...
├── iteration_1/
│   ├── rendered/             # 3DGS renders
│   ├── refined/              # Diffusion-refined
│   └── gaussian_model.ply    # 3DGS checkpoint
├── iteration_2/
│   └── ...
├── final/
│   ├── images/               # Final refined images
│   └── gaussian_model.ply    # Final 3DGS model
└── metrics.json              # Convergence metrics
```

## Pipeline Details

### Initial Generation
Uses `face_swap.py` with:
- Dual ControlNet (pose landmarks + face parsing)
- IP-Adapter FaceID for identity
- img2img from target images

### 3D Gaussian Splatting
- Built with `gsplat` library
- Spherical harmonics (SH degree 3)
- Adam optimizer
- Densification every 100 steps

### Diffusion Refinement
- Starts from 3DGS rendered image (img2img)
- **Latent regularization**: `z_init = α·z_original + (1-α)·Encode(rendered)`
- Maintains FaceID conditioning throughout
- Lower strength (0.4-0.6) to preserve structure

### Convergence Criteria
Iteration stops when:
- LPIPS change < 0.01 between iterations
- Max iterations reached

## Advanced Usage

### Custom Diffusion Settings
```bash
python run_mutual_refinement.py \
    --source source.jpg \
    --target_dir ./dataset \
    --output_dir ./output \
    --prompt "high quality portrait, sharp details" \
    --negative_prompt "blurry, distorted, low quality" \
    --diffusion_cfg 5.0
```

### Debugging
```bash
# Skip initial diffusion (use existing results)
python run_mutual_refinement.py \
    --source source.jpg \
    --target_dir ./dataset \
    --output_dir ./output \
    --skip_initial_generation \
    --initial_results_dir ./previous_output/iteration_0

# Save intermediate renders
python run_mutual_refinement.py \
    --source source.jpg \
    --target_dir ./dataset \
    --output_dir ./output \
    --save_intermediate_renders
```

## Citation

If you use this code, please cite:
```bibtex
@misc{mutual-faceswap-3d,
  title={Mutual Refinement for 3D-Consistent Face Swapping},
  author={Your Name},
  year={2024}
}
```

## License

MIT License

## Acknowledgments

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [gsplat](https://github.com/nerfstudio-project/gsplat)
- [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter)
- [Stable Diffusion](https://github.com/Stability-AI/stablediffusion)
- [ControlNet](https://github.com/lllyasviel/ControlNet)