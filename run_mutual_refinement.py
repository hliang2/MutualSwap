#!/usr/bin/env python3
"""
Mutual 3D Face Swap - Main CLI Script

Example usage:
    python run_mutual_refinement.py \
        --source source.jpg \
        --target_dir ./colmap_dataset \
        --output_dir ./output \
        --num_iterations 5
"""

import argparse
import sys
from pathlib import Path

from pipeline import MutualRefinementPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Mutual 3D Face Swap: Iterative refinement between diffusion and 3DGS"
    )
    
    # Required arguments
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help='Path to source identity image (the face to swap in)'
    )
    parser.add_argument(
        '--target_dir',
        type=str,
        required=True,
        help='Path to COLMAP dataset directory (contains images/ and sparse/)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./output',
        help='Output directory for results (default: ./output)'
    )
    
    # Pipeline parameters
    parser.add_argument(
        '--num_iterations',
        type=int,
        default=5,
        help='Number of mutual refinement iterations (default: 5)'
    )
    parser.add_argument(
        '--gs_train_steps',
        type=int,
        default=3000,
        help='3DGS training steps per iteration (default: 3000)'
    )
    parser.add_argument(
        '--diffusion_steps',
        type=int,
        default=30,
        help='Diffusion inference steps for refinement (default: 30)'
    )
    parser.add_argument(
        '--diffusion_strength',
        type=float,
        default=0.5,
        help='img2img strength for diffusion refinement (default: 0.5)'
    )
    parser.add_argument(
        '--latent_reg_weight',
        type=float,
        default=0.5,
        help='Latent regularization weight alpha (0=rendered, 1=original) (default: 0.5)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    
    # Device
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (default: cuda)'
    )
    
    args = parser.parse_args()
    
    # Validate paths
    source_path = Path(args.source)
    target_dir = Path(args.target_dir)
    
    if not source_path.exists():
        print(f"Error: Source image not found: {source_path}")
        sys.exit(1)
    
    if not target_dir.exists():
        print(f"Error: Target directory not found: {target_dir}")
        sys.exit(1)
    
    if not (target_dir / "images").exists():
        print(f"Error: Target directory must contain images/ subdirectory")
        sys.exit(1)
    
    if not (target_dir / "sparse").exists():
        print(f"Error: Target directory must contain sparse/ subdirectory (COLMAP reconstruction)")
        sys.exit(1)
    
    # Create pipeline
    pipeline = MutualRefinementPipeline(
        source_image_path=str(source_path),
        target_dataset_path=str(target_dir),
        output_dir=args.output_dir,
        device=args.device
    )
    
    # Run
    pipeline.run(
        num_iterations=args.num_iterations,
        gs_train_steps=args.gs_train_steps,
        diffusion_steps=args.diffusion_steps,
        diffusion_strength=args.diffusion_strength,
        latent_reg_weight=args.latent_reg_weight,
        seed=args.seed
    )


if __name__ == '__main__':
    main()