"""
Mutual Refinement Pipeline
Iterative optimization between diffusion and 3DGS
"""

import torch
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List
import json

from gsplat.datasets import Parser

from gs_model import SimplifiedGaussianModel, GaussianTrainer
from diffusion_refiner import DiffusionRefiner


class MutualRefinementPipeline:
    """
    Main pipeline for mutual refinement between diffusion and 3DGS
    """
    
    def __init__(
        self,
        source_image_path: str,
        target_dataset_path: str,
        output_dir: str,
        device: str = "cuda"
    ):
        """
        Args:
            source_image_path: Path to source identity image
            target_dataset_path: Path to COLMAP dataset (contains images/ and sparse/)
            output_dir: Output directory for results
        """
        self.source_image_path = Path(source_image_path)
        self.target_dataset_path = Path(target_dataset_path)
        self.output_dir = Path(output_dir)
        self.device = device
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load source image
        self.source_image = Image.open(source_image_path).convert('RGB')
        
        # Load COLMAP dataset using gsplat's Parser
        print("Loading COLMAP dataset...")
        self.parser = Parser(
            data_dir=str(target_dataset_path),
            factor=1,  # No downsampling
            normalize=True,
            test_every=8  # Every 8th image for test
        )
        
        print(f"  Train views: {len(self.parser.train_ids)}")
        print(f"  Test views: {len(self.parser.test_ids)}")
        
        # Initialize models
        print("\nInitializing models...")
        self.diffusion = DiffusionRefiner(device=device)
        
        # Will initialize 3DGS after initial diffusion generation
        self.gs_model = None
        self.gs_trainer = None
        
        # Storage for latents across iterations
        self.latents_history = {}
        self.target_data_cache = {}
    
    def get_view_data(self, view_idx: int) -> dict:
        """Get camera and image data for a view"""
        camtoworlds = self.parser.camtoworlds[view_idx]
        Ks = self.parser.Ks[view_idx]
        width = self.parser.width
        height = self.parser.height
        
        # Load image
        image_path = self.parser.image_paths[view_idx]
        image = Image.open(image_path).convert('RGB')
        
        # World-to-camera (inverse of camtoworld)
        worldtocam = torch.inverse(torch.from_numpy(camtoworlds).float())
        K = torch.from_numpy(Ks).float()
        
        return {
            'image': image,
            'viewmat': worldtocam,
            'K': K,
            'width': width,
            'height': height,
            'image_path': image_path
        }
    
    def initial_generation(self, **diffusion_kwargs) -> Dict:
        """
        Step 0: Generate initial face swaps for all training views
        """
        print("\n" + "="*60)
        print("STEP 0: Initial Diffusion Generation")
        print("="*60)
        
        output_dir = self.output_dir / "iteration_0"
        output_dir.mkdir(exist_ok=True)
        (output_dir / "images").mkdir(exist_ok=True)
        (output_dir / "latents").mkdir(exist_ok=True)
        
        for idx in tqdm(self.parser.train_ids, desc="Generating"):
            view_data = self.get_view_data(idx)
            target_image = view_data['image']
            
            # Generate
            result, latent, target_data = self.diffusion.initial_generation(
                source_image=self.source_image,
                target_image=target_image,
                **diffusion_kwargs
            )
            
            # Save
            image_name = Path(view_data['image_path']).stem
            result.save(output_dir / "images" / f"{image_name}.png")
            torch.save(latent.cpu(), output_dir / "latents" / f"{image_name}.pt")
            
            # Cache
            self.latents_history[idx] = latent
            self.target_data_cache[idx] = target_data
        
        print(f"✓ Initial generation saved to {output_dir}")
        return {'output_dir': output_dir}
    
    def train_3dgs(
        self,
        iteration: int,
        num_steps: int = 3000,
        learning_rate: float = 0.01
    ):
        """
        Train 3DGS on current face-swapped images
        """
        print(f"\nTraining 3DGS (iteration {iteration})...")
        
        # Load images from previous step
        if iteration == 1:
            image_dir = self.output_dir / "iteration_0" / "images"
        else:
            image_dir = self.output_dir / f"iteration_{iteration-1}" / "refined"
        
        # Initialize model if first time
        if self.gs_model is None:
            self.gs_model = SimplifiedGaussianModel(sh_degree=3, device=self.device)
            
            # Initialize from COLMAP points
            if hasattr(self.parser, 'points') and self.parser.points is not None:
                points = self.parser.points
                colors = self.parser.points_rgb if hasattr(self.parser, 'points_rgb') else np.ones_like(points) * 0.5
                self.gs_model.initialize_from_colmap(points, colors)
            else:
                print("Warning: No COLMAP points, using random initialization")
                points = np.random.randn(10000, 3) * 0.1
                colors = np.random.rand(10000, 3)
                self.gs_model.initialize_from_colmap(points, colors)
            
            # Initialize trainer
            self.gs_trainer = GaussianTrainer(
                model=self.gs_model,
                learning_rate=learning_rate,
                device=self.device
            )
        
        # Training loop
        progress = tqdm(range(num_steps), desc="Training 3DGS")
        for step in progress:
            # Sample random training view
            idx = np.random.choice(self.parser.train_ids)
            view_data = self.get_view_data(idx)
            
            # Load face-swapped image
            image_name = Path(view_data['image_path']).stem
            swapped_image = Image.open(image_dir / f"{image_name}.png").convert('RGB')
            
            # Resize to match dataset
            if swapped_image.size != (view_data['width'], view_data['height']):
                swapped_image = swapped_image.resize(
                    (view_data['width'], view_data['height'])
                )
            
            # Convert to tensor
            image_tensor = torch.from_numpy(np.array(swapped_image)).float() / 255.0
            image_tensor = image_tensor.to(self.device)
            
            # Training step
            metrics = self.gs_trainer.train_step(
                image=image_tensor,
                viewmat=view_data['viewmat'].to(self.device),
                K=view_data['K'].to(self.device),
                step=step
            )
            
            if step % 100 == 0:
                progress.set_postfix(metrics)
        
        # Save model
        model_path = self.output_dir / f"iteration_{iteration}" / "gaussian_model.pth"
        model_path.parent.mkdir(exist_ok=True)
        self.gs_model.save(model_path)
        
        print(f"✓ 3DGS training complete: {self.gs_model.num_gaussians} Gaussians")
    
    def render_and_refine(
        self,
        iteration: int,
        latent_reg_weight: float = 0.5,
        **diffusion_kwargs
    ):
        """
        Render from 3DGS and refine with diffusion + latent regularization
        """
        print(f"\nRendering from 3DGS and refining (iteration {iteration})...")
        
        output_dir = self.output_dir / f"iteration_{iteration}"
        (output_dir / "rendered").mkdir(exist_ok=True)
        (output_dir / "refined").mkdir(exist_ok=True)
        (output_dir / "latents").mkdir(exist_ok=True)
        
        for idx in tqdm(self.parser.train_ids, desc="Render & Refine"):
            view_data = self.get_view_data(idx)
            
            # Render from 3DGS
            rendered_tensor = self.gs_trainer.render_view(
                viewmat=view_data['viewmat'].to(self.device),
                K=view_data['K'].to(self.device),
                width=view_data['width'],
                height=view_data['height']
            )
            
            # Convert to PIL
            rendered_np = (rendered_tensor.cpu().numpy() * 255).astype(np.uint8)
            rendered_image = Image.fromarray(rendered_np)
            
            # Save rendered
            image_name = Path(view_data['image_path']).stem
            rendered_image.save(output_dir / "rendered" / f"{image_name}.png")
            
            # Refine with diffusion + latent regularization
            refined_image, refined_latent = self.diffusion.refine_with_latent_reg(
                rendered_3dgs_image=rendered_image,
                original_latent=self.latents_history[idx],
                source_image=self.source_image,
                target_data=self.target_data_cache[idx],
                alpha=latent_reg_weight,
                **diffusion_kwargs
            )
            
            # Save refined
            refined_image.save(output_dir / "refined" / f"{image_name}.png")
            torch.save(refined_latent.cpu(), output_dir / "latents" / f"{image_name}.pt")
            
            # Update latent history
            self.latents_history[idx] = refined_latent
        
        print(f"✓ Rendering and refinement saved to {output_dir}")
    
    def run(
        self,
        num_iterations: int = 5,
        gs_train_steps: int = 3000,
        diffusion_steps: int = 30,
        diffusion_strength: float = 0.5,
        latent_reg_weight: float = 0.5,
        seed: int = 42,
        **kwargs
    ):
        """
        Run full mutual refinement pipeline
        
        Args:
            num_iterations: Number of refinement iterations
            gs_train_steps: Training steps for 3DGS per iteration
            diffusion_steps: Diffusion inference steps
            diffusion_strength: img2img strength for refinement
            latent_reg_weight: Latent regularization weight (alpha)
            seed: Random seed
        """
        print("\n" + "="*60)
        print("MUTUAL 3D FACE SWAP REFINEMENT")
        print("="*60)
        print(f"Source: {self.source_image_path}")
        print(f"Target: {self.target_dataset_path}")
        print(f"Output: {self.output_dir}")
        print(f"Iterations: {num_iterations}")
        print("="*60)
        
        # Step 0: Initial generation
        diffusion_kwargs = {
            'num_steps': 35,
            'guidance_scale': 4.0,
            'strength': 0.6,
            'seed': seed
        }
        self.initial_generation(**diffusion_kwargs)
        
        # Iterative refinement
        for iteration in range(1, num_iterations + 1):
            print("\n" + "="*60)
            print(f"ITERATION {iteration}/{num_iterations}")
            print("="*60)
            
            # Step 1: Train 3DGS
            self.train_3dgs(iteration, num_steps=gs_train_steps)
            
            # Step 2: Render and refine
            refine_kwargs = {
                'num_steps': diffusion_steps,
                'guidance_scale': 4.0,
                'strength': diffusion_strength,
                'seed': seed
            }
            self.render_and_refine(
                iteration,
                latent_reg_weight=latent_reg_weight,
                **refine_kwargs
            )
        
        # Save final results
        final_dir = self.output_dir / "final"
        final_dir.mkdir(exist_ok=True)
        
        import shutil
        src_dir = self.output_dir / f"iteration_{num_iterations}" / "refined"
        shutil.copytree(src_dir, final_dir / "images", dirs_exist_ok=True)
        
        model_src = self.output_dir / f"iteration_{num_iterations}" / "gaussian_model.pth"
        shutil.copy(model_src, final_dir / "gaussian_model.pth")
        
        print("\n" + "="*60)
        print("MUTUAL REFINEMENT COMPLETE!")
        print(f"Final results: {final_dir}")
        print("="*60)