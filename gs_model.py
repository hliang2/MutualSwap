"""
Simplified 3D Gaussian Splatting Model
Extracted and simplified from gsplat's simple_trainer.py
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB to spherical harmonics (0th degree)"""
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def sh_to_rgb(sh: torch.Tensor) -> torch.Tensor:
    """Convert SH to RGB"""
    C0 = 0.28209479177387814
    return sh * C0 + 0.5


@dataclass
class GaussianModelParams:
    """Gaussian model parameters"""
    means: torch.Tensor          # (N, 3)
    scales: torch.Tensor         # (N, 3) log scales
    quats: torch.Tensor          # (N, 4) quaternions
    opacities: torch.Tensor      # (N, 1) logit opacities
    sh0: torch.Tensor            # (N, 1, 3) SH degree 0
    shN: Optional[torch.Tensor]  # (N, K, 3) SH degree 1+ (optional)


class SimplifiedGaussianModel:
    """
    Simplified 3DGS model extracted from gsplat
    Focuses on training and rendering, removes all extras
    """
    
    def __init__(
        self,
        sh_degree: int = 3,
        device: str = "cuda"
    ):
        self.sh_degree = sh_degree
        self.device = device
        
        # Will be initialized from point cloud
        self.means = None
        self.scales = None
        self.quats = None
        self.opacities = None
        self.sh0 = None  # SH degree 0 (DC)
        self.shN = None  # SH degree 1+ (rest)
        
        self.active_sh_degree = 0
        
    def initialize_from_colmap(self, points: np.ndarray, colors: np.ndarray):
        """
        Initialize from COLMAP point cloud
        
        Args:
            points: (N, 3) xyz
            colors: (N, 3) rgb in [0, 1]
        """
        N = len(points)
        
        # Means
        self.means = torch.tensor(points, dtype=torch.float32, device=self.device)
        
        # Scales (log space, initialized small)
        self.scales = torch.rand(N, 3, device=self.device) - 4.0
        
        # Rotations (identity quaternion [w, x, y, z])
        self.quats = torch.zeros(N, 4, device=self.device)
        self.quats[:, 0] = 1.0
        
        # Opacities (logit space, initialized to ~0.1 after sigmoid)
        self.opacities = torch.logit(torch.full((N, 1), 0.1, device=self.device))
        
        # SH features
        colors_tensor = torch.tensor(colors, dtype=torch.float32, device=self.device)
        self.sh0 = rgb_to_sh(colors_tensor).unsqueeze(1)  # (N, 1, 3)
        
        # Higher SH degrees (initialize to zero)
        if self.sh_degree > 0:
            K = (self.sh_degree + 1) ** 2 - 1
            self.shN = torch.zeros(N, K, 3, device=self.device)
        
        # Make all parameters require gradients
        self.means.requires_grad = True
        self.scales.requires_grad = True
        self.quats.requires_grad = True
        self.opacities.requires_grad = True
        self.sh0.requires_grad = True
        if self.shN is not None:
            self.shN.requires_grad = True
        
        print(f"Initialized {N} Gaussians")
    
    def get_params_list(self):
        """Get list of parameters for optimizer"""
        params = [self.means, self.scales, self.quats, self.opacities, self.sh0]
        if self.shN is not None:
            params.append(self.shN)
        return params
    
    def get_gaussian_params(self):
        """Get processed Gaussian parameters for rendering"""
        # Normalize quaternions
        quats_normalized = self.quats / (self.quats.norm(dim=-1, keepdim=True) + 1e-6)
        
        # Concatenate SH features
        if self.shN is not None and self.active_sh_degree > 0:
            sh_degree_to_use = min(self.active_sh_degree, self.sh_degree)
            K = (sh_degree_to_use + 1) ** 2 - 1
            colors = torch.cat([self.sh0, self.shN[:, :K, :]], dim=1)
        else:
            colors = self.sh0
        
        return {
            'means': self.means,
            'scales': torch.exp(self.scales),
            'quats': quats_normalized,
            'opacities': torch.sigmoid(self.opacities),
            'colors': colors,
        }
    
    def save(self, path: Path):
        """Save model checkpoint"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'means': self.means.detach().cpu(),
            'scales': self.scales.detach().cpu(),
            'quats': self.quats.detach().cpu(),
            'opacities': self.opacities.detach().cpu(),
            'sh0': self.sh0.detach().cpu(),
            'shN': self.shN.detach().cpu() if self.shN is not None else None,
            'sh_degree': self.sh_degree,
            'active_sh_degree': self.active_sh_degree,
        }, path)
        print(f"Saved model to {path}")
    
    def load(self, path: Path):
        """Load model checkpoint"""
        ckpt = torch.load(path, map_location=self.device)
        
        self.means = ckpt['means'].to(self.device).requires_grad_(True)
        self.scales = ckpt['scales'].to(self.device).requires_grad_(True)
        self.quats = ckpt['quats'].to(self.device).requires_grad_(True)
        self.opacities = ckpt['opacities'].to(self.device).requires_grad_(True)
        self.sh0 = ckpt['sh0'].to(self.device).requires_grad_(True)
        self.shN = ckpt['shN'].to(self.device).requires_grad_(True) if ckpt['shN'] is not None else None
        
        self.sh_degree = ckpt['sh_degree']
        self.active_sh_degree = ckpt['active_sh_degree']
        
        print(f"Loaded model from {path}")
    
    @property
    def num_gaussians(self):
        return self.means.shape[0]


class GaussianRenderer:
    """Render Gaussians using gsplat rasterization"""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
    
    def render(
        self,
        gaussian_params: dict,
        viewmat: torch.Tensor,      # (4, 4) world-to-camera
        K: torch.Tensor,             # (3, 3) intrinsics
        width: int,
        height: int,
        sh_degree: Optional[int] = None,
        background: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Render Gaussians from a viewpoint
        
        Returns:
            colors: (H, W, 3) rendered RGB
            alphas: (H, W, 1) alpha channel
            info: dict with auxiliary outputs
        """
        if background is None:
            background = torch.ones(3, device=self.device)
        
        # Setup camera
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        # Rasterize
        render_colors, render_alphas, info = rasterization(
            means=gaussian_params['means'],
            quats=gaussian_params['quats'],
            scales=gaussian_params['scales'],
            opacities=gaussian_params['opacities'].squeeze(-1),
            colors=gaussian_params['colors'],
            viewmats=viewmat.unsqueeze(0),  # (1, 4, 4)
            Ks=K.unsqueeze(0),               # (1, 3, 3)
            width=width,
            height=height,
            packed=False,
            absgrad=False,
            sh_degree=sh_degree,
            render_mode="RGB",
            backgrounds=background.unsqueeze(0),  # (1, 3)
        )
        
        # Output shapes: (1, H, W, 3), (1, H, W, 1)
        colors = render_colors[0]
        alphas = render_alphas[0]
        
        return colors, alphas, info


class GaussianTrainer:
    """
    Simplified 3DGS trainer
    Extracted core training logic from gsplat's simple_trainer.py
    """
    
    def __init__(
        self,
        model: SimplifiedGaussianModel,
        learning_rate: float = 0.01,
        device: str = "cuda"
    ):
        self.model = model
        self.device = device
        self.renderer = GaussianRenderer(device=device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam([
            {'params': [model.means], 'lr': learning_rate * 1.6, 'name': 'means'},
            {'params': [model.scales], 'lr': learning_rate * 0.05, 'name': 'scales'},
            {'params': [model.quats], 'lr': learning_rate * 0.01, 'name': 'quats'},
            {'params': [model.opacities], 'lr': learning_rate * 0.05, 'name': 'opacities'},
            {'params': [model.sh0], 'lr': learning_rate * 0.0025, 'name': 'sh0'},
        ], lr=0.0, eps=1e-15)
        
        if model.shN is not None:
            self.optimizer.add_param_group({
                'params': [model.shN], 
                'lr': learning_rate * 0.0025 / 20, 
                'name': 'shN'
            })
        
        # Densification strategy
        self.strategy = DefaultStrategy(verbose=False)
        self.strategy_state = self.strategy.initialize_state()
    
    def train_step(
        self,
        image: torch.Tensor,       # (H, W, 3) target image
        viewmat: torch.Tensor,     # (4, 4) camera pose
        K: torch.Tensor,           # (3, 3) intrinsics
        step: int
    ) -> dict:
        """Single training step"""
        H, W = image.shape[:2]
        
        # Get current Gaussian parameters
        gaussian_params = self.model.get_gaussian_params()
        
        # Render
        colors, alphas, info = self.renderer.render(
            gaussian_params,
            viewmat,
            K,
            W, H,
            sh_degree=self.model.active_sh_degree
        )
        
        # Loss
        loss = torch.nn.functional.l1_loss(colors, image)
        
        # Backward
        loss.backward()
        
        # Densification & pruning (every 100 steps)
        if step > 0 and step % 100 == 0:
            self.strategy.step_post_backward(
                params=gaussian_params,
                optimizers=self.optimizer,
                state=self.strategy_state,
                step=step,
                info=info,
            )
        
        # Optimizer step
        self.optimizer.step()
        self.optimizer.zero_grad()
        
        # Gradually increase SH degree
        if step > 0 and step % 1000 == 0:
            self.model.active_sh_degree = min(
                self.model.active_sh_degree + 1,
                self.model.sh_degree
            )
        
        return {
            'loss': loss.item(),
            'num_gaussians': self.model.num_gaussians,
        }
    
    def render_view(
        self,
        viewmat: torch.Tensor,
        K: torch.Tensor,
        width: int,
        height: int
    ) -> torch.Tensor:
        """Render from a viewpoint (no gradients)"""
        with torch.no_grad():
            gaussian_params = self.model.get_gaussian_params()
            colors, _, _ = self.renderer.render(
                gaussian_params,
                viewmat,
                K,
                width, height,
                sh_degree=self.model.sh_degree  # Use max SH degree for rendering
            )
        return colors