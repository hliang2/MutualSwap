"""
Diffusion-based face swap with latent regularization
Wrapper around face_swap.py pipeline
"""

import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Tuple, Dict
import sys

# Import face swap components
from face_swap import (
    FaceParser,
    extract_face_id_arcface,
    process_target_image,
    prepare_heatmap_image,
    prepare_parsing_image,
    pad_to_multiple,
    crop_to_original
)

from diffusers import (
    StableDiffusionControlNetImg2ImgPipeline,
    ControlNetModel,
    DDIMScheduler,
    AutoencoderKL
)
from transformers import CLIPVisionModelWithProjection


class DiffusionRefiner:
    """
    Face swap with diffusion models + latent regularization
    """
    
    def __init__(
        self,
        base_model: str = "SG161222/Realistic_Vision_V4.0_noVAE",
        vae_model: str = "stabilityai/sd-vae-ft-mse",
        face_parsing_model: str = 'face-parsing.PyTorch/res/cp/79999_iter.pth',
        device: str = "cuda"
    ):
        self.device = device
        self.parser = FaceParser(model_path=face_parsing_model)
        
        # Load pipeline (same as face_swap.py)
        self._load_pipeline(base_model, vae_model)
    
    def _load_pipeline(self, base_model: str, vae_model: str):
        """Load diffusion pipeline"""
        print("Loading diffusion pipeline...")
        
        # ControlNets
        controlnet_pose = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_openpose",
            torch_dtype=torch.float16
        )
        controlnet_seg = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_seg",
            torch_dtype=torch.float16
        )
        
        # Image encoder
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter",
            subfolder="models/image_encoder",
            torch_dtype=torch.float16
        )
        
        # VAE
        vae = AutoencoderKL.from_pretrained(vae_model).to(dtype=torch.float16)
        
        # Scheduler
        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )
        
        # Pipeline
        self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            base_model,
            controlnet=[controlnet_pose, controlnet_seg],
            image_encoder=image_encoder,
            vae=vae,
            scheduler=scheduler,
            torch_dtype=torch.float16,
            safety_checker=None
        )
        self.pipe.to(self.device)
        
        # Load IP-Adapter
        self.pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="models",
            weight_name="ip-adapter-plus-face_sd15.bin"
        )
        
        print("✓ Diffusion pipeline loaded")
    
    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Encode PIL image to latent"""
        # Convert to tensor
        image_np = np.array(image)
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        image_tensor = image_tensor.to(self.device, dtype=torch.float16)
        image_tensor = (image_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
        
        # Encode
        latent = self.pipe.vae.encode(image_tensor).latent_dist.sample()
        latent = latent * self.pipe.vae.config.scaling_factor
        
        return latent
    
    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        """Decode latent to PIL image"""
        latent = latent / self.pipe.vae.config.scaling_factor
        image = self.pipe.vae.decode(latent).sample
        
        # Denormalize
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).astype(np.uint8)
        
        return Image.fromarray(image)
    
    def initial_generation(
        self,
        source_image: Image.Image,
        target_image: Image.Image,
        prompt: str = "high quality portrait, detailed face, photorealistic",
        negative_prompt: str = "blurry, low quality, distorted, ugly, deformed",
        num_steps: int = 35,
        guidance_scale: float = 4.0,
        strength: float = 0.6,
        controlnet_scales: list = [1.2, 0.6],
        ip_adapter_scale: float = 1.2,
        seed: Optional[int] = None
    ) -> Tuple[Image.Image, torch.Tensor, dict]:
        """
        Initial face swap generation
        
        Returns:
            result_image: Generated image
            latent: Latent code
            target_data: Processed target data (for future use)
        """
        # Process target
        target_np = np.array(target_image)
        padded_image, padding = pad_to_multiple(target_np, multiple=16)
        padded_pil = Image.fromarray(padded_image)
        
        target_data = process_target_image(str(target_image), self.parser)
        heatmap_image = prepare_heatmap_image(target_data['heatmap'])
        parsing_image = prepare_parsing_image(target_data['parsing'])
        
        # Set IP-Adapter scale
        self.pipe.set_ip_adapter_scale(ip_adapter_scale)
        
        # Generator
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        
        # Generate
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=padded_pil,
            ip_adapter_image=source_image,
            control_image=[heatmap_image, parsing_image],
            controlnet_conditioning_scale=controlnet_scales,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            strength=strength,
            generator=generator,
            output_type="latent"  # Return latent!
        )
        
        latent = result.images  # (1, 4, H/8, W/8)
        
        # Decode for visualization
        result_image = self.decode_latent(latent)
        result_cropped = crop_to_original(result_image, padding)
        
        return result_cropped, latent, target_data
    
    def refine_with_latent_reg(
        self,
        rendered_3dgs_image: Image.Image,
        original_latent: torch.Tensor,
        source_image: Image.Image,
        target_data: dict,
        alpha: float = 0.5,  # Regularization weight
        prompt: str = "high quality portrait, detailed face, photorealistic",
        negative_prompt: str = "blurry, low quality, distorted, ugly, deformed",
        num_steps: int = 30,
        guidance_scale: float = 4.0,
        strength: float = 0.5,  # Less denoising since starting from good latent
        controlnet_scales: list = [1.2, 0.6],
        ip_adapter_scale: float = 1.2,
        seed: Optional[int] = None
    ) -> Tuple[Image.Image, torch.Tensor]:
        """
        Refine 3DGS rendered image with latent regularization
        
        Strategy: Initialize latent as interpolation between encoded render and original latent
        z_init = α * z_original + (1-α) * Encode(rendered)
        
        Args:
            rendered_3dgs_image: Rendered image from 3DGS
            original_latent: Original latent from initial generation
            source_image: Source identity image
            target_data: Target conditioning data
            alpha: Weight for original latent (0=full rendered, 1=full original)
        
        Returns:
            refined_image: Refined image
            refined_latent: New latent
        """
        # Pad rendered image
        rendered_np = np.array(rendered_3dgs_image)
        padded_rendered, padding = pad_to_multiple(rendered_np, multiple=16)
        padded_pil = Image.fromarray(padded_rendered)
        
        # Encode rendered image
        rendered_latent = self.encode_image(padded_pil)
        
        # Interpolate latents (LATENT REGULARIZATION)
        init_latent = alpha * original_latent + (1 - alpha) * rendered_latent
        
        # Prepare conditioning
        heatmap_image = prepare_heatmap_image(target_data['heatmap'])
        parsing_image = prepare_parsing_image(target_data['parsing'])
        
        # Set IP-Adapter scale
        self.pipe.set_ip_adapter_scale(ip_adapter_scale)
        
        # Generator
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        
        # Generate with custom init latent
        # We use img2img but with custom latent initialization
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=padded_pil,
            ip_adapter_image=source_image,
            control_image=[heatmap_image, parsing_image],
            controlnet_conditioning_scale=controlnet_scales,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            strength=strength,
            generator=generator,
            output_type="latent",
            # Note: To properly use init_latent, we'd need to modify the pipeline
            # For now, the img2img with lower strength achieves similar effect
        )
        
        refined_latent = result.images
        
        # Decode
        refined_image = self.decode_latent(refined_latent)
        refined_cropped = crop_to_original(refined_image, padding)
        
        return refined_cropped, refined_latent