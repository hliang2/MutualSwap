"""
Complete Face Swap Pipeline - Single Script
Takes target and source images, outputs face-swapped result

Usage:
    python face_swap.py --target target.jpg --source source.jpg --output result.png

Requirements:
    pip install torch torchvision opencv-python numpy pillow
    pip install mediapipe insightface onnxruntime
    pip install diffusers transformers accelerate safetensors
    
    # Face parsing model (one-time setup)
    git clone https://github.com/zllrunning/face-parsing.PyTorch
"""

import os
import sys
import cv2
import numpy as np
import torch
from PIL import Image
import argparse

# MediaPipe and InsightFace
import mediapipe as mp
from insightface.app import FaceAnalysis

# Diffusers
from diffusers import (
    StableDiffusionControlNetImg2ImgPipeline,
    ControlNetModel,
    DDIMScheduler,
    AutoencoderKL
)
from diffusers import ControlNetModel
from transformers import CLIPVisionModelWithProjection


# ============================================================================
# STEP 1: CONDITION EXTRACTION
# ============================================================================

# Add face-parsing.PyTorch to path
FACE_PARSING_DIR = 'face-parsing.PyTorch'
if os.path.exists(FACE_PARSING_DIR):
    sys.path.insert(0, FACE_PARSING_DIR)


class FaceParser:
    """Face parsing using BiSeNet"""
    def __init__(self, model_path='face-parsing.PyTorch/res/cp/79999_iter.pth'):
        from model import BiSeNet
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = BiSeNet(n_classes=19)
        self.net.load_state_dict(torch.load(model_path, map_location=self.device))
        self.net.to(self.device)
        self.net.eval()
        
    def parse(self, image):
        """Parse face image and return segmentation map"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        orig_size = image.size
        image_resized = image.resize((512, 512), Image.BILINEAR)
        
        img_tensor = torch.from_numpy(np.array(image_resized)).float()
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
        img_tensor = (img_tensor / 255.0 - 0.5) / 0.5
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            out = self.net(img_tensor)[0]
            parsing = out.squeeze(0).argmax(0).cpu().numpy()
        
        parsing_resized = cv2.resize(
            parsing.astype(np.uint8), 
            orig_size, 
            interpolation=cv2.INTER_NEAREST
        )
        
        return parsing_resized
    
    def to_one_hot(self, parsing_map, num_classes=19):
        """Convert parsing map to one-hot encoding"""
        h, w = parsing_map.shape
        one_hot = np.zeros((num_classes, h, w), dtype=np.float32)
        for i in range(num_classes):
            one_hot[i] = (parsing_map == i).astype(np.float32)
        return one_hot


def pad_to_multiple(image, multiple=16):
    """Pad image to nearest multiple of 16"""
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    h, w = image.shape[:2]
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    
    pad_h = new_h - h
    pad_w = new_w - w
    
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    
    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, 
        cv2.BORDER_REFLECT
    )
    
    return padded, (top, bottom, left, right)


def extract_landmarks_mediapipe(image):
    """Extract 68 landmarks using MediaPipe"""
    mp_face_mesh = mp.solutions.face_mesh
    
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:
        
        results = face_mesh.process(image)
        
        if not results.multi_face_landmarks:
            raise ValueError("No face detected in target image")
        
        landmarks = results.multi_face_landmarks[0]
        h, w = image.shape[:2]
        
        landmarks_468 = np.array([
            [lm.x * w, lm.y * h] for lm in landmarks.landmark
        ])
        
        # MediaPipe 468 to standard 68-point mapping
        indices_68 = [
            *range(0, 17),
            70, 63, 105, 66, 107,
            336, 296, 334, 293, 300,
            168, 6, 197, 195, 5, 4, 1, 19, 94,
            33, 160, 158, 133, 153, 144,
            362, 385, 387, 263, 373, 380,
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 308,
            78, 191, 80, 81, 82, 13, 312, 311
        ]
        
        landmarks_68 = landmarks_468[indices_68]
        
        return landmarks_68


def landmarks_to_heatmap(landmarks, image_shape, sigma=2.0):
    """Convert landmarks to heatmap"""
    h, w = image_shape
    num_landmarks = len(landmarks)
    heatmap = np.zeros((h, w, num_landmarks), dtype=np.float32)
    
    x = np.arange(w)
    y = np.arange(h)
    xx, yy = np.meshgrid(x, y)
    
    for i, (lx, ly) in enumerate(landmarks):
        gaussian = np.exp(-((xx - lx)**2 + (yy - ly)**2) / (2 * sigma**2))
        heatmap[:, :, i] = gaussian
    
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    return heatmap


def extract_face_id_arcface(image):
    """Extract face ID embedding using InsightFace (ArcFace)"""
    app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(640, 640))
    
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    faces = app.get(image_bgr)
    
    if len(faces) == 0:
        raise ValueError("No face detected in source image")
    
    face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    embedding = face.embedding
    
    return embedding


def process_target_image(image_path, parser):
    """Extract landmarks and parsing from target image"""
    print(f"Processing target image: {image_path}")
    
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image)
    orig_h, orig_w = image_np.shape[:2]
    
    # Pad to multiple of 16
    padded_image, padding = pad_to_multiple(image_np, multiple=16)
    print(f"  Original: {orig_w}x{orig_h} â†’ Padded: {padded_image.shape[1]}x{padded_image.shape[0]}")
    
    # Extract landmarks
    print("  Extracting landmarks...")
    landmarks = extract_landmarks_mediapipe(padded_image)
    heatmap = landmarks_to_heatmap(landmarks, padded_image.shape[:2], sigma=3.0)
    
    # Extract face parsing
    print("  Parsing face...")
    parsing_map = parser.parse(padded_image)
    parsing_one_hot = parser.to_one_hot(parsing_map)
    
    return {
        'padded_image': padded_image,
        'heatmap': heatmap,
        'parsing': parsing_one_hot,
        'padding': padding
    }


def process_source_image(image_path):
    """Extract face ID embedding from source image"""
    print(f"Processing source image: {image_path}")
    
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image)
    
    print("  Extracting face ID embedding...")
    embedding = extract_face_id_arcface(image_np)
    
    return embedding, image


# ============================================================================
# STEP 2: FACE SWAP GENERATION
# ============================================================================

def prepare_heatmap_image(heatmap):
    """Convert heatmap (H, W, 68) to RGB image for ControlNet"""
    heatmap_sum = heatmap.sum(axis=2)
    heatmap_sum = (heatmap_sum - heatmap_sum.min()) / (heatmap_sum.max() - heatmap_sum.min() + 1e-8)
    heatmap_rgb = np.stack([heatmap_sum] * 3, axis=-1)
    heatmap_rgb = (heatmap_rgb * 255).astype(np.uint8)
    return Image.fromarray(heatmap_rgb)


def prepare_parsing_image(parsing_one_hot):
    """Convert one-hot parsing (19, H, W) to RGB image for ControlNet"""
    parsing_map = np.argmax(parsing_one_hot, axis=0)
    
    colors = np.array([
        [0, 0, 0], [204, 0, 0], [76, 153, 0], [204, 204, 0],
        [51, 51, 255], [204, 0, 204], [0, 255, 255], [255, 204, 204],
        [102, 51, 0], [255, 0, 0], [102, 204, 0], [255, 255, 0],
        [0, 0, 153], [0, 0, 204], [255, 51, 153], [0, 204, 204],
        [0, 51, 0], [255, 153, 51], [0, 204, 0]
    ], dtype=np.uint8)
    
    parsing_rgb = colors[parsing_map]
    return Image.fromarray(parsing_rgb)


def crop_to_original(image, padding):
    """Crop padded image back to original size"""
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    top, bottom, left, right = padding
    h, w = image.shape[:2]
    
    crop_top = top
    crop_bottom = h - bottom
    crop_left = left
    crop_right = w - right
    
    cropped = image[crop_top:crop_bottom, crop_left:crop_right]
    return Image.fromarray(cropped)


def run_face_swap(
    target_data,
    source_image,
    output_path,
    base_model="SG161222/Realistic_Vision_V4.0_noVAE",
    vae_model="stabilityai/sd-vae-ft-mse",
    prompt="high quality portrait, detailed face, photorealistic",
    negative_prompt="blurry, low quality, distorted, ugly, deformed, monochrome",
    num_steps=35,
    guidance_scale=4.0,
    strength=0.6,
    controlnet_scales=[0.2, 0.6],
    ip_adapter_scale=0.8,
    seed=42
):
    """Run face swap with IP-Adapter + Dual ControlNet"""
    
    print("\n" + "="*60)
    print("Initializing Face Swap Pipeline")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    # Prepare images
    padded_image = Image.fromarray(target_data['padded_image'])
    heatmap_image = prepare_heatmap_image(target_data['heatmap'])
    parsing_image = prepare_parsing_image(target_data['parsing'])
    
    # Load ControlNets
    print("Loading ControlNet models...")
    controlnet_pose = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_openpose",
        torch_dtype=torch.float16
    )
    controlnet_seg = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_seg",
        torch_dtype=torch.float16
    )
    
    # Load image encoder
    print("Loading CLIP image encoder...")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter",
        subfolder="models/image_encoder",
        torch_dtype=torch.float16
    )
    
    # Load VAE
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(vae_model).to(dtype=torch.float16)
    
    # Setup scheduler
    noise_scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )
    
    # Load pipeline
    print("Loading Stable Diffusion pipeline...")
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        base_model,
        controlnet=[controlnet_pose, controlnet_seg],
        image_encoder=image_encoder,
        vae=vae,
        scheduler=noise_scheduler,
        torch_dtype=torch.float16,
        safety_checker=None
    )
    pipe.to(device)
    pipe.enable_model_cpu_offload()
    
    # Load IP-Adapter
    print("Loading IP-Adapter weights...")
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="models",
        weight_name="ip-adapter-plus-face_sd15.bin"
    )
    pipe.set_ip_adapter_scale(ip_adapter_scale)
    
    # Generate
    print("\n" + "-"*60)
    print("Generating face swap...")
    print(f"  Steps: {num_steps}, CFG: {guidance_scale}, Strength: {strength}")
    print("-"*60)
    
    generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=padded_image,
        ip_adapter_image=source_image,
        control_image=[heatmap_image, parsing_image],
        controlnet_conditioning_scale=controlnet_scales,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        strength=strength,
        generator=generator
    ).images[0]
    
    # Crop back to original size
    print("Cropping to original size...")
    result_cropped = crop_to_original(result, target_data['padding'])
    result_cropped.save(output_path)
    
    print(f"âœ“ Result saved to: {output_path}")
    
    return result_cropped


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def face_swap_pipeline(
    target_image_path,
    source_image_path,
    output_path,
    face_parsing_model='face-parsing.PyTorch/res/cp/79999_iter.pth',
    **kwargs
):
    """
    Complete face swap pipeline
    
    Args:
        target_image_path: Path to target image (pose/scene)
        source_image_path: Path to source image (face to swap)
        output_path: Where to save the result
        face_parsing_model: Path to face parsing model
        **kwargs: Additional parameters for face swap generation
    """
    
    print("\n" + "="*60)
    print("FACE SWAP PIPELINE")
    print("="*60)
    print(f"Target: {target_image_path}")
    print(f"Source: {source_image_path}")
    print(f"Output: {output_path}")
    print("="*60 + "\n")
    
    # Initialize face parser
    print("Loading face parsing model...")
    parser = FaceParser(model_path=face_parsing_model)
    
    # Step 1: Extract conditions
    target_data = process_target_image(target_image_path, parser)
    source_embedding, source_image = process_source_image(source_image_path)
    
    # Step 2: Generate face swap
    result = run_face_swap(
        target_data=target_data,
        source_image=source_image,
        output_path=output_path,
        **kwargs
    )
    
    print("\n" + "="*60)
    print("FACE SWAP COMPLETE!")
    print("="*60)
    
    return result


def main():
    parser = argparse.ArgumentParser(description='Face Swap using Diffusion Models')
    parser.add_argument('--target', type=str, required=True, help='Path to target image')
    parser.add_argument('--source', type=str, required=True, help='Path to source image')
    parser.add_argument('--output', type=str, default='output.png', help='Output path')
    parser.add_argument('--prompt', type=str, default='high quality portrait, detailed face, photorealistic', help='Text prompt')
    parser.add_argument('--steps', type=int, default=35, help='Number of inference steps')
    parser.add_argument('--cfg', type=float, default=4.0, help='Guidance scale')
    parser.add_argument('--strength', type=float, default=0.6, help='img2img strength')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    face_swap_pipeline(
        target_image_path=args.target,
        source_image_path=args.source,
        output_path=args.output,
        prompt=args.prompt,
        num_steps=args.steps,
        guidance_scale=args.cfg,
        strength=args.strength,
        seed=args.seed
    )


if __name__ == '__main__':
    main()