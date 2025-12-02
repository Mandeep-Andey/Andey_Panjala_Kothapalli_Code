# FILE: /modules/generation_module.py

import torch
from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel, UniPCMultistepScheduler
from PIL import Image
import gc
import os

def get_safe_dimensions(orig_w, orig_h, max_size=512):
    """
    Calculates new dimensions that:
    1. Maintain the aspect ratio.
    2. Ensure the longest side is <= max_size (to save VRAM).
    3. Ensure both dimensions are multiples of 8 (required by VAE).
    """
    ratio = min(max_size / orig_w, max_size / orig_h)
    new_w = int(orig_w * ratio)
    new_h = int(orig_h * ratio)
    
    # Round down to nearest multiple of 8
    new_w = new_w - (new_w % 8)
    new_h = new_h - (new_h % 8)
    
    return new_w, new_h

def run_inpainting_pipeline(
    binary_mask: Image.Image,
    color_control_mask: Image.Image,
    original_image: Image.Image,
    prompt: str,
    negative_prompt: str = "ugly, blurry, low quality, deformed, distorted, bad anatomy, worst quality",
    guidance_scale: float = 7.5,
    cache_dir: str = None
):
    """
    Loads models and runs the dedicated ControlNet Inpainting pipeline with aspect ratio preservation.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Store original size to resize back later
    original_size = original_image.size # (width, height)
    
    # Define models
    CONTROLNET_MODEL_NAME = "lllyasviel/control_v11p_sd15_seg"
    INPAINTING_MODEL_NAME = "runwayml/stable-diffusion-inpainting"

    print(f"Loading ControlNet and Inpainting models...")
    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_MODEL_NAME, torch_dtype=torch.float16, cache_dir=cache_dir
    )
    
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        INPAINTING_MODEL_NAME,
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
        cache_dir=cache_dir
    ).to(device)
    
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    print("Models loaded.")

    # --- NEW: Dynamic Resizing Logic ---
    # Calculate safe dimensions (e.g., if input is 1920x1080, new might be 512x288)
    safe_w, safe_h = get_safe_dimensions(original_size[0], original_size[1], max_size=512)
    print(f"Original size: {original_size}. Processing at safe size: {(safe_w, safe_h)}")

    # Resize inputs to the safe size
    original_image_resized = original_image.resize((safe_w, safe_h), Image.LANCZOS)
    binary_mask_resized = binary_mask.resize((safe_w, safe_h), Image.NEAREST).convert("L")
    color_control_mask_resized = color_control_mask.resize((safe_w, safe_h), Image.NEAREST)
    
    # Run the Pipeline
    print("Running dedicated ControlNet Inpainting pipeline...")
    generator = torch.manual_seed(42)
    
    generated_image = pipe(
        prompt=prompt,
        image=original_image_resized,
        mask_image=binary_mask_resized,
        control_image=color_control_mask_resized,
        negative_prompt=negative_prompt,
        num_inference_steps=30,
        guidance_scale=guidance_scale,
        generator=generator,
        height=safe_h, # Explicitly tell SD the height
        width=safe_w   # Explicitly tell SD the width
    ).images[0]
    
    # --- NEW: Resize back to original resolution ---
    print("Resizing result back to original dimensions...")
    final_image = generated_image.resize(original_size, Image.LANCZOS)
    
    # Clean up GPU memory
    print("Cleaning up GPU memory...")
    del pipe
    del controlnet
    gc.collect()
    torch.cuda.empty_cache()
    
    return final_image