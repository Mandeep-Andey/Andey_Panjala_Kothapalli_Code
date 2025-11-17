import torch
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler,
)
from PIL import Image
import gc
import os


def run_generation_pipeline(
    control_mask,
    original_image,
    prompt,
    negative_prompt="ugly, blurry, low quality",
    cache_dir=None,
):
    """
    Loads models, runs ControlNet generation and inpainting, and cleans up memory.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 1. Load Generative Models (with caching) ---
    print("Loading ControlNet and Stable Diffusion models...")
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_seg",
        torch_dtype=torch.float16,
        cache_dir=cache_dir,
    )

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
        cache_dir=cache_dir,
    ).to(device)

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    print("Models loaded.")

    # --- 2. Prepare Images ---
    target_size = (512, 512)
    control_mask_resized = control_mask.resize(target_size)
    original_image_resized = original_image.resize(target_size)

    # --- 3. Run Generation ---
    print("Running controlled generation...")
    generator = torch.manual_seed(42)
    generated_image = pipe(
        prompt,
        image=control_mask_resized,
        negative_prompt=negative_prompt,
        num_inference_steps=25,
        guidance_scale=7.5,
        generator=generator,
    ).images[0]

    # --- 4. Inpaint the result ---
    print("Inpainting generated content into original image...")
    # Mask for compositing needs to be grayscale
    composite_mask = control_mask_resized.convert("L")
    final_image = Image.composite(
        generated_image, original_image_resized, composite_mask
    )

    # --- 5. CRITICAL: VRAM Cleanup ---
    print("Cleaning up GPU memory...")
    del pipe
    del controlnet
    gc.collect()
    torch.cuda.empty_cache()

    return final_image
