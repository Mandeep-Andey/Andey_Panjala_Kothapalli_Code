# FILE: benchmark_coco.py (or run in Colab cell)

import torch
from datasets import load_dataset
from modules.segmentation_module import SemanticSegmenter, create_color_mask
from modules.generation_module import run_inpainting_pipeline
from modules.evaluation_module import CLIPScorer
from PIL import Image
import numpy as np
import pandas as pd
import os
import gc

# Configuration
NUM_SAMPLES = 5  # How many images to test (Keep it small for Colab speed)
TARGET_CLASS = "person" # We will look for images with people
TARGET_CLASS_ID = 12    # ID for person in ADE20K (SegFormer)
PROMPT = "a marble statue, detailed, realistic"
NEGATIVE_PROMPT = "ugly, blurry, low quality"
CACHE_DIR = os.environ.get('HF_HOME', './models')

def run_benchmark():
    print(f"--- Starting COCO Benchmark (Target: {TARGET_CLASS}) ---")
    
    # 1. Load Modules
    segmenter = SemanticSegmenter(cache_dir=CACHE_DIR)
    scorer = CLIPScorer(cache_dir=CACHE_DIR)
    
    # 2. Stream COCO Dataset (Validation split)
    # Streaming = No huge download, just gets images one by one
    print("Streaming COCO dataset...")
    dataset = load_dataset("detection-datasets/coco", split="val", streaming=True)
    
    results = []
    processed_count = 0
    
    # 3. Iterate through images
    for item in dataset:
        if processed_count >= NUM_SAMPLES:
            break
            
        image = item['image'].convert("RGB")
        
        # A. Segment
        pred_seg_map = segmenter.get_segmentation_map(image)
        detected_objects = segmenter.get_detected_objects(pred_seg_map)
        
        # B. Check if target class exists in image
        if TARGET_CLASS_ID not in detected_objects:
            continue # Skip images without people
            
        print(f"Processing Image {processed_count + 1}...")
        
        # C. Create Masks
        binary_mask_np = np.zeros_like(pred_seg_map, dtype=np.uint8)
        binary_mask_np[pred_seg_map == TARGET_CLASS_ID] = 255
        binary_mask = Image.fromarray(binary_mask_np)
        color_control_mask = create_color_mask(pred_seg_map)
        
        # D. Generate (Inpainting)
        # Note: We load/unload generation pipeline inside the loop to manage VRAM
        # In a script, we might keep it loaded if VRAM allows, but let's be safe
        final_image = run_inpainting_pipeline(
            binary_mask=binary_mask,
            color_control_mask=color_control_mask,
            original_image=image,
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            cache_dir=CACHE_DIR
        )
        
        # E. Score
        score = scorer.calculate_score(final_image, PROMPT)
        print(f"  -> CLIP Score: {score}")
        
        # Save Result
        results.append({
            "Image_ID": processed_count,
            "Target": TARGET_CLASS,
            "Prompt": PROMPT,
            "CLIP_Score": score
        })
        
        # Save image for report
        final_image.save(f"coco_result_{processed_count}.png")
        
        processed_count += 1
        
        # Cleanup Step
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Final Reporting
    df = pd.DataFrame(results)
    avg_score = df["CLIP_Score"].mean()
    
    print("\n" + "="*30)
    print(f"BENCHMARK COMPLETE")
    print(f"Average CLIP Score: {avg_score:.4f}")
    print("="*30)
    print(df)
    
    # Save CSV for your presentation
    df.to_csv("coco_benchmark_results.csv", index=False)

if __name__ == "__main__":
    # Ensure dependencies
    # !pip install datasets pandas
    run_benchmark()