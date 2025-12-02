# FILE: app.py

import gradio as gr
import torch
from PIL import Image
import gc
import numpy as np
import os
from modules.segmentation_module import SemanticSegmenter, create_color_mask
from modules.generation_module import run_inpainting_pipeline

# --- App State and Configuration ---
APP_STATE = { "original_image": None, "segmentation_map": None }
MODELS_PATH = os.environ.get('HF_HOME', './models')

# --- Main Workflow Functions ---
def process_segmentation(image):
    APP_STATE.clear()
    gr.Info("Loading Segmentation Model (SegFormer-b5)...")
    segmenter = SemanticSegmenter(model_name="nvidia/segformer-b5-finetuned-ade-640-640", cache_dir=MODELS_PATH)
    
    gr.Info("Analyzing image and finding objects...")
    pred_seg_map = segmenter.get_segmentation_map(image)
    color_mask_for_display = create_color_mask(pred_seg_map)
    detected_objects = segmenter.get_detected_objects(pred_seg_map)
    
    APP_STATE["original_image"] = image
    APP_STATE["segmentation_map"] = pred_seg_map
    
    object_labels = sorted([f"{v} (ID: {k})" for k, v in detected_objects.items()])
    gr.Info("Analysis complete! Select objects from the list to edit.")

    # Clean up segmentation model from VRAM
    del segmenter
    gc.collect()
    torch.cuda.empty_cache()
    
    return color_mask_for_display, gr.update(choices=object_labels, value=[], interactive=True)

def process_generation(selected_objects_str, prompt, negative_prompt):
    if APP_STATE["original_image"] is None or not selected_objects_str:
        raise gr.Error("Please run segmentation (Step 1) and select at least one object first.")
    if not prompt:
        raise gr.Error("Please enter an editing prompt.")

    gr.Info("Creating custom masks for generation...")
    pred_seg_map = APP_STATE["segmentation_map"]
    
    # 1. Create the BINARY mask for the inpainting area
    selected_ids = [int(s.split('(ID: ')[1][:-1]) for s in selected_objects_str]
    binary_mask_np = np.zeros_like(pred_seg_map, dtype=np.uint8)
    for class_id in selected_ids:
        binary_mask_np[pred_seg_map == class_id] = 255
    binary_mask = Image.fromarray(binary_mask_np)
    
    # 2. Create the COLOR mask for ControlNet guidance
    color_control_mask = create_color_mask(pred_seg_map)

    gr.Info("Starting generative inpainting process... This will take a moment.")
    final_image = run_inpainting_pipeline(
        binary_mask=binary_mask,
        color_control_mask=color_control_mask,
        original_image=APP_STATE["original_image"],
        prompt=prompt,
        negative_prompt=negative_prompt, # NEW: Pass the user's negative prompt
        cache_dir=MODELS_PATH
    )
    
    gr.Info("Edit complete!")
    return final_image

# --- Gradio UI Definition ---
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), title="Semantic-Guided Editing") as demo:
    gr.Markdown("# 🖼️ Semantic-Guided Generative Editing")
    gr.Markdown("An end-to-end pipeline for targeted image editing. Upload an image, find objects, then describe your edit!")
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Input Image")
            run_segmentation_btn = gr.Button("1. Analyze & Find Objects", variant="primary")
        with gr.Column(scale=2):
            segmentation_color_mask = gr.Image(type="pil", label="Identified Objects")
            detected_objects_checkboxes = gr.CheckboxGroup(label="Select objects to edit", interactive=False)
            
            # --- Prompting Section ---
            prompt_textbox = gr.Textbox(label="Enter your editing prompt", placeholder="e.g., a car made of wood")
            
            # NEW: Negative Prompt Input
            negative_prompt_textbox = gr.Textbox(
                label="Negative Prompt (Optional)", 
                value="ugly, blurry, low quality, deformed, distorted, bad anatomy, worst quality, watermark, text",
                placeholder="Things you want to avoid in the image..."
            )
            
            run_generation_btn = gr.Button("2. Generate Edit", variant="primary")
        with gr.Column(scale=2):
            final_output_image = gr.Image(type="pil", label="Final Edited Image")
            
    run_segmentation_btn.click(
        fn=process_segmentation, 
        inputs=[input_image], 
        outputs=[segmentation_color_mask, detected_objects_checkboxes]
    )
    
    # Updated to include negative_prompt_textbox
    run_generation_btn.click(
        fn=process_generation, 
        inputs=[detected_objects_checkboxes, prompt_textbox, negative_prompt_textbox], 
        outputs=[final_output_image]
    )

if __name__ == "__main__":
    demo.launch(debug=True, share=True)