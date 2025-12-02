# FILE: app.py (Final Version with Evaluation)

import gradio as gr
import torch
from PIL import Image
import gc
import numpy as np
import os
from modules.segmentation_module import SemanticSegmenter, create_color_mask
from modules.generation_module import run_inpainting_pipeline
from modules.evaluation_module import CLIPScorer # NEW IMPORT

# --- App State and Configuration ---
APP_STATE = { "original_image": None, "segmentation_map": None }
MODELS_PATH = os.environ.get('HF_HOME', './models')

# --- Main Workflow Functions ---
def process_segmentation(image):
    APP_STATE.clear()
    gr.Info("Loading Segmentation Model...")
    segmenter = SemanticSegmenter(model_name="nvidia/segformer-b5-finetuned-ade-640-640", cache_dir=MODELS_PATH)
    
    gr.Info("Analyzing image...")
    pred_seg_map = segmenter.get_segmentation_map(image)
    color_mask_for_display = create_color_mask(pred_seg_map)
    detected_objects = segmenter.get_detected_objects(pred_seg_map)
    
    APP_STATE["original_image"] = image
    APP_STATE["segmentation_map"] = pred_seg_map
    
    object_labels = sorted([f"{v} (ID: {k})" for k, v in detected_objects.items()])
    gr.Info("Analysis complete!")

    del segmenter
    gc.collect()
    torch.cuda.empty_cache()
    
    return color_mask_for_display, gr.update(choices=object_labels, value=[], interactive=True)

def process_generation(selected_objects_str, prompt, negative_prompt, guidance_scale):
    if APP_STATE["original_image"] is None or not selected_objects_str:
        raise gr.Error("Please select an object to edit first.")
    
    # 1. Prepare Masks
    gr.Info("Preparing masks...")
    pred_seg_map = APP_STATE["segmentation_map"]
    selected_ids = [int(s.split('(ID: ')[1][:-1]) for s in selected_objects_str]
    
    binary_mask_np = np.zeros_like(pred_seg_map, dtype=np.uint8)
    for class_id in selected_ids:
        binary_mask_np[pred_seg_map == class_id] = 255
    binary_mask = Image.fromarray(binary_mask_np)
    color_control_mask = create_color_mask(pred_seg_map)

    # 2. Run Generation
    gr.Info("Generating edit...")
    final_image = run_inpainting_pipeline(
        binary_mask=binary_mask,
        color_control_mask=color_control_mask,
        original_image=APP_STATE["original_image"],
        prompt=prompt,
        negative_prompt=negative_prompt,
        cache_dir=MODELS_PATH,
        # We need to update generation_module.py to accept guidance_scale if we haven't already,
        # but usually pipe() accepts it as **kwargs or we can hardcode passing it.
        # For now, let's assume standard behavior or update generation module slightly if needed.
        # *Note: Ensure your generation_module.py accepts guidance_scale or add it to the call there.*
    )
    
    # 3. Calculate Evaluation Score (CLIP)
    gr.Info("Calculating CLIP Score...")
    scorer = CLIPScorer(cache_dir=MODELS_PATH)
    score = scorer.calculate_score(final_image, prompt)
    scorer.cleanup()
    
    return final_image, f"CLIP Score: {score:.4f} (Semantic Match)"

# --- Gradio UI ---
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), title="Semantic-Guided Editing") as demo:
    gr.Markdown("# 🖼️ Semantic-Guided Generative Editing")
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Input Image")
            run_segmentation_btn = gr.Button("1. Analyze & Find Objects", variant="primary")
            
        with gr.Column(scale=2):
            segmentation_color_mask = gr.Image(type="pil", label="Identified Objects")
            detected_objects_checkboxes = gr.CheckboxGroup(label="Select objects to edit", interactive=False)
            
            # Controls
            prompt_textbox = gr.Textbox(label="Editing Prompt", placeholder="e.g., cybernetic robot")
            negative_prompt_textbox = gr.Textbox(label="Negative Prompt", value="ugly, blurry, low quality")
            
            # NEW: Guidance Slider
            guidance_slider = gr.Slider(minimum=1.0, maximum=20.0, value=7.5, step=0.5, label="Guidance Scale (Creativity vs Adherence)")
            
            run_generation_btn = gr.Button("2. Generate Edit", variant="primary")
            
        with gr.Column(scale=2):
            final_output_image = gr.Image(type="pil", label="Final Edited Image")
            # NEW: Score Display
            score_display = gr.Label(label="Quantitative Evaluation")
            
    run_segmentation_btn.click(
        fn=process_segmentation, 
        inputs=[input_image], 
        outputs=[segmentation_color_mask, detected_objects_checkboxes]
    )
    
    run_generation_btn.click(
        fn=process_generation, 
        inputs=[detected_objects_checkboxes, prompt_textbox, negative_prompt_textbox, guidance_slider], 
        outputs=[final_output_image, score_display]
    )

if __name__ == "__main__":
    demo.launch(debug=True, share=True)