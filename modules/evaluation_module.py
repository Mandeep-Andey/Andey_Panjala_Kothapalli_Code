import torch
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
from PIL import Image
import gc

class CLIPScorer:
    def __init__(self, cache_dir=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = "openai/clip-vit-base-patch32"
        print(f"Loading CLIP model for evaluation on {self.device}...")
        
        # Load model components
        self.model = CLIPModel.from_pretrained(self.model_name, cache_dir=cache_dir).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_name, cache_dir=cache_dir)
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_name, cache_dir=cache_dir)

    def calculate_score(self, image: Image.Image, prompt: str) -> float:
        """
        Calculates the cosine similarity between the image and the text prompt.
        Returns a score between 0 and 1 (higher is better).
        """
        # Prepare inputs
        inputs = self.processor(
            text=[prompt], 
            images=image, 
            return_tensors="pt", 
            padding=True
        ).to(self.device)
        
        # Calculate features
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # The logits_per_image indicates similarity
        # We normalize it to a 0-1 range for easier reading
        logits_per_image = outputs.logits_per_image
        score = logits_per_image.item() / 100.0 
        
        return round(score, 4)

    def cleanup(self):
        """Free up VRAM"""
        del self.model
        del self.processor
        del self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()