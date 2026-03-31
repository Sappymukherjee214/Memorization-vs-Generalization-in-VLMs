import torch
from transformers import CLIPModel, CLIPProcessor, BlipProcessor, BlipModel
from PIL import Image
import torch.nn.functional as F

class VLMRunner:
    def __init__(self, model_type="clip"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_type = model_type
        
        if model_type == "clip":
            print("Loading CLIP (openai/clip-vit-base-patch32)...")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        elif model_type == "blip":
            print("Loading BLIP (Salesforce/blip-itm-base-flickr)...")
            self.model = BlipModel.from_pretrained("Salesforce/blip-image-captioning-base").to(self.device).eval()
            self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def get_image_features(self, images):
        """
        Takes a list of PIL Images, returns normalized tensors.
        """
        inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            if self.model_type == "clip":
                image_features = self.model.get_image_features(**inputs)
            else: # BLIP base model
                # Note: BLIP base is generative, but we extract the vision encoder features
                image_features = self.model.get_image_features(**inputs).last_hidden_state[:, 0, :]
        return F.normalize(image_features, p=2, dim=-1)

    def get_text_features(self, texts):
        """
        Takes a list of strings, returns normalized tensors.
        """
        inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            if self.model_type == "clip":
                text_features = self.model.get_text_features(**inputs)
            else: # BLIP base text model
                text_features = self.model.get_text_features(**inputs).last_hidden_state[:, 0, :]
        return F.normalize(text_features, p=2, dim=-1)

    def compute_similarity(self, image_feat, text_feat):
        """
        Computes cosine similarity between image and text features (dot product if normalized).
        """
        return torch.matmul(image_feat, text_feat.T)

if __name__ == "__main__":
    # Smoke test
    # runner = VLMRunner("clip")
    # print("Ready.")
    pass
