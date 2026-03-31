import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from transformers import CLIPModel, CLIPProcessor

class CLIPInterpretability:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Identity for ViT layers in HuggingFace CLIP
        # 'vit-base-patch32' has 12 layers. We'll target the last layer norm
        self.target_layers = [self.model.vision_model.encoder.layers[-1].layer_norm1]

    def reshape_transform(self, tensor, height=7, width=7):
        """
        ViT outputs (Batch, N_patches+1, Dim). We drop CLS and reshape.
        For patch-32 and 224x224, we have (224/32)^2 = 49 patches.
        """
        result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
        # Move channel to the 2nd position (PyTorch format)
        result = result.permute(0, 3, 1, 2)
        return result

    def explain_image_text(self, image_path, text):
        """
        Generates a Grad-CAM heatmap for the given text query.
        """
        image = Image.open(image_path).convert("RGB")
        text_inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_features = self.model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        image_inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        
        # 1. Custom Target for Grad-CAM: Maximizing Similarity to the given text
        class SimilarityTarget:
            def __init__(self, text_embed):
                self.text_embed = text_embed
                
            def __call__(self, model_output):
                # model_output will be vision_model output from Grad-CAM
                # We want to increase dot product with text_embed
                # Need to normalize first
                image_embed = model_output / model_output.norm(dim=-1, keepdim=True)
                return (image_embed * self.text_embed).sum()

        cam = GradCAM(model=self.model.vision_model, 
                      target_layers=self.target_layers, 
                      reshape_transform=self.reshape_transform)
        
        # Convert image to numpy for visualization
        rgb_img = np.array(image.resize((224, 224))) / 255.0
        
        # Targets for maximizing alignment with text
        targets = [SimilarityTarget(text_features)]
        
        # NOTE: This implementation might require minor adjustments 
        # depending on current pytorch-grad-cam version compatibility with ViTs
        grayscale_cam = cam(input_tensor=inputs['pixel_values'], targets=targets)
        grayscale_cam = grayscale_cam[0, :]
        
        # Overlay
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        
        return visualization

def visualize_diagnostics(img_path, pos_text, neg_text):
    """
    Comparison: Where does CLIP look for the 'Seeing' vs 'Hallucinating' attribute?
    """
    explainer = CLIPInterpretability()
    
    print(f"Generating Saliency for Postive: '{pos_text}'")
    vis_pos = explainer.explain_image_text(img_path, pos_text)
    
    print(f"Generating Saliency for Negative: '{neg_text}'")
    vis_neg = explainer.explain_image_text(img_path, neg_text)
    
    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(vis_pos); axes[0].set_title(f"Positive: {pos_text}"); axes[0].axis('off')
    axes[1].imshow(vis_neg); axes[1].set_title(f"Negative: {neg_text}"); axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig("interpretability_report.png")
    plt.show()

if __name__ == "__main__":
    # visualize_diagnostics("path/to/img.jpg", "red dog", "blue dog")
    pass
