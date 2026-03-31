import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from models import VLMRunner
from PIL import Image

def plot_embeddings(model_type, images, labels, attributes, title="VLM Embedding Space (t-SNE)"):
    """
    Project VLM embeddings to 2D and plot.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner = VLMRunner(model_type)
    
    # 1. Get Image features
    print(f"Extracting features for {len(images)} images...")
    feats = runner.get_image_features(images).cpu().numpy()
    
    # 2. t-SNE projection
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=min(30, len(images)-1), random_state=42)
    proj = tsne.fit_transform(feats)
    
    # 3. Plotting
    plt.figure(figsize=(12, 8))
    
    # Unique colors for attributes
    unique_attrs = sorted(list(set(attributes)))
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_attrs)))
    attr_to_color = dict(zip(unique_attrs, colors))
    
    for i, attr in enumerate(attributes):
        plt.scatter(proj[i, 0], proj[i, 1], color=attr_to_color[attr], label=attr if attr not in plt.gca().get_legend_handles_labels()[1] else "")
        plt.text(proj[i, 0], proj[i, 1], labels[i], fontsize=8, alpha=0.7)
    
    plt.title(f"{title} - {model_type.upper()}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"embedding_space_{model_type}.png")
    plt.show()
    print(f"Plot saved to embedding_space_{model_type}.png")

if __name__ == "__main__":
    # Demo logic: Load some dummy images/labels for now
    # Ideally, you'd run this from a script that has the real data.
    pass
