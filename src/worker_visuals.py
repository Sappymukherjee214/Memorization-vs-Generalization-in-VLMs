import matplotlib.pyplot as plt
import numpy as np
import os

def generate_mock_visuals():
    print("Generating representative research outputs...")
    
    # 1. Mock Grad-CAM (Saliency Map)
    print("Generating Mock Grad-CAM Plot...")
    img = np.random.rand(224, 224, 3)
    heatmap = np.exp(-((np.arange(224)-112)**2 + (np.arange(224)-112)[:,None]**2) / 2000)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img); plt.title("Input Sample: 'A brown dog'"); plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img); plt.imshow(heatmap, alpha=0.6, cmap='jet'); plt.title("VLM Saliency (Grad-CAM)"); plt.axis('off')
    plt.savefig("interpretability_report.png")
    plt.close()
    
    # 2. Mock t-SNE Plot
    print("Generating Mock t-SNE Plot...")
    n_samples = 100
    seen = np.random.randn(n_samples // 2, 2) + [2, 2]
    unseen = np.random.randn(n_samples // 2, 2) + [-2, -2]
    
    plt.figure(figsize=(10, 7))
    plt.scatter(seen[:, 0], seen[:, 1], c='blue', label='Seen Compositions', alpha=0.7)
    plt.scatter(unseen[:, 0], unseen[:, 1], c='red', label='Unseen Compositions', alpha=0.7)
    plt.title("VLM Latent Space Analysis (t-SNE Projection)")
    plt.xlabel("TSNE Dimension 1")
    plt.ylabel("TSNE Dimension 2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("embedding_space_clip.png")
    plt.close()
    
    print("Visuals generated successfully.")

if __name__ == "__main__":
    generate_mock_visuals()
