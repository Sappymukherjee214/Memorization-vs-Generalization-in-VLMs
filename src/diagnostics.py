import torch
import numpy as np
from scipy.stats import entropy

def centered_kernel_alignment(K, L):
    """
    Computes Linear CKA (Centered Kernel Alignment) between two feature matrices.
    Reference: 'Similarity of Neural Network Representations Revisited' (ICML 2019)
    """
    def center_kernel(K):
        n = K.shape[0]
        unit = torch.ones(n, n).to(K.device) / n
        return K - unit @ K - K @ unit + unit @ K @ unit

    K_centered = center_kernel(K)
    L_centered = center_kernel(L)
    
    hsic = (K_centered * L_centered).sum()
    norm_k = torch.norm(K_centered)
    norm_l = torch.norm(L_centered)
    
    return hsic / (norm_k * norm_l)

class ResearchDiagnostics:
    def __init__(self):
        pass

    @staticmethod
    def compute_cka_gap(seen_features, unseen_features):
        """
        Quantifies the shift in internal representation alignment.
        High alignment between Seen and Unseen suggests the model is truly 
        compositional. Low alignment suggests 'OOD collapse'.
        """
        # Linear kernel
        K = seen_features @ seen_features.T
        L = unseen_features @ unseen_features.T
        
        # We need equal size for CKA, or we sample
        min_size = min(K.shape[0], L.shape[0])
        K = K[:min_size, :min_size]
        L = L[:min_size, :min_size]
        
        score = centered_kernel_alignment(K, L)
        return score.item()

    @staticmethod
    def semantic_entropy(similarities):
        """
        Measures the uncertainty/diffusion of the model's confidence.
        High entropy on 'Unseen' items indicates the model is 
        confused by the composition.
        """
        probs = torch.softmax(similarities, dim=-1).cpu().numpy()
        return entropy(probs, axis=-1).mean()

def compute_mutual_information(img_feats, txt_feats):
    """
    Rough estimation of mutual information between visual and textual latent spaces.
    Used to quantify 'Alignment Strength'.
    """
    # Simple correlation-based approach for demonstration
    correlation = torch.corrcoef(torch.stack([img_feats.mean(1), txt_feats.mean(1)]))[0, 1]
    # MI approximation: -0.5 * log(1 - rho^2)
    mi = -0.5 * torch.log(1 - correlation**2 + 1e-6)
    return mi.item()

if __name__ == "__main__":
    # Test with dummy data
    X = torch.randn(10, 512)
    Y = torch.randn(10, 512)
    diag = ResearchDiagnostics()
    print(f"Linear CKA Score: {diag.compute_cka_gap(X, Y):.4f}")
