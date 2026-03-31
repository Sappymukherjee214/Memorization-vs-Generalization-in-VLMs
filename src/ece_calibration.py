import torch
import numpy as np
from tqdm import tqdm
import pandas as pd

def expected_calibration_error(accuracies, confidences, n_bins=10):
    """
    Computes Expected Calibration Error (ECE).
    Reference: 'On Calibration of Modern Neural Networks' (ICML 2017)
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Calculated |confidence - accuracy| in each bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece

class CalibrationDiagnostics:
    """
    Research Pipeline for testing VLM Calibration.
    Are the similarity scores reliable indicators of truth?
    """
    @staticmethod
    def run_ece_test(sim_matrix, targets, n_bins=10):
        # Flatten sim_matrix to probabilities
        # Normalizing cosine similarity to [0, 1] range for calibration
        # (sim + 1) / 2
        probs = (sim_matrix + 1) / 2
        
        # Max probability per row (model's best guess)
        max_probs = probs.max(dim=1).values.cpu().numpy()
        
        # Accuracy: Is the max_prob index the target index?
        preds = probs.argmax(dim=1)
        accuracies = (preds == targets).cpu().numpy().astype(float)
        
        ece = expected_calibration_error(accuracies, max_probs, n_bins)
        
        # Visualizing 'Calibration Curve' (Reliability Diagram)
        # We can return data for plotting
        return {
            'ece': ece,
            'avg_conf': max_probs.mean(),
            'avg_acc': accuracies.mean()
        }

if __name__ == "__main__":
    # Dummy test
    sims = torch.randn(10, 10)
    targets = torch.arange(10)
    diag = CalibrationDiagnostics()
    print(diag.run_ece_test(sims, targets))
