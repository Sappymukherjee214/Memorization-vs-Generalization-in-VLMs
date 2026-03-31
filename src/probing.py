import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

class LinearProbe(nn.Module):
    def __init__(self, input_dim=512, num_classes=2):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        
    def forward(self, x):
        return self.linear(x)

def train_attribute_probe(features, labels, epochs=20, lr=0.001):
    """
    Trains a linear probe to detect a specific attribute (e.g., 'Red' vs 'Not Red')
    using CLIP features.
    """
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
    
    # Convert numpy to torch if needed
    if isinstance(X_train, np.ndarray):
        X_train = torch.from_numpy(X_train).float()
        y_train = torch.from_numpy(y_train).long()
    
    probe = LinearProbe(input_dim=X_train.shape[1])
    optimizer = optim.Adam(probe.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    probe.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = probe(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        
    return probe

def evaluate_concept_entanglement(probe, features_unseen, labels_unseen):
    """
    Tests if the 'Attribute' probe still works on objects it has NEVER seen
    with that attribute.
    High accuracy = Concept Disentanglement (Generalization).
    Low accuracy = Concept Entanglement (Memorization).
    """
    probe.eval()
    with torch.no_grad():
        if isinstance(features_unseen, np.ndarray):
            features_unseen = torch.from_numpy(features_unseen).float()
            labels_unseen = torch.from_numpy(labels_unseen).long()
            
        outputs = probe(features_unseen)
        _, predicted = torch.max(outputs.data, 1)
        correct = (predicted == labels_unseen).sum().item()
        
    accuracy = correct / labels_unseen.size(0)
    return accuracy

class EntanglementDignostic:
    """
    Research Pipeline for testing if Concept A (Attribute) is 
    independent of Concept B (Object).
    """
    def __init__(self, model_runner):
        self.runner = model_runner

    def run_entanglement_test(self, seen_images, seen_attr_labels, unseen_images, unseen_attr_labels):
        print("Extracting features for Probing...")
        seen_feats = self.runner.get_image_features(seen_images).cpu()
        unseen_feats = self.runner.get_image_features(unseen_images).cpu()
        
        print("Training Attribute Probe on SEEN compositions...")
        probe = train_attribute_probe(seen_feats, seen_attr_labels)
        
        print("Evaluating Probe on UNSEEN compositions...")
        acc_seen = evaluate_concept_entanglement(probe, seen_feats, seen_attr_labels)
        acc_unseen = evaluate_concept_entanglement(probe, unseen_feats, unseen_attr_labels)
        
        entanglement_gap = acc_seen - acc_unseen
        print(f"\n--- Concept Entanglement Report ---")
        print(f"Probe Accuracy (Seen Compositions): {acc_seen:.4f}")
        print(f"Probe Accuracy (Unseen Compositions): {acc_unseen:.4f}")
        print(f"Entanglement Gap: {entanglement_gap:.4f}")
        
        if entanglement_gap > 0.15:
            print("Conclusion: Strong Evidence of Concept Entanglement. The model's attribute detection is biased by its object associations.")
        else:
            print("Conclusion: Evidence of Disentangled Concepts. The model recognizes attributes independently of their object context.")
            
        return entanglement_gap

if __name__ == "__main__":
    pass
