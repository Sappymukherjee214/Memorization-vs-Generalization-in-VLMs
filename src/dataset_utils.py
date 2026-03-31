from datasets import load_dataset
import pandas as pd
import kagglehub
import os
import json

def load_f8k():
    """Load Flickr8k from HuggingFace Datasets."""
    print("Downloading/Loading Flickr8k...")
    dataset = load_dataset("tsystems/flickr8k")
    return dataset

def extract_ao_pairs(captions):
    """
    Very basic heuristic for attribute-object (AO) pairs.
    In a real research project, you'd use a spaCy parser or a Tagger.
    For this prototype, we'll use a regex-based approach for common colors and objects.
    """
    attributes = ["white", "black", "brown", "red", "blue", "green", "yellow", "golden", "grey", "metal", "wooden"]
    objects = ["dog", "cat", "car", "man", "woman", "boy", "girl", "ball", "bicycle", "bench", "grass", "water", "tree"]
    
    pairs = []
    for cap in captions:
        cap_l = cap.lower()
        for attr in attributes:
            for obj in objects:
                # Look for 'attribute object' or 'attribute (non-adj) object'
                if f"{attr} {obj}" in cap_l:
                    pairs.append((attr, obj))
    return pairs

def split_seen_unseen(ao_pairs, holdout_ratio=0.2):
    """
    Create a 'Held-out' set of pairs.
    Example: If ('brown', 'dog') is seen, ('white', 'dog') might be unseen.
    """
    pair_counts = Counter(ao_pairs)
    # Sort by frequency
    sorted_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)
    
    # Simple strategy: Choose 20% of the possible attribute-object types as 'unseen'
    unique_pairs = list(pair_counts.keys())
    # To ensure we have some data, we pick pairs that exist at least once.
    # In a real experiment, we'd ensure they haven't appeared in the 'Seen' set.
    
    # For demonstration, let's manually hold out some "unseen" compositions:
    unseen_set = {
        ('black', 'dog'),  # Paradoxically common, but let's test it
        ('red', 'ball'),
        ('blue', 'grass'), # Very rare
        ('white', 'cat'),
    }
    
    seen_set = set(unique_pairs) - unseen_set
    
    return seen_set, unseen_set

if __name__ == "__main__":
    # Test loading Flickr8k
    try:
        ds = load_f8k()
        # 'tsystems/flickr8k' structure: 'train', 'validation', 'test'
        # The key for captions might vary, let's check first few
        print("Flickr8k Keys:", ds['train'].column_names)
        sample = ds['train'][0]
        print("Sample Caption:", sample['caption'])
    except Exception as e:
        print(f"Flickr8k failed: {e}")
    
    # Test ComVG
    try:
        path = load_comvg()
        print(f"ComVG local path: {path}")
    except Exception as e:
        print(f"ComVG failed: {e}")

def load_comvg():
    """
    Download and load ComVG using kagglehub.
    Returns the path to the dataset.
    """
    print("Downloading ComVG from Kaggle...")
    path = kagglehub.dataset_download("xuehaihe/compositional-visual-genome-comvg")
    print("Path to dataset files:", path)
    
    # ComVG usually has a json/csv mapping subjects, attributes, relations, objects
    # We navigate the directory to find the annotation files
    files = os.listdir(path)
    print(f"Files found in ComVG: {files}")
    
    return path
