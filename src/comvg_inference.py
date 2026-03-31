import os
import json
import torch
from PIL import Image
from models import VLMRunner
from dataset_utils import load_comvg
from tqdm import tqdm
import random

def generate_hard_negative(item):
    """
    Creates a 'Hard Negative' (distractor) caption by swapping 
    the Subject and Object in a relationship.
    Example: 'Man riding Bike' -> 'Bike riding Man'
    """
    subj = item.get('subject', 'item')
    obj = item.get('object', 'item')
    verb = item.get('verb', 'on')
    
    # SugarCrepe style: Swap the roles
    # If the subj and obj are different, we can swap them for structural probing
    if subj != obj:
        return f"{obj} {verb} {subj}"
    
    # Baseline: If no swap possible, replace with random object
    return f"{subj} {verb} a random object"
    """
    Demonstrates how to map ComVG SVO annotations to VLM inference.
    """
    # 1. Download/Load ComVG
    dataset_path = load_comvg()
    
    # 2. Locate the annotation file (usually 'comvg_test.json')
    # If the file names vary, we look for the JSON split
    ann_path = os.path.join(dataset_path, f"comvg_{split}.json")
    if not os.path.exists(ann_path):
        # Fallback to searching for any JSON file in the path
        json_files = [f for f in os.listdir(dataset_path) if f.endswith('.json')]
        if not json_files:
            print(f"Error: No annotation JSON found in {dataset_path}")
            return
        ann_path = os.path.join(dataset_path, json_files[0])
        print(f"Using found annotation: {ann_path}")

    # 3. Load Model
    runner = VLMRunner(model_type)
    
    # 4. Load Annotations
    with open(ann_path, 'r') as f:
        data = json.load(f)
    
    # 5. Process samples
    print(f"Processing {limit} samples from ComVG...")
    results = []
    
    for i, item in enumerate(tqdm(data[:limit])):
        # ComVG items usually have 'image_path' and 'caption' (or SVO triplets)
        # Note: You may need to adjust the path to where the images are extracted
        img_filename = item.get('image_id', '') or item.get('filename', '')
        if not img_filename.endswith('.jpg'):
            img_filename += '.jpg'
            
        # Common ComVG image structure is in an 'images/' subfolder
        img_path = os.path.join(dataset_path, "images", img_filename)
        
        if not os.path.exists(img_path):
            # Try searching the whole dataset_path for the image if structure varies
            continue

        try:
            image = Image.open(img_path).convert("RGB")
            # ComVG captions are often synthesized SVOs: "subject verb object"
            caption = f"{item.get('subject', '')} {item.get('verb', '')} {item.get('object', '')}"
            neg_caption = generate_hard_negative(item)
            
            # Inference
            img_feat = runner.get_image_features([image])
            txt_feats = runner.get_text_features([caption, neg_caption])
            
            sims = runner.compute_similarity(img_feat, txt_feats)[0] # [Sim_pos, Sim_neg]
            
            is_correct = sims[0] > sims[1]
            results.append({
                'img_id': img_filename,
                'caption': caption,
                'neg_caption': neg_caption,
                'similarity': sims[0].item(),
                'is_correct': int(is_correct)
            })
        except Exception as e:
            # print(f"Error processing {img_filename}: {e}")
            continue

    # 6. Report
    if results:
        avg_sim = sum(r['similarity'] for r in results) / len(results)
        accuracy = sum(r['is_correct'] for r in results) / len(results)
        print(f"\n--- ComVG Hard Negative Results ({model_type.upper()}) ---")
        print(f"Total processed: {len(results)}")
        print(f"Avg Sim(Positive): {avg_sim:.4f}")
        print(f"Compositional Accuracy: {accuracy:.4f}")
        print(f"Sample Pair:")
        print(f"  (+) {results[0]['caption']}")
        print(f"  (-) {results[0]['neg_caption']}")
        print(f"  Score (+) > (-) : {bool(results[0]['is_correct'])}")

if __name__ == "__main__":
    run_comvg_inference(model_type="clip", limit=20)
