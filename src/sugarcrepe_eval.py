import torch
from datasets import load_dataset
from models import VLMRunner
from tqdm import tqdm
import pandas as pd

def evaluate_sugarcrepe(model_type, subset="replace_att", limit=200):
    """
    Evaluates the model on the SugarCrepe benchmark.
    Compositional Accuracy = % instances where Sim(Img, Pos) > Sim(Img, Neg)
    """
    print(f"Loading SugarCrepe subset: {subset} (limit: {limit})...")
    # Using the HF mirror for SugarCrepe
    dataset = load_dataset("Mayfull/sugarcrepe_vlms", split="test")
    
    # Filter by type (e.g., 'replace_att', 'swap_obj', 'replace_obj')
    df = pd.DataFrame(dataset)
    df = df[df['type'] == subset].head(limit)
    
    if len(df) == 0:
        print(f"Warning: No samples found for subset {subset}. Falling back to full set.")
        df = pd.DataFrame(dataset).head(limit)

    runner = VLMRunner(model_type)
    
    results = []
    print(f"Running SugarCrepe Evaluation for {model_type.upper()}...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        image = row['image'] # PIL Image
        pos_cap = row['caption']
        neg_cap = row['negative_caption']
        
        # Get embeddings
        img_feat = runner.get_image_features([image])
        txt_feats = runner.get_text_features([pos_cap, neg_cap])
        
        # Compute similarities
        sims = runner.compute_similarity(img_feat, txt_feats)[0] # [Sim_pos, Sim_neg]
        
        is_correct = sims[0] > sims[1]
        results.append({
            'id': row['filename'],
            'type': row['type'],
            'is_correct': int(is_correct),
            'diff': (sims[0] - sims[1]).item()
        })
        
    res_df = pd.DataFrame(results)
    accuracy = res_df['is_correct'].mean()
    
    print(f"\n--- SugarCrepe Result ({subset}) ---")
    print(f"Model: {model_type.upper()}")
    print(f"Compositional Accuracy: {accuracy:.4f}")
    print(f"Avg Confidence Margin: {res_df['diff'].mean():.4f}")
    
    return accuracy, res_df

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="clip")
    parser.add_argument("--subset", type=str, default="replace_att")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    
    evaluate_sugarcrepe(args.model, args.subset, args.limit)
