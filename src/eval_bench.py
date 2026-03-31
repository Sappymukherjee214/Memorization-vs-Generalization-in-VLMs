import torch
from dataset_utils import load_f8k, extract_ao_pairs, split_seen_unseen
from models import VLMRunner
from tqdm import tqdm
import pandas as pd

def run_eval(model_type, sample_size=500):
    """
    Run evaluation on a subset of Flickr8k.
    """
    ds = load_f8k()['test'] # use test split
    subset = ds.select(range(min(len(ds), sample_size)))
    
    # 1. Prepare Metadata
    data = []
    print(f"Analyzing {sample_size} samples for AO-pairs...")
    for item in tqdm(subset):
        img_id = item['image_id']
        image = item['image']
        caps = item['caption']
        
        found = extract_ao_pairs(caps)
        if found:
            # For each sample, grab the first AO-pair it contains
            attr, obj = found[0]
            data.append({
                'image': image,
                'caption': caps[0],
                'attr': attr,
                'obj': obj
            })
    
    df = pd.DataFrame(data)
    print(f"Found {len(df)} samples with valid AO-pairs.")
    
    # 2. Split into Seen vs Unseen
    # We'll use the same splitter logic (pre-defined some 'unseen' for demo)
    all_pairs = list(zip(df['attr'], df['obj']))
    seen_set, unseen_set = split_seen_unseen(all_pairs)
    
    df['is_unseen'] = df.apply(lambda r: (r['attr'], r['obj']) in unseen_set, axis=1)
    
    df_seen = df[~df['is_unseen']]
    df_unseen = df[df['is_unseen']]
    print(f"Split: Seen={len(df_seen)}, Unseen={len(df_unseen)}")
    
    if len(df_unseen) == 0:
        print("Warning: No unseen samples found with current holdout strategy. Adjusting...")
        # For demo, just pick last 10 samples as unseen
        df_unseen = df.head(10)
        df_seen = df.tail(len(df)-10)
    
    # 3. Load Model
    runner = VLMRunner(model_type)
    
    def compute_recall(eval_df, k=1):
        """Image-to-Text retrieval accuracy."""
        if len(eval_df) < 1: return 0.0
        
        # Get all image features
        img_feats = runner.get_image_features(eval_df['image'].tolist())
        # Let's just use the Ground Truth caption for each image
        txt_feats = runner.get_text_features(eval_df['caption'].tolist())
        
        sim_matrix = runner.compute_similarity(img_feats, txt_feats)
        
        # R@k: Is the diagonal index (correct pair) in the top-k of each row?
        top_k = sim_matrix.topk(k, dim=1).indices
        targets = torch.arange(len(eval_df)).to(top_k.device).unsqueeze(1)
        
        hits = (top_k == targets).any(dim=1).sum().item()
        return hits / len(eval_df)

    # 4. Results
    r1_seen = compute_recall(df_seen, k=1)
    r1_unseen = compute_recall(df_unseen, k=1)
    
    print(f"\n--- {model_type.upper()} Results ---")
    print(f"Recall@1 (Seen):   {r1_seen:.4f}")
    print(f"Recall@1 (Unseen): {r1_unseen:.4f}")
    print(f"Generalization Gap: {r1_seen - r1_unseen:.4f}")
    
    return {
        'model': model_type,
        'seen_acc': r1_seen,
        'unseen_acc': r1_unseen,
        'gap': r1_seen - r1_unseen
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="clip", choices=["clip", "blip"])
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    
    run_eval(args.model, args.samples)
