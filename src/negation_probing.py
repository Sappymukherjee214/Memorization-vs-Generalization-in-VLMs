import torch
import torch.nn.functional as F
from models import VLMRunner
from tqdm import tqdm
import pandas as pd

class NegationProbing:
    """
    Advanced diagnostic for testing if VLMs understand logical negation.
    If Sim(Img_red, "a red car") is high, but Sim(Img_red, "not a red car") is ALSO high, 
    it indicates a lack of compositional reasoning (keyword matching bias).
    """
    def __init__(self, model_type="clip"):
        self.runner = VLMRunner(model_type)

    def test_negation_consistency(self, images, positive_captions, limit=50):
        """
        Consistency Score = % samples where Sim(Img, Pos) > Sim(Img, Negation(Pos))
        """
        results = []
        print(f"Running Negation Probing for {self.runner.model_name.upper()}...")
        
        for i in tqdm(range(min(len(images), limit))):
            img = images[i]
            pos_cap = positive_captions[i]
            
            # Simple negation rule: wrap with 'not a' or 'no'
            neg_cap = f"not a {pos_cap.replace('a ', '').replace('an ', '')}"
            
            # Embeddings
            img_feat = self.runner.get_image_features([img])
            txt_feats = self.runner.get_text_features([pos_cap, neg_cap])
            
            # Similarity
            sims = self.runner.compute_similarity(img_feat, txt_feats)[0] # [Sim_pos, Sim_neg]
            
            is_consistent = sims[0] > sims[1]
            diff = (sims[0] - sims[1]).item()
            
            results.append({
                'pos': pos_cap,
                'neg': neg_cap,
                'is_consistent': int(is_consistent),
                'margin': diff
            })
            
        df = pd.DataFrame(results)
        consistency_rate = df['is_consistent'].mean()
        avg_margin = df['margin'].mean()
        
        print(f"\n--- Negation Consistency Report ---")
        print(f"Consistency Rate: {consistency_rate:.4f}")
        print(f"Avg Sentiment Margin: {avg_margin:.4f}")
        
        if consistency_rate < 0.6:
            print("Conclusion: High Vulnerability to Negation. The model relies heavily on entity presence rather than logical composition.")
        else:
            print("Conclusion: Robust to Negation. The model shows evidence of understanding logical modifiers.")
            
        return df

if __name__ == "__main__":
    from PIL import Image
    import numpy as np
    
    # Dummy test
    dummy_img = Image.fromarray(np.uint8(np.random.rand(224,224,3)*255))
    prober = NegationProbing("clip")
    prober.test_negation_consistency([dummy_img], ["a red dog"], limit=1)
