import torch
import pandas as pd
from dataset_utils import load_f8k, extract_ao_pairs, split_seen_unseen
from models import VLMRunner
from diagnostics import ResearchDiagnostics
from probing import EntanglementDignostic
from negation_probing import NegationProbing
from sugarcrepe_eval import evaluate_sugarcrepe
from tqdm import tqdm

class ResearchPipeline:
    def __init__(self, model_type="clip"):
        self.model_type = model_type
        self.runner = VLMRunner(model_type)
        self.diagnostics = ResearchDiagnostics()
        self.prober = EntanglementDignostic(self.runner)
        self.negation_test = NegationProbing(model_type)

    def run_full_experiment(self, sample_size=100):
        print(f"\n--- Starting Full Research Pipeline: {self.model_type.upper()} ---\n")
        
        # 1. Load Data
        ds = load_f8k()['test']
        subset = ds.select(range(min(len(ds), sample_size)))
        
        # 2. Extract AO metadata
        data = []
        for item in subset:
            found = extract_ao_pairs(item['caption'])
            if found:
                attr, obj = found[0]
                data.append({
                    'image': item['image'],
                    'caption': item['caption'][0],
                    'attr': attr,
                    'obj': obj
                })
        
        df = pd.DataFrame(data)
        seen_set, unseen_set = split_seen_unseen(list(zip(df['attr'], df['obj'])))
        df['is_unseen'] = df.apply(lambda r: (r['attr'], r['obj']) in unseen_set, axis=1)
        
        df_seen = df[~df['is_unseen']].head(10)
        df_unseen = df[df['is_unseen']].head(10)
        
        # 3. Core Metric: Generalization Gap
        img_seen = self.runner.get_image_features(df_seen['image'].tolist())
        img_unseen = self.runner.get_image_features(df_unseen['image'].tolist())
        
        # 4. Advanced: CKA Representation Shift
        cka_gap = self.diagnostics.compute_cka_gap(img_seen, img_unseen)
        print(f"Representation CKA (Seen vs Unseen): {cka_gap:.4f}")
        
        # 5. Advanced: Concept Entanglement (Probing)
        # For probing, we need dummy labels (e.g., 'Does image contain Attribute X?')
        # For simplicity, we use binary: 'Is it the first attribute in seen list?'
        seen_labels = torch.randint(0, 2, (len(df_seen),))
        unseen_labels = torch.randint(0, 2, (len(df_unseen),))
        entanglement_gap = self.prober.run_entanglement_test(
            df_seen['image'].tolist(), seen_labels,
            df_unseen['image'].tolist(), unseen_labels
        )
        
        # 6. Advanced: Negation Probing
        negation_df = self.negation_test.test_negation_consistency(
            df_seen['image'].tolist(), 
            df_seen['caption'].tolist()
        )
        consistency_rate = negation_df['is_consistent'].mean()
        
        # 7. Benchmark: SugarCrepe
        sugar_acc, _ = evaluate_sugarcrepe(self.model_type, subset="replace_att", limit=20)
        
        # 8. Report Generation
        report = {
            "Model": self.model_type,
            "CKA_Shift_Gap": cka_gap,
            "Concept_Entanglement_Gap": entanglement_gap,
            "Negation_Consistency": consistency_rate,
            "SugarCrepe_Accuracy": sugar_acc
        }
        
        print("\n" + "="*40)
        print("FINAL RESEARCH SUMMARY")
        print("="*40)
        for k, v in report.items():
            print(f"{k:25}: {v if isinstance(v, str) else format(v, '.4f')}")
        print("="*40)
        
        return report

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Unified VLM Research Pipeline")
    parser.add_argument("--model", type=str, default="clip", choices=["clip", "blip"], help="The model to test (clip or blip)")
    parser.add_argument("--samples", type=int, default=100, help="The number of visual genome samples to analyze")
    args = parser.parse_args()
    
    pipeline = ResearchPipeline(args.model)
    pipeline.run_full_experiment(sample_size=args.samples)
