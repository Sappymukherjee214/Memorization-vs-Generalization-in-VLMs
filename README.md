# Probing Compositional Understanding vs. Memorization in Vision-Language Models (VLMs)

[![Research Status: Active](https://img.shields.io/badge/Research-Active-blue.svg)](https://github.com/SapM/Memorization-vs-Generalization-VLM)
[![Model Support](https://img.shields.io/badge/Model-CLIP%20%2F%20BLIP-orange.svg)](https://github.com/SapM/Memorization-vs-Generalization-VLM)
[![Diagnostic Suite](https://img.shields.io/badge/Diagnostics-CKA%20%7C%20CEP%20%7C%20Negation-green.svg)](https://github.com/SapM/Memorization-vs-Generalization-VLM)

---

## 🔬 Executive Summary

This repository presents a high-impact research pipeline designed to empirically distinguish between **true compositional generalization** and **statistical pattern memorization** in Vision-Language Models (VLMs). As these models (e.g., CLIP, BLIP, LLaVA) are deployed in critical domains, understanding whether they truly "understand" the relationship between attributes and objects—rather than just matching high-frequency co-occurrence patterns—is paramount for building robust and trustworthy AI.

This project implements a multi-faceted diagnostic suite including **Centered Kernel Alignment (CKA)**, **Concept Entanglement Probing (CEP)**, and **Negation Robustness Tests**, providing a publication-grade framework for analyzing model behavior on "Seen" vs. "Unseen" attribute-object compositions.

---

## 🎯 Problem Statement & Motivation

Existing VLMs demonstrate impressive zero-shot capabilities, yet they frequently fail on **compositional tasks** (e.g., identifying a "blue dog" despite having seen "blue sky" and "brown dog" during pre-training). This suggests a reliance on "memorization" of frequent pairings rather than "generalization" of concepts.

### Key Objectives

1. **Quantify the Generalization Gap**: Measure the performance drop when moving from high-frequency (Seen) to low-frequency (Unseen) compositions.
2. **Evaluate Representation Shift**: Use CKA to analyze if model latent spaces collapse when encountering novel combinations.
3. **Detect Concept Entanglement**: Determine if attribute detection (e.g., color) is statistically entangled with object detection (e.g., animal).
4. **Analyze Logical Understanding**: Test robustness against logical negation—a proxy for true semantic reasoning.

---

## 🛠️ Advanced Diagnostic Suite

Our framework goes beyond simple Recall@k metrics, incorporating advanced R&D diagnostics:

### 1. Centered Kernel Alignment (CKA)

Implementation of **Linear CKA** to quantify the similarity between hidden activations of "Seen" and "Unseen" data distributions. High alignment suggests robust compositionality, while low alignment indicates "OOD Collapse."

$$CKA(K, L) = \frac{HSIC(K, L)}{\sqrt{HSIC(K, K) \cdot HSIC(L, L)}}$$

### 2. Concept Entanglement Probing (CEP)

We train **Linear Probing** on the latent features of "Seen" data to detect specific attributes. We then test these probes on "Unseen" objects containing those attributes. A drop in accuracy confirms that the model's understanding of the attribute is entangled with its object context.

### 3. Negation Robustness

Evaluates if models rely on keyword matching (Presence Bias) or logical semantics. We test consistency by measuring:

$$Consistency = P(Sim(\text{Img}, \text{Positive}) > Sim(\text{Img}, \text{Negative}))$$

Where "Negative" refers to the logically negated caption (e.g., "not a red car").

### 4. Expected Calibration Error (ECE)

Calibration diagnostics to ensure that the model's confidence accurately reflects its predictive correctness across "Seen" and "Unseen" domains.

---

## 📊 Datasets

| Dataset | Purpose | Why this dataset? |
| :--- | :--- | :--- |
| **Flickr8k (AO-Split)** | Compositional Mining | Rich in attribute-object pairs; small enough for rapid diagnostics. |
| **SugarCrepe** | Negative Benchmark | State-of-the-art for compositionality testing. |

---

## 🚀 Getting Started

### 1. Installation

Ensure you have a modern Python environment (3.10+) and GPU acceleration where available.

```bash
git clone https://github.com/SapM/Memorization-vs-Generalization-VLM.git
cd Memorization-vs-Generalization-VLM
pip install -r requirements.txt
```

### 2. Standard Benchmark Execution

Run basic Recall@k and Generalization Gap evaluation:

```bash
python src/eval_bench.py --model clip --samples 500
```

### 3. Advanced Unified Research Analysis

Execute the full diagnostic suite (CKA, CEP, Negation, Calibration) for a comprehensive study:

```bash
python src/research_pipeline.py --model clip --samples 100
```

---

## 📈 Visualizing Interpretability and Representation

To visualize *where* the model is looking and *how* it organizes its latent space, our framework generates technical reports including Saliency Maps and Projection Plots.

### Representation Space (t-SNE)

The plot below illustrates how VLMs cluster "Seen" vs. "Unseen" distributions. A significant overlap suggests the model maintains representation consistency when generalizing to novel attribute-object combinations.

![VLM Embedding Space Projection](embedding_space_clip.png)

### Saliency Analysis (Grad-CAM)

By applying Gradient-weighted Class Activation Mapping (Grad-CAM) to the Vision Transformer layers, we visualize the model's attention. This helps identify if the model is focusing on the correct object or hallucinating attributes based on background cues.

![VLM Saliency Mapping](interpretability_report.png)

---

## 🏗️ Project Structure

- `src/`
  - `research_pipeline.py`: Unified R&D entry point for all advanced metrics.
  - `dataset_utils.py`: AO-pair mining logic and OOD split generation.
  - `models.py`: Abstraction layer for CLIP (OpenAI) and BLIP (Salesforce).
  - `diagnostics.py`: Implementation of CKA, Semantic Entropy, and Mutual Information.
  - `probing.py`: Concept entanglement and linear probing infrastructure.
  - `negation_probing.py`: Logical understanding and negation robustness tests.
  - `ece_calibration.py`: Confidence calibration (ECE) diagnostics.
  - `interpretability.py`: Grad-CAM saliency mapping for ViT-based VLMs.
  - `sugarcrepe_eval.py`: Integration with the SugarCrepe compositional benchmark.
  - `eval_bench.py`: Basic Recall@k and Generalization Gap computation.
  - `viz.py`: t-SNE visualization logic.
- `notebooks/`: Qualitative analysis and t-SNE embedding visualizations.

---

## 🤝 Contribution & Research Collaboration

This project is actively developed for academic research. We welcome contributions focusing on:

- Integration of larger VLMs (LLaVA, Qwen-VL).
- Implementation of Bayesian MC Dropout for uncertainty quantification.
- Advanced adversarial probing (PGD attacks on compositional embeddings).

---

### Acknowledgments

This research leverages the works of ICML/CVPR excellence in representation learning and VLM evaluation.
