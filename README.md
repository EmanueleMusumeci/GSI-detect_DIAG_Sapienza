# DIAG-Sapienza at GSI:detect

**Joint Detection and Classification of Gender Stereotypes with Structured Prompting and Fine-Tuning**

**Authors:** Olga E. Sorokoletova, Emanuele Musumeci, Daniele Nardi
**Affiliation:** Sapienza University of Rome, DIAG

**Challenge:** [GSI:detect at EVALITA 2026](https://gsi-d-evalita.fbk.eu/home)

---

### Abstract
This report presents the contribution from the DIAG-Sapienza team for the GSI:detect task at EVALITA 2026. We address both the main regression task and the classification sub-task in a joint formulation, motivated by the hypothesis that category-level information can support more accurate estimation of gender stereotype intensity, especially in low-data settings. Our contribution features three systems corresponding to the challenge tracks: 
1) a **zero-shot approach** that used GPT-5 as an LLM-as-a-Judge with structured prompting and explanation generation to elicit implicit reasoning, 
2) a **few-shot approach** that augments prompting with randomly sampled and retrieved in-context examples, and 
3) an **encoder-only fine-tuned RoBERTa-based model** that integrates LLM-generated reasoning sentences as additional input. 

Leaderboard results on the official test set show that our zero-shot and few-shot systems rank first and second on the main regression task, outperforming all competing submissions.

---

## System Procedure

The system follows a modular pipeline designed for the GSI:detect challenge:

1. **Data Preparation & Augmentation**:
   - Original Italian texts are enriched with LLM-generated explanations (reasoning sentences).
   - The dataset is expanded using LLM-based synthetic text generation (`augment-mode llm`) to reach a 50% synthetic ratio, mitigating overfitting on small datasets.
   - Linguistic features (POS and SRL tags) are optionally extracted for enhanced encoding.

2. **Prediction Pipeline**:
   - **Zero-Shot**: Direct prompting of an LLM using a structured task definition and reasoning elicitation.
   - **Few-Shot**: Uses raw texts and LLM explanations from the development set as in-context demonstrations. Supports both random selection and RAG-based retrieval.
   - **Neural Network (RoBERTa)**: A fine-tuned single-encoder architecture. The model takes a concatenation of the text, LLM explanation, and context. It uses a shared MLP (768 units) feeding into two task-specific heads: 768 units for Classification and 512 for Regression.

3. **Unified Interface**:
   - A single entry point (`main.py`) allows routing to any of the three approaches for training, evaluation, or interactive prediction.

---

### 📂 Data Acquisition & Setup

1. **Download the Dataset**:
   Visit the official [EVALITA GSI:detect Dataset Page](https://gsi-d-evalita.fbk.eu/dataset) and download the following files:
   - `gsi-d_DEV-release.zip` (Development set)
   - `gsi-d_TEST-release.zip` (Test set, once available)

2. **Extract Data**:
   Create a `data/` directory in the project root and extract the contents:
   ```bash
   mkdir -p data
   unzip gsi-d_DEV-release.zip -d data/
   ```
   *Note: This will create a `data/gsi-d_DEV-release/` directory containing the `gsi-d_DEV.jsonl` file.*

3. **Prepare for the Pipeline**:
   Our default pipeline requires enriched data with LLM-generated explanations. Run the following command to prepare the development set:
   ```bash
   python3 preprocess.py --input data/gsi-d_DEV-release/gsi-d_DEV.jsonl --output data/gsi-d_DEV_enriched.jsonl
   ```

---

## 🚀 Quick Start

### API Key Setup
Required for all LLM-based functionalities:
```bash
export API_KEY=your_openai_api_key
```

### Installation
```bash
pip install -r requirements.txt
```

### Test the System
```bash
bash test_system.sh
```

---

## ⚙️ Data Preprocessing & Augmentation

Use `preprocess.py` to prepare your data:

```bash
# Generate LLM explanations only
python3 preprocess.py --input data/train.jsonl --output data/train_enriched.jsonl

# LLM-based Augmentation (Synthetic generation)
python3 preprocess.py --input data/train.jsonl --output data/train_aug.jsonl --augment --augment-mode llm
```

---

## 🛠️ Usage

### 1. Neural Network (Fine-tuned RoBERTa)

```bash
# Training (Paper settings: config_paper.yaml)
python3 main.py train --config configs/config_paper.yaml --output checkpoints/model.pt

# Evaluation (Batch processing a dataset)

To process a JSONL file and generate predictions in one go:

**1. Neural Network**
```bash
python3 main.py evaluate --config configs/config_paper.yaml --checkpoint checkpoints/model.pt --test-data data/test.jsonl
```

**2. Zero-shot LLM**
```bash
python3 main.py evaluate --config configs/config_paper.yaml --mode zero_shot --test-data data/test.jsonl
```

**3. Few-shot LLM**
```bash
python3 main.py evaluate --config configs/config_paper.yaml --mode few_shot --examples data/gsi-d_DEV.jsonl --test-data data/test.jsonl
```

# Interactive Mode
Start a single-sample inference demonstration.
```bash
python3 main.py interactive --config configs/config_paper.yaml --mode nn
```

### 2. Zero-shot LLM
```bash
python3 main.py interactive --config configs/config_paper.yaml --mode zero_shot
```

### 3. Few-shot LLM
```bash
python3 main.py interactive --config configs/config_paper.yaml --mode few_shot --examples data/gsi-d_DEV.jsonl
```

---

## 📝 Configuration Reference

The system behavior is controlled via YAML configuration files (e.g., `configs/config_paper.yaml`).

- **model**:
  - `name`: HuggingFace model identifier (e.g., `roberta-base`).
  - `architecture_mode`: `concatenation` (Single Encoder) or `dual_encoder`.
  - `dropout`: Default `0.3` (paper setting).
  - `shared_mlp`: Enabled with `[768]` units.
- **tasks**: Enable/disable `classification` and `regression`.
- **training**:
  - `batch_size`: 4 (paper setting).
  - `learning_rate`: 2e-5.
  - `synthetic_ratio`: 0.5 (for training data mixing).
  - `weight_decay`: 0.01.
- **llm**:
  - `model`: OpenAI model ID (e.g., `gpt-4o`).
  - `with_explanation`: Enable/disable reasoning sentences.

---

## 🧪 Experiments & Comparisons

- **Run batch experiments**: `bash run_experiments.sh`
- **Compare results**: `python3 compare_results.py`

---

## 📊 Summary of Results

| Track | Ranking | Metric (1+1/NMSE) | F1 Micro |
| :--- | :--- | :--- | :--- |
| **Zero-Shot** | **1st** | 0.700 | 0.581 |
| **Few-Shot** | **2nd** | 0.685 | 0.606 |
| **Encoder-Only**| 45th | 0.470 | 0.375 |

*See Section 3 of the report for full details.*




