# genderbr_

To pass the API_KEY use
```
export API_KEY=...
``` 

# Gender Stereotype Detection

Multi-head RoBERTa encoder for gender stereotype classification and regression tasks.

## Setup

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.yaml` to configure the model and tasks:

- **use_nn**: Set to `true` to use neural network, `false` for LLM-based prediction
- **model.name**: HuggingFace model identifier (e.g., `roberta-base`, `dbmdz/bert-base-italian-xxl-cased`)
- **tasks**: Enable/disable classification, regression, sentiment, and toxicity heads
- **training**: Set hyperparameters like batch size, learning rate, max length, device

## Usage

```bash
python run.py
```

The script will:
1. Load configuration from `config.yaml`
2. Load dataset from `data/gsi-d_DEV-release/gsi-d_DEV.jsonl`
3. Run predictions using either NN or LLM based on config
4. Output predictions with scores and categories

## Architecture

- **Encoder**: RoBERTa-based transformer
- **Multi-head**: Separate heads for classification, regression, sentiment, toxicity
- **Classification head**: 6 categories (Role, Personality, Competence, Physical, Sexual, Relational)
- **Regression head**: Stereotype score (0-1)
