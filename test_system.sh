#!/bin/bash
set -e

# Define Config Path
CONFIG="configs/config_paper.yaml"

echo "============================================================"
echo "Testing System with Config: $CONFIG"
echo "============================================================"

# 1. Test Zero-shot mode
echo "Testing Zero-shot Mode..."
python3 main.py interactive --config $CONFIG --mode zero_shot <<EOF
Questo è un test per lo stereotipo di genere.
EOF

# 2. Test Few-shot mode
echo "Testing Few-shot Mode..."
python3 main.py interactive --config $CONFIG --mode few_shot --examples data/gsi-d_DEV-release/gsi-d_DEV.jsonl <<EOF
Le donne sono brave a cucinare.
EOF

# 3. Test NN mode (Interactive)
if [ -f "checkpoints/model.pt" ]; then
    echo "Testing NN Mode..."
    python3 main.py interactive --config $CONFIG --mode nn <<EOF
Questo è un test per il modello neurale.
EOF
else
    echo "Skipping NN Mode test (checkpoint not found at checkpoints/model.pt)"
fi

# 4. Test Data Preprocessing
echo "Testing Data Preprocessing (Explanation generation)..."
head -n 2 data/gsi-d_DEV-release/gsi-d_DEV.jsonl > /tmp/test_input.jsonl
python3 preprocess.py --input /tmp/test_input.jsonl --output /tmp/test_enriched.jsonl

# 5. Test LLM-based Augmentation
echo "Testing LLM-based Augmentation..."
python3 preprocess.py --input /tmp/test_input.jsonl --output /tmp/test_augmented.jsonl --augment --augment-mode llm

# 6. Test Batch Evaluation (LLM)
echo "Testing Batch Evaluation (Zero-shot)..."
python3 main.py evaluate --config $CONFIG --mode zero_shot --test-data /tmp/test_input.jsonl --output-dir /tmp/eval_test_zs

echo "============================================================"
echo "Verification Complete!"
echo "============================================================"
