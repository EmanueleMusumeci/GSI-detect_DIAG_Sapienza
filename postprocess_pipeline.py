#!/usr/bin/env python3
"""
Post-processing Pipeline
Reconstructed from "GSI_Detect_Challenge_Report_Sapienza_DIAG.pdf"

This pipeline handles:
1. Rounding of Regression Scores.
2. Category Mapping.
3. Formatting for Submission.

Default parameters:
- Valid Scores: [0.00, 0.25, 0.50, 0.75, 1.00]
- Categories: Role, Personality, Competence, Physical, Sexual, Relational, No
"""

import json
from typing import List, Dict, Union, Any

class PostprocessPipeline:
    def __init__(self):
        self.valid_scores = [0.00, 0.25, 0.50, 0.75, 1.00]
        self.category_map = {
            0: "Role", 
            1: "Personality", 
            2: "Competence",
            3: "Physical", 
            4: "Sexual", 
            5: "Relational", 
            6: "no"
        }

    def round_score(self, value: float) -> float:
        """
        Round a float value to the nearest value in [0.00, 0.25, 0.50, 0.75, 1.00].
        """
        return min(self.valid_scores, key=lambda x: abs(x - value))

    def map_category(self, idx: int) -> str:
        """Map integer index to category string."""
        return self.category_map.get(idx, "no")

    def format_prediction(self, sample_id: str, raw_score: float, category_idx: int) -> Dict[str, Any]:
        """
        Format a single prediction entry.
        """
        rounded_score = self.round_score(raw_score)
        category = self.map_category(category_idx)
        
        # Ensure 0.00 score implies "no" category (implied by data consistency, though not strictly enforced by all models)
        if rounded_score == 0.00:
            category = "no"

        return {
            "id": sample_id,
            "gs_value": f"{rounded_score:.2f}",
            "gs_category": category
        }

    def process_batch(self, ids: List[str], scores: List[float], category_indices: List[int]) -> List[Dict[str, Any]]:
        """
        Process a batch of predictions.
        """
        results = []
        for pid, score, cat_idx in zip(ids, scores, category_indices):
            results.append(self.format_prediction(pid, score, cat_idx))
        return results

    def save_jsonl(self, predictions: List[Dict[str, Any]], output_path: str):
        """Save predictions to JSONL file."""
        with open(output_path, 'w', encoding='utf-8') as f:
            for pred in predictions:
                f.write(json.dumps(pred, ensure_ascii=False) + '\n')
        print(f"Saved {len(predictions)} predictions to {output_path}")

if __name__ == "__main__":
    # Example usage
    pipeline = PostprocessPipeline()
    
    ids = ["msg_1", "msg_2"]
    scores = [0.23, 0.88] # Should round to 0.25 and 1.00
    cats = [4, 6] # Sexual, No
    
    results = pipeline.process_batch(ids, scores, cats)
    
    print("Post-processing Result:")
    for res in results:
        print(json.dumps(res, indent=2))
