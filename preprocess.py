import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import call_gpt, get_api_key

def process_entry(line, api_key, model, system_prompt, assistant_prompt):
    line = line.strip()
    if not line:
        return None
    
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return None
        
    text = entry.get("text", "")
    
    user_prompt = (
        f"Analyze the following text:\n\n{text}\n\n"
        "Output the result in JSON format with keys: 'score', 'category', 'explanation'."
    )
    
    try:
        response = call_gpt(system_prompt, assistant_prompt, user_prompt, model=model, api_key=api_key)
        
        # Try to parse JSON from response
        try:
            # Find JSON substring if there's extra text
            start = response.find("{")
            end = response.rfind("}") + 1
            if start != -1 and end != -1:
                json_str = response[start:end]
                llm_output = json.loads(json_str)
                explanation = llm_output.get("explanation", "")
            else:
                # Fallback if not valid JSON
                explanation = response
        except json.JSONDecodeError:
            explanation = response
        
        entry["llm_comment"] = explanation
        
    except Exception as e:
        print(f"Error processing entry {entry.get('id')}: {e}")
        entry["llm_comment"] = "" # Handle error gracefully
    
    return json.dumps(entry, ensure_ascii=False)

def preprocess_dataset(input_path, output_path, api_key, model="gpt-5", workers=8):
    print(f"Processing {input_path} -> {output_path} with {workers} workers")
    
    system_prompt = (
        "You are an impartial judge aimed at detecting and classifying gender stereotypes across diverse types of short "
        "texts in Italian. \nGiven a short text, assign a score that quantifies the degree to which the text contains or refers to a "
        "gender stereotype. A score ranges from 0 to 1, where 0 means no stereotype and 1 means very strong stereotype. Round the "
        "assigned value to the closest from the set 0, 0.25, 0.5, 0.75, and 1, emulating the level of agreement between different "
        "background people on the fact that the presented text contains stereotype. \nAlso assign the correct stereotype category "
        "(if present) from the following list: Role, Personality, Competence, Physical, Sexual, Relational. The text must be "
        "classified into a single category, independently of the score assigned. \nProvide a one-sentence explanation in English "
        "justifying your score and category assignment."
    )

    assistant_prompt = "I will analyze the text and provide the score, category, and explanation."

    with open(input_path, "r", encoding="utf-8") as f_in:
        lines = f_in.readlines()

    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Create a list of futures
        futures = [
            executor.submit(process_entry, line, api_key, model, system_prompt, assistant_prompt) 
            for line in lines
        ]
        
        # Use tqdm to show progress as futures complete
        for future in tqdm(as_completed(futures), total=len(lines), desc="Enriching dataset"):
            result = future.result()
            if result:
                results.append(result)

    # Write results to output file
    with open(output_path, "w", encoding="utf-8") as f_out:
        for line in results:
            f_out.write(line + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrich dataset with LLM comments")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file")
    parser.add_argument("--model", type=str, default="gpt-5", help="LLM model to use")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    
    args = parser.parse_args()
    
    api_key = get_api_key()
    preprocess_dataset(args.input, args.output, api_key, args.model, args.workers)
