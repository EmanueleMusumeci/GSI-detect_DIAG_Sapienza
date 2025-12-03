import argparse
import json
import os
import random
import spacy
import nltk
from nltk.corpus import wordnet
from deep_translator import GoogleTranslator
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import call_gpt, get_api_key

# Download NLTK data
try:
    nltk.data.find('corpora/wordnet')
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    print("Downloading NLTK data...")
    nltk.download('wordnet')
    nltk.download('omw-1.4')

# Load Spacy model
try:
    nlp = spacy.load("it_core_news_sm")
except OSError:
    print("Spacy model not found. Please run: python -m spacy download it_core_news_sm")
    nlp = None

def augment_synonym(text):
    words = text.split()
    new_words = []
    for word in words:
        synonyms = []
        try:
            for syn in wordnet.synsets(word, lang='ita'):
                for lemma in syn.lemmas(lang='ita'):
                    if lemma.name() != word:
                        synonyms.append(lemma.name())
        except Exception:
            pass
        
        if synonyms and random.random() < 0.3: # 30% chance to replace
            new_words.append(random.choice(synonyms).replace('_', ' '))
        else:
            new_words.append(word)
    return " ".join(new_words)

def augment_ner(text):
    if not nlp:
        return text
    doc = nlp(text)
    new_text = text
    # Replace entities with their label
    # We iterate in reverse to avoid index shifting issues
    for ent in reversed(doc.ents):
        new_text = new_text[:ent.start_char] + f"[{ent.label_}]" + new_text[ent.end_char:]
    return new_text

def augment_back_translation(text):
    try:
        # IT -> EN
        en = GoogleTranslator(source='it', target='en').translate(text)
        # EN -> IT
        it = GoogleTranslator(source='en', target='it').translate(en)
        return it
    except Exception as e:
        print(f"BT Error: {e}")
        return text

def parse_llm_response(response):
    try:
        start = response.find("{")
        end = response.rfind("}") + 1
        if start != -1 and end != -1:
            json_str = response[start:end]
            llm_output = json.loads(json_str)
            return llm_output.get("explanation", "")
    except:
        pass
    return response

def process_entry(line, api_key, model, system_prompt, assistant_prompt, augment=False):
    line = line.strip()
    if not line:
        return None
    
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return None
        
    text = entry.get("text", "")
    context = entry.get("context", "no_context")
    
    # Base prompt for analysis
    user_prompt = (
        f"Analyze the following text:\n\n{text}\n\n"
        f"Context: {context}\n\n"
        "Output the result in JSON format with keys: 'score', 'category', 'explanation'."
    )
    
    entries_to_return = []
    
    # 1. Generate base entry
    try:
        response = call_gpt(system_prompt, assistant_prompt, user_prompt, model=model, api_key=api_key)
        explanation = parse_llm_response(response)
        entry["llm_comment"] = explanation
        entries_to_return.append(json.dumps(entry, ensure_ascii=False))
        
        # 2. Augmentation
        if augment:
            # Generate 2 variants
            for i in range(2):
                aug_text = text
                applied_augs = []
                
                # Randomly select augmentations
                # Order: Synonym -> NER -> Back-Translation
                
                if random.random() < 0.5:
                    aug_text = augment_synonym(aug_text)
                    applied_augs.append("syn")
                
                if random.random() < 0.5:
                    aug_text = augment_ner(aug_text)
                    applied_augs.append("ner")
                    
                if random.random() < 0.5:
                    aug_text = augment_back_translation(aug_text)
                    applied_augs.append("bt")
                
                if not applied_augs:
                    continue
                    
                if aug_text == text:
                    continue
                
                # Generate comment for augmented text
                var_prompt = (
                    f"Analyze the following text:\n\n{aug_text}\n\n"
                    f"Context: {context}\n\n"
                    "Provide an explanation/comment in ITALIAN regarding the gender stereotype. "
                    "Output ONLY the explanation text, nothing else."
                )
                
                var_response = call_gpt(system_prompt, "I will provide the explanation.", var_prompt, model=model, api_key=api_key)
                
                new_entry = entry.copy()
                aug_suffix = "_".join(applied_augs)
                new_entry["id"] = f"{entry['id']}_var_{i}_{aug_suffix}"
                new_entry["text"] = aug_text
                new_entry["llm_comment"] = var_response.strip()
                entries_to_return.append(json.dumps(new_entry, ensure_ascii=False))

    except Exception as e:
        print(f"Error processing entry {entry.get('id')}: {e}")
        entry["llm_comment"] = ""
        entries_to_return.append(json.dumps(entry, ensure_ascii=False))
    
    return entries_to_return

def preprocess_dataset(input_path, output_path, api_key, model="gpt-5-mini", workers=8, augment=False):
    print(f"Processing {input_path} -> {output_path} with {workers} workers")
    
    system_prompt = (
        "You are an impartial judge aimed at detecting and classifying gender stereotypes across diverse types of short "
        "texts in Italian. \nGiven a short text, assign a score that quantifies the degree to which the text contains or refers to a "
        "gender stereotype. A score ranges from 0 to 1, where 0 means no stereotype and 1 means very strong stereotype. Round the "
        "assigned value to the closest from the set 0, 0.25, 0.5, 0.75, and 1, emulating the level of agreement between different "
        "background people on the fact that the presented text contains stereotype. \nAlso assign the correct stereotype category "
        "(if present) from the following list: Role, Personality, Competence, Physical, Sexual, Relational. The text must be "
        "classified into a single category, independently of the score assigned. \nProvide a one-sentence explanation " 
        "in Italian justifying your score and category assignment."
    )

    assistant_prompt = "I will analyze the text and provide the score, category, and explanation."

    with open(input_path, "r", encoding="utf-8") as f_in:
        lines = f_in.readlines()

    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(process_entry, line, api_key, model, system_prompt, assistant_prompt, augment) 
            for line in lines
        ]
        
        for future in tqdm(as_completed(futures), total=len(lines), desc="Enriching dataset"):
            entry_list = future.result()
            if entry_list:
                results.extend(entry_list)

    with open(output_path, "w", encoding="utf-8") as f_out:
        for line in results:
            f_out.write(line + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrich dataset with LLM comments")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file")
    parser.add_argument("--model", type=str, default="gpt-5-mini", help="LLM model to use")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation")
    
    args = parser.parse_args()
    
    api_key = get_api_key()
    preprocess_dataset(args.input, args.output, api_key, args.model, args.workers, args.augment)
