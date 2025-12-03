import json
import argparse

def filter_dataset(input_path, output_path):
    print(f"Filtering {input_path} -> {output_path}")
    
    count = 0
    kept = 0
    
    with open(input_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:
        
        for line in f_in:
            count += 1
            try:
                entry = json.loads(line)
                entry_id = entry.get("id", "")
                
                # Logic:
                # 1. Keep original (no "_var_" in ID)
                # 2. Keep var_0_it ("_var_0_it" in ID)
                # 3. Discard everything else (English, other vars)
                
                if "_var_" not in entry_id:
                    # Original
                    f_out.write(line)
                    kept += 1
                elif "_var_0_it" in entry_id:
                    # Italian Variant 0
                    f_out.write(line)
                    kept += 1
                
            except json.JSONDecodeError:
                continue
                
    print(f"Processed {count} lines. Kept {kept} lines.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    filter_dataset(args.input, args.output)
