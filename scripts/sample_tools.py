import json
import os
from pathlib import Path

def sample_tools(base_dir="data/get_tools", n=5):
    base_path = Path(base_dir)
    if not base_path.exists():
        print(f"Base directory {base_dir} does not exist.")
        return
        
    for subdir in base_path.iterdir():
        if not subdir.is_dir():
            continue
        
        jsonl_file = subdir / "tools.jsonl"
        if not jsonl_file.exists():
            continue
            
        print(f"Sampling from {jsonl_file}...")
        samples = []
        try:
            with open(jsonl_file, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= n:
                        break
                    samples.append(json.loads(line))
            
            output_file = subdir / "example.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(samples, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(samples)} samples to {output_file}")
        except Exception as e:
            print(f"  Error processing {jsonl_file}: {e}")

if __name__ == "__main__":
    sample_tools()
