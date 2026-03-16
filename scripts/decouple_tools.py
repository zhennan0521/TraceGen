import json
from pathlib import Path

def decouple_tools(base_dir="data/get_tools"):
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
            
        print(f"Decoupling tools in {jsonl_file}...")
        seen_tool_ids = set()
        decoupled_count = 0
        original_count = 0
        
        output_file = subdir / "decoupled_tools.jsonl"
        
        try:
            with open(jsonl_file, "r", encoding="utf-8") as fin, \
                 open(output_file, "w", encoding="utf-8") as fout:
                for line in fin:
                    original_count += 1
                    tool = json.loads(line)
                    tool_id = tool.get("tool_id")
                    
                    if tool_id and tool_id not in seen_tool_ids:
                        seen_tool_ids.add(tool_id)
                        fout.write(json.dumps(tool, ensure_ascii=False) + "\n")
                        decoupled_count += 1
            
            print(f"  Original: {original_count}, Decoupled: {decoupled_count}")
            print(f"  Saved to {output_file}")
            
            # Re-sample from the decoupled file
            sample_output = subdir / "example.json"
            samples = []
            with open(output_file, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 5:
                        break
                    samples.append(json.loads(line))
            
            with open(sample_output, "w", encoding="utf-8") as f:
                json.dump(samples, f, indent=2, ensure_ascii=False)
            print(f"  Updated sample to {sample_output}")
            
        except Exception as e:
            print(f"  Error processing {jsonl_file}: {e}")

if __name__ == "__main__":
    decouple_tools()
