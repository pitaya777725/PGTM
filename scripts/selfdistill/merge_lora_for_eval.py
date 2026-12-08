"""Merge LoRA adapter weights into base model and save as HuggingFace model."""
import argparse
import torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--adapter_path", type=str, required=True,
                    help="Path to directory containing adapter_model.safetensors")
parser.add_argument("--output_path", type=str, required=True,
                    help="Where to save merged model")
args = parser.parse_args()

adapter_path = Path(args.adapter_path)
import json
with open(adapter_path / "adapter_config.json") as f:
    cfg = json.load(f)
base_model_path = cfg["base_model_name_or_path"]

print(f"[INFO] Base model: {base_model_path}")
print(f"[INFO] Adapter:    {adapter_path}")
print(f"[INFO] Output:     {args.output_path}")

print("[INFO] Loading base model in bf16...")
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="cpu",
    trust_remote_code=False,
)

print("[INFO] Loading LoRA adapter and merging...")
model = PeftModel.from_pretrained(model, str(adapter_path))
model = model.merge_and_unload()

print("[INFO] Saving merged model...")
model.save_pretrained(args.output_path)

tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
tokenizer.save_pretrained(args.output_path)

print(f"[DONE] Merged model saved to {args.output_path}")
