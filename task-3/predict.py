"""Greedy decoding. Only generated tokens are parsed."""
import argparse
import json
from pathlib import Path

from hw03 import base_model, compact, demonstrations, get_tokenizer, load_rows, prompt, require_gpu


def parse_calls(text):
    try:
        calls = json.loads(text.strip(), parse_constant=reject_constant)
    except ValueError:
        return None
    if not isinstance(calls, list):
        return None
    for item in calls:
        if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                or not isinstance(item.get("arguments"), dict)):
            return None
    return calls


def reject_constant(value):
    raise ValueError(value)


def load_model(adapter):
    if adapter == "none":
        return base_model(False)
    from peft import PeftModel
    from huggingface_hub import hf_hub_download
    folder = Path(adapter)
    config = (folder / "hw03_inference.json" if folder.is_dir() else
              Path(hf_hub_download(adapter, "hw03_inference.json")))
    quantized = json.loads(config.read_text(encoding="utf-8"))["quantized"]
    return PeftModel.from_pretrained(base_model(quantized), adapter)


def predict(adapter, input_path, output_path, shots=0, batch_size=4):
    require_gpu()
    import torch
    rows = load_rows(input_path)
    demos = demonstrations() if shots == 3 else ()
    tokenizer = get_tokenizer()
    tokenizer.padding_side = "left"
    model = load_model(adapter).eval()
    output = Path(output_path)
    output.parent.mkdir(exist_ok=True, parents=True)
    partial = output.with_name(output.name + ".partial")
    with partial.open("w", encoding="utf-8") as handle, torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            texts = [prompt(tokenizer, row, demos) for row in batch]
            inputs = tokenizer(texts, padding=True, add_special_tokens=False,
                               return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                generated = model.generate(**inputs, do_sample=False, num_beams=1,
                                           max_new_tokens=256, use_cache=True,
                                           pad_token_id=tokenizer.pad_token_id)
            suffix = generated[:, inputs.input_ids.shape[1]:]
            answers = tokenizer.batch_decode(suffix, skip_special_tokens=True)
            for row, answer in zip(batch, answers):
                handle.write(compact({"id": row["id"], "calls": parse_calls(answer)}) + "\n")
            if start % (10 * batch_size) == 0:
                print(f"{start + len(batch)}/{len(rows)}", flush=True)
    partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="none, adapter directory, or HF Hub ID")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shots", type=int, choices=(0, 3), default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    predict(args.adapter, args.input, args.output, args.shots, args.batch_size)
