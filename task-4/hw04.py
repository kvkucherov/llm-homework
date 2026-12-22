import hashlib
import json
import os
import random
from pathlib import Path
from urllib.request import urlopen

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
COURSE = "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw04_dpo_grpo/data/"
HASHES = {
    "train.jsonl": "580526f3e24eb925a5eeae0211ce9df3a201b21cb924e1f3195b24030736849d",
    "dev.jsonl": "6e81b459044e220ed198f35a109005287dcd5d8f1b9f67e339e012f072fcabe2",
    "test_inputs.jsonl": "4a21b4eb450162769fca6a3ca9d366a3139f14f082785a5410be3b59f680fc08",
}
SEED, N_TASKS, GROUP, LIMIT = 42, 256, 4, 256
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
           "in_proj_a", "in_proj_b", "out_proj"]
SYSTEM = ("Solve the word problem. Show the necessary calculations in a few short lines. "
          "End with a separate final line in the exact format #### followed by a space "
          "and the numerical answer. Use the marker only on the final line.")


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(content)
    os.replace(temp, path)


def save_json(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode())


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_rows(path, rows):
    atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())


def rows(path):
    with Path(path).open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if len({r["id"] for r in records}) != len(records):
        raise ValueError(f"Duplicate IDs in {path}")
    return records


def fetch():
    for name, sha in HASHES.items():
        path = Path("data") / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            continue
        with urlopen(COURSE + name, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch: {name}")
        atomic(path, payload)


def train_sample():
    return random.Random(SEED).sample(rows("data/train.jsonl"), N_TASKS)


def require_t4(*, colab_only=True):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select a hosted Colab T4 GPU runtime.")
    name = torch.cuda.get_device_name(0)
    if "T4" not in name.split():
        raise RuntimeError(f"Expected a T4, got {name}")
    if colab_only:
        import google.colab
        if not Path("/content").is_dir():
            raise RuntimeError("Training requires a hosted Colab T4 runtime.")
    return name


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def model(adapter="none"):
    import torch
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32,
                                               device_map={"": 0})
    if adapter == "none":
        return base
    from peft import PeftModel
    return PeftModel.from_pretrained(base, adapter)


def messages_for(row, style="plain"):
    messages = [{"role": "system", "content": SYSTEM}]
    if style == "worked":
        messages[0]["content"] = ("Write short calculation lines as in the two examples. "
                                  "Always put the final number alone after #### on the last line. "
                                  "Use plain digits, with no currency symbol, unit or LaTeX there.")
        # Two examples from the fixed training sample (tr_3764 and tr_7132).
        messages += [
            {"role": "user", "content": "Freddy is 2 years younger than Stephanie. Stephanie is 4 times as old as Job. If Job is 5, how old is Freddy?"},
            {"role": "assistant", "content": "Stephanie is 5 * 4 = 20 years old.\nFreddy is 20 - 2 = 18 years old.\n#### 18"},
            {"role": "user", "content": "A package of candy has 3 servings with 120 calories each.  John eats half the package.  How many calories did he eat?"},
            {"role": "assistant", "content": "There are 3 * 120 = 360 calories in the package.\nJohn eats 360 / 2 = 180 calories.\n#### 180"},
        ]
    elif style != "plain":
        raise ValueError(f"Unknown prompt style: {style}")
    messages.append({"role": "user", "content": row["question"]})
    return messages


def prompt(tok, row, style="plain"):
    messages = messages_for(row, style)
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def generate(net, tok, prompts, limit, sample=False):
    import torch
    encoded = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    options = dict(do_sample=sample, max_new_tokens=limit, num_beams=1, use_cache=True,
                   pad_token_id=tok.pad_token_id, repetition_penalty=1.0)
    if sample:
        options.update(temperature=0.8, top_p=0.95, top_k=0, num_return_sequences=GROUP)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        tokens = net.generate(**encoded, **options)[:, encoded.input_ids.shape[1]:]
    stop = net.generation_config.eos_token_id or tok.eos_token_id
    stop = {stop} if isinstance(stop, int) else set(stop)
    output = []
    for seq in tokens.tolist():
        end = next((i for i, t in enumerate(seq) if t in stop), len(seq))
        output.append((tok.decode(seq[:end], skip_special_tokens=True), end))
    return output


def decode(net, tok, batch, sample=False, style="plain"):
    return generate(net, tok, [prompt(tok, r, style) for r in batch], LIMIT, sample=sample)


if __name__ == "__main__":
    fetch()
