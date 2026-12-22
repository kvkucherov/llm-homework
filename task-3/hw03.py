"""Shared data, prompts and model loading for the course task."""
import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlopen

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
COURSE = "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw03_lora_tools/data/"
HASHES = {
    "train.jsonl": "57690995b6177670a1ad524a2a8b8d0f0a6db6ad58d401b0c92ed262c6c32c1b",
    "dev.jsonl": "a602738888273e8690a75e2e3427a115d45112cad1800374749c568d78b905db",
    "test_inputs.jsonl": "b3ae1cc7d8a05f19eea416c3c41d112c1a41a98320abdbdb6c7eca3adeeee1fa",
}
SEED = 42
ATTENTION = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
             "q_proj", "k_proj", "v_proj", "o_proj"]
# (rank, alpha, module scope, four-bit base)
CONFIGS = {
    "lora8_attn": (8, 16, "attention", False),
    "lora8_all": (8, 16, "linear", False),
    "lora16_all": (16, 32, "linear", False),
    "lora16_alpha16": (16, 16, "linear", False),
    "qlora16_all": (16, 32, "linear", True),
}
SYSTEM = (
    'Select the functions needed to answer the request using the available tools. '
    'Return only a JSON array of calls, each with "name" and "arguments". '
    'Use exact function and parameter names and preserve JSON value types. '
    'Include all necessary calls. If the required tool is unavailable, return [].'
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_rows(path):
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in {path}")
    return rows


def fetch_data():
    root = Path("data")
    root.mkdir(exist_ok=True)
    for name, digest in HASHES.items():
        path = root / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(COURSE + name, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        temp = path.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(path)


def train_rows(rows, count, seed=SEED):
    rng = random.Random(seed)
    if not 1 <= count <= len(rows):
        raise ValueError("Training sample size must be within the train split")
    sample = rng.sample(rows, count)
    candidates = []
    for index, row in enumerate(sample):
        tools_used = {call["name"] for call in row["answers"]}
        remaining = [tool for tool in row["tools"] if tool["name"] not in tools_used]
        if tools_used and remaining:
            candidates.append((index, remaining))
    for index, remaining in rng.sample(candidates, min(count // 5, len(candidates))):
        sample[index] = dict(sample[index], tools=remaining, answers=[])
    return sample


def user_message(row):
    return "Available tools:\n" + compact(row["tools"]) + "\nRequest:\n" + row["query"]


def prompt(tokenizer, row, demos=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for demo in demos:
        messages.extend([{"role": "user", "content": user_message(demo)},
                         {"role": "assistant", "content": compact(demo["answers"])}])
    messages.append({"role": "user", "content": user_message(row)})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def demonstrations():
    # Fixed training examples for the entire 3-shot evaluation.
    by_id = {row["id"]: row for row in load_rows("data/train.jsonl")}
    return [by_id[key] for key in ("tr_0001", "tr_0002", "tr_1755")]


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("Требуется облачная GPU. В Colab выберите T4 и повторите запуск.")
    return torch.cuda.get_device_name(0)


def get_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def base_model(quantized):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    options = dict(revision=REVISION, device_map={"": 0}, dtype=torch.float32)
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(MODEL, **options)


if __name__ == "__main__":
    fetch_data()
