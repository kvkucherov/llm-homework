"""Fit one adapter on the fixed sample and save the halfway and final weights."""
import argparse
import json
import math
import time
from pathlib import Path

from hw03 import (ATTENTION, CONFIGS, REVISION, SEED, base_model, compact, get_tokenizer,
                  load_rows, prompt, require_gpu, train_rows)

SAMPLE_SIZE = 2400
MICRO_BATCH = 2
ACCUM = 8
MAX_LENGTH = 1536
LR = 2e-4


def encode(tokenizer, rows):
    examples = []
    for row in rows:
        prefix = tokenizer.encode(prompt(tokenizer, row), add_special_tokens=False)
        answer = tokenizer.encode(compact(row["answers"]), add_special_tokens=False)
        answer.append(tokenizer.eos_token_id)
        if len(prefix) + len(answer) <= MAX_LENGTH:
            examples.append((prefix, answer))
    return examples


def batch_loss(model, examples, pad_id):
    import torch
    import torch.nn.functional as F
    width = max(len(p) + len(a) for p, a in examples)
    tokens, masks, labels = [], [], []
    for prefix, answer in examples:
        pad = width - len(prefix) - len(answer)
        tokens.append(prefix + answer + [pad_id] * pad)
        masks.append([1] * (width - pad) + [0] * pad)
        labels.append([-100] * (len(prefix) - 1) + answer + [-100] * (pad + 1))
    targets = torch.tensor(labels, device="cuda")
    # Compute expensive vocabulary logits only at positions predicting an answer token.
    positions = (targets != -100).any(dim=0).nonzero(as_tuple=True)[0]
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=torch.tensor(tokens, device="cuda"),
                       attention_mask=torch.tensor(masks, device="cuda"),
                       logits_to_keep=positions, use_cache=False).logits
        return F.cross_entropy(logits.flatten(0, 1).float(), targets[:, positions].reshape(-1),
                               reduction="sum", ignore_index=-100)


def train(name, output, count):
    gpu = require_gpu()
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import set_seed
    rank, alpha, scope, quantized = CONFIGS[name]
    set_seed(SEED)
    tokenizer = get_tokenizer()
    rows = train_rows(load_rows("data/train.jsonl"), count)
    examples = encode(tokenizer, rows)
    if not examples:
        raise ValueError("No complete examples fit the context limit")
    model = base_model(quantized)
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                        target_modules=ATTENTION if scope == "attention" else "all-linear",
                        task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.train()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
    effective_batch = MICRO_BATCH * ACCUM
    n_steps = math.ceil(len(examples) / effective_batch)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    updates = 0
    for step, start in enumerate(range(0, len(examples), effective_batch), 1):
        group = examples[start:start + effective_batch]
        # Similar lengths within each update reduce padding without changing its examples.
        group = sorted(group, key=lambda x: len(x[0]) + len(x[1]))
        target_count = sum(len(answer) for _, answer in group)
        for attempt in range(10):
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(group), MICRO_BATCH):
                loss = batch_loss(model, group[offset:offset + MICRO_BATCH], tokenizer.pad_token_id)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite forward loss at step {step}, offset {offset}")
                scaler.scale(loss / target_count).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                updates += 1
                break
            print(f"Retrying step {step} after FP16 overflow, scale={scaler.get_scale()}", flush=True)
        else:
            raise FloatingPointError(f"Nonfinite gradients after {attempt + 1} attempts at step {step}")
        if step % 10 == 0 or step == n_steps:
            print(f"{name}: {step}/{n_steps}, successful updates {updates}", flush=True)
        labels = []
        if step == max(1, n_steps // 2):
            labels.append("half")
        if step == n_steps:
            labels.append("full")
        for label in labels:
            torch.cuda.synchronize()
            stats = dict(config=name, checkpoint=label, rank=rank, alpha=alpha, scope=scope,
                         quantized=quantized, trainable_params=num_params, train_minutes=(time.monotonic() - started)/60,
                         peak_memory_gb=torch.cuda.max_memory_allocated() / 2**30, gpu=gpu,
                         steps=step, updates=updates, seen_examples=min(step*effective_batch, len(examples)),
                         selected=count, retained=len(examples), seed=SEED, revision=REVISION,
                         torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
            folder = output / label
            model.save_pretrained(folder)
            (folder / "hw03_inference.json").write_text(compact({"quantized": quantized}), encoding="utf-8")
            temp = folder / "training.tmp"
            temp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
            temp.replace(folder / "training.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--config", choices=CONFIGS)
    selection.add_argument("--from-selection", type=Path, help="training.json from the published adapter")
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=SAMPLE_SIZE)
    args = parser.parse_args()
    if args.from_selection:
        selected = json.loads(args.from_selection.read_text(encoding="utf-8"))
        train(selected["config"], args.output, selected["selected"])
        print("Selected checkpoint:", Path(args.output) / selected["checkpoint"])
    else:
        train(args.config, args.output, args.count)
