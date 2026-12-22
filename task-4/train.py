import argparse
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from hw04 import (GROUP, LIMIT, MODULES, N_TASKS, REVISION, SEED, decode, load_json,
                  model, prompt, require_t4, rows, save_json, tokenizer, train_sample, write_rows)
from score import is_correct


def collect(root):
    import torch
    from transformers import set_seed
    samples = train_sample()
    tok, net = tokenizer(), model().eval()
    groups, minutes = [], 0.0
    for pos in range(0, len(samples), 4):
        batch = samples[pos:pos + 4]
        part = root / "collection" / f"{pos:04}.json"
        if not part.exists():
            set_seed(SEED + pos)
            started = time.monotonic()
            generated = decode(net, tok, batch, sample=True)
            batch_groups = []
            for idx, row in enumerate(batch):
                texts = [s for s, _ in generated[idx * GROUP:(idx + 1) * GROUP]]
                batch_groups.append(dict(id=row["id"], texts=texts))
            torch.cuda.synchronize()
            save_json(part, dict(groups=batch_groups, minutes=(time.monotonic() - started) / 60))
        record = load_json(part)
        if [g["id"] for g in record["groups"]] != [r["id"] for r in batch]:
            raise ValueError(f"Stale preference shard: {part}")
        groups.extend(record["groups"])
        minutes += record["minutes"]
        if pos % 32 == 0:
            print(f"Preference collection: {pos + len(batch)}/{len(samples)}", flush=True)
    pairs = []
    for row, group in zip(samples, groups, strict=True):
        if len(group["texts"]) != GROUP:
            raise ValueError("Incomplete sampling group")
        good = [t for t in group["texts"] if is_correct(t, row["answer"])]
        bad = [t for t in group["texts"] if not is_correct(t, row["answer"])]
        if good and bad:
            pairs.append(dict(id=row["id"], prompt=prompt(tok, row), chosen=good[0], rejected=bad[0]))
    if not pairs:
        raise ValueError("No mixed-reward groups")
    write_rows(root / "pairs.jsonl", pairs)
    save_json(root / "collection.json", dict(generations=sum(len(g["texts"]) for g in groups),
                                             pairs=len(pairs), minutes=minutes))


def fit(name, root, gpu):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer
    set_seed(SEED)
    tok, base = tokenizer(), model()
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                      target_modules=MODULES, task_type="CAUSAL_LM")
    out = root / f"adapter_{name}"
    options = dict(output_dir=str(root / "logs" / name), fp16=True, bf16=False, seed=SEED,
                   learning_rate=2e-5, lr_scheduler_type="constant", warmup_steps=0,
                   per_device_train_batch_size=2, gradient_checkpointing=False,
                   gradient_accumulation_steps=2, logging_steps=1, save_strategy="no",
                   report_to="none", dataloader_num_workers=0, disable_tqdm=True,
                   optim="adamw_torch", weight_decay=0.0, max_grad_norm=1.0)
    train_generation_counts = Counter()
    if name == "grpo":
        def exact_number(completions, answer, task_id, **kwargs):
            train_generation_counts.update(task_id)
            return [float(is_correct(t, a)) for t, a in zip(completions, answer, strict=True)]

        dataset = Dataset.from_list([dict(task_id=r["id"], prompt=prompt(tok, r), answer=r["answer"])
                                     for r in train_sample()])
        options["gradient_accumulation_steps"] = 4
        args = GRPOConfig(**options, max_steps=N_TASKS * GROUP // 8, num_generations=GROUP,
                          num_iterations=1, max_completion_length=LIMIT, loss_type="grpo",
                          beta=0.0, temperature=0.8, top_p=0.95, top_k=0, use_vllm=False,
                          remove_unused_columns=False, generation_kwargs={"repetition_penalty": 1.0})
        trainer = GRPOTrainer(model=base, args=args, train_dataset=dataset, reward_funcs=exact_number,
                              processing_class=tok, peft_config=lora)
    else:
        pairs = rows(root / "pairs.jsonl")
        dataset = Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in pairs])
        beta = 0.1 if name == "dpo" else 0.3
        args = DPOConfig(**options, num_train_epochs=1, max_length=1024, beta=beta)
        trainer = DPOTrainer(model=base, args=args, train_dataset=dataset,
                             processing_class=tok, peft_config=lora)
    # Initial scale 1 avoids burning early T4 steps on FP16 overflows.
    scaler = trainer.accelerator.scaler
    if scaler is not None:
        scaler.scale(torch.ones((), device="cuda"))
        scaler.update(new_scale=1.0)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    trainer.train()
    torch.cuda.synchronize()
    minutes = (time.monotonic() - started) / 60
    if name == "grpo":
        expected = Counter({r["id"]: GROUP for r in train_sample()})
        if train_generation_counts != expected:
            raise ValueError(f"Unexpected GRPO generation counts: {train_generation_counts.total()}")
        curve = [dict(step=r["step"], reward=r["reward"]) for r in trainer.state.log_history if "reward" in r]
        if not curve:
            raise ValueError("Missing GRPO reward history")
        save_json(root / "reward_history.json", curve)
    trainer.model.save_pretrained(out)
    budget = load_json(root / "collection.json")
    count = train_generation_counts.total() if name == "grpo" else budget["generations"]
    stats = dict(name=name, generations=count, train_minutes=minutes,
                 peak_gib=torch.cuda.max_memory_allocated() / 2**30, gpu=gpu,
                 revision=REVISION, train_steps=trainer.state.global_step,
                 versions={p:version(p) for p in ("torch", "trl", "peft", "transformers", "accelerate")})
    save_json(root / f"{name}.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pairs", "dpo", "dpo_beta", "grpo"))
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()
    gpu = require_t4()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage == "pairs":
        collect(args.root)
    else:
        fit(args.stage, args.root, gpu)
