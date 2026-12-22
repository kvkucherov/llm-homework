import argparse
import shutil
import sys
import subprocess
from pathlib import Path

from check_replay import check
from experiment import NAMES, analyze, archive
from hw04 import require_t4, rows, save_json
from score import score


def evaluate(root, output, style, previous=None, dev_only=False):
    require_t4()
    output.mkdir(parents=True, exist_ok=True)
    dev = rows("data/dev.jsonl")
    original, candidate = {}, {}

    def generate(name, split):
        destination = output / f"{split}_answers_{name}.jsonl"
        if not destination.exists():
            adapter = "none" if name == "base" else str(root / f"adapter_{name}")
            src = Path("data") / ("dev.jsonl" if split == "dev" else "test_inputs.jsonl")
            subprocess.run([sys.executable, "-u", "predict.py", "--adapter", adapter, "--input", str(src),
                            "--output", str(destination), "--prompt-style", style, "--batch-size", "32"],
                           check=True)
        return rows(destination)

    for name in NAMES:
        original_dev = root / f"dev_answers_{name}.jsonl"
        if not original_dev.exists():
            adapter = "none" if name == "base" else str(root / f"adapter_{name}")
            subprocess.run([sys.executable, "-u", "predict.py", "--adapter", adapter, "--input", "data/dev.jsonl",
                            "--output", str(original_dev), "--prompt-style", "plain", "--batch-size", "16"],
                           check=True)
        for metrics, predictions in ((original, rows(original_dev)),
                                     (candidate, generate(name, "dev"))):
            res = score(predictions, dev)
            if res["missing"] or res["field_mismatch"] or res["extra_ids"] or res["duplicates"]:
                raise ValueError(f"Incomplete dev file for {name}")
            metrics[name] = {k:res[k] for k in ("accuracy", "answer_share")}
    adapter_names = ("dpo", "grpo")
    def rank(metrics):
        format_rate = min(metrics[name]["answer_share"] for name in adapter_names)
        accuracy = sum(metrics[name]["accuracy"] for name in adapter_names) / 2
        # First satisfy the format requirement on dev. Compare accuracy among eligible prompts.
        return (format_rate >= .95, accuracy if format_rate >= .95 else format_rate, accuracy)
    alternatives = {"plain": original}
    if previous:
        from hw04 import load_json
        comparison = load_json(previous / "prompt_comparison.json")
        alternatives["worked"] = comparison["worked"]
    selected = rank(candidate) > max(rank(metrics) for metrics in alternatives.values())
    save_json(output / "prompt_comparison.json", {**alternatives, style:candidate, "selected":selected})
    print("Dev prompt comparison:", alternatives, candidate, "selected:", selected, flush=True)
    if dev_only or not selected:
        return
    for name in ("base", "dpo", "grpo"):
        generate(name, "test")
    for src in root.iterdir():
        if src.name.startswith("adapter_"):
            shutil.copytree(src, output / src.name, dirs_exist_ok=True)
        elif src.name in {"collection.json", "pairs.jsonl", "reward_history.json", "dpo.json", "grpo.json", "dpo_beta.json"}:
            shutil.copy2(src, output / src.name)
    save_json(output / "inference.json", {"style":style, "batch_size":32})
    analyze(output)
    archive(output)
    check(output, style, 32)
    archive(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidate", choices=("worked", "finish"), default="worked")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--dev-only", action="store_true", help="Compare dev predictions and stop before test generation")
    args = parser.parse_args()
    if args.root.resolve() == args.output.resolve():
        parser.error("Use a separate output directory for the second prompt.")
    evaluate(args.root.resolve(), args.output.resolve(), args.candidate, args.previous, args.dev_only)
