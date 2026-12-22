import argparse
import random
import subprocess
import sys
from pathlib import Path

from hw04 import require_t4, rows, save_json, write_rows
from score import same_number


def check(root, style=None, batch_size=None):
    require_t4(colab_only=False)
    folder = root / "replay"
    folder.mkdir(exist_ok=True, parents=True)
    sample = random.Random(2026).sample(rows("data/test_inputs.jsonl"), 48)
    inputs = folder / "inputs.jsonl"
    write_rows(inputs, sample)
    results = {}
    for name in ("dpo", "grpo"):
        output = folder / f"{name}.jsonl"
        cmd = [sys.executable, "-u", "predict.py", "--adapter", str(root / f"adapter_{name}"),
               "--input", str(inputs), "--output", str(output)]
        if style:
            cmd.extend(["--prompt-style", style])
        if batch_size:
            cmd.extend(["--batch-size", str(batch_size)])
        subprocess.run(cmd, check=True)
        expected = {r["id"]:r["answer"] for r in rows(root / f"test_answers_{name}.jsonl")}
        predictions = rows(output)
        if [r["id"] for r in predictions] != [r["id"] for r in sample]:
            raise ValueError(f"Incomplete replay for {name}")
        matched, both_missing = 0, 0
        different = []
        for r in predictions:
            answer = expected[r["id"]]
            if same_number(r["answer"], answer):
                matched += 1
            elif answer is None and r["answer"] is None:
                both_missing += 1
            else:
                different.append(r["id"])
        results[name] = dict(total=len(sample), numeric_matches=matched, both_missing=both_missing,
                             differing_ids=different)
    save_json(root / "replay.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--prompt-style", choices=("plain", "worked", "finish", "finish_final"))
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    check(args.root.resolve(), args.prompt_style, args.batch_size)
