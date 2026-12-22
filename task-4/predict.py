import argparse
from pathlib import Path

from hw04 import LIMIT, generate, load_json, messages_for, model, prompt, require_t4, rows, tokenizer, write_rows
from score import extract_answer


def predict(adapter, source, output, batch_size, style):
    require_t4(colab_only=False)
    data = rows(source)
    tok, net = tokenizer(), model(adapter).eval()
    result, lengths = [], []
    for start in range(0, len(data), batch_size):
        batch = data[start:start + batch_size]
        if style in {"finish", "finish_final"}:
            generated = finish_solutions(net, tok, batch)
            if style == "finish_final":
                generated = finish_format(net, tok, batch, generated)
        else:
            generated = generate(net, tok, [prompt(tok, r, style) for r in batch], LIMIT)
        for item, (text, length) in zip(batch, generated, strict=True):
            result.append(dict(id=item["id"], text=text, answer=extract_answer(text)))
            lengths.append(dict(id=item["id"], tokens=length))
        if start % (10 * batch_size) == 0:
            print(f"{output}: {len(result)}/{len(data)}", flush=True)
    write_rows(Path(output).with_suffix(".lengths.jsonl"), lengths)
    write_rows(output, result)


def finish_solutions(net, tok, batch):
    # Reserve 64 tokens for the numerical conclusion. Both calls are greedy.
    final_budget = 64
    drafts = generate(net, tok, [prompt(tok, r) for r in batch], LIMIT - final_budget)
    needed = [i for i, (text, _) in enumerate(drafts) if extract_answer(text) is None]
    if not needed:
        return drafts
    requests = []
    for i in needed:
        messages = messages_for(batch[i])
        messages.extend([{"role":"assistant", "content":drafts[i][0]},
                         {"role":"user", "content":"Finish the calculation above. Reply with exactly one line: "
                          "four hash signs, one space, and your final numerical answer. "
                          "Use digits, with no unit, currency symbol or LaTeX. Stop after the number."}])
        requests.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False))
    for i, (ending, extra) in zip(needed, generate(net, tok, requests, final_budget), strict=True):
        text, length = drafts[i]
        drafts[i] = (text + "\n" + ending, length + extra)
    return drafts


def finish_format(net, tok, batch, drafts):
    # Leave room for EOS from two earlier calls and one short formatting request.
    for i, (text, length) in enumerate(drafts):
        if extract_answer(text) is not None or length + 18 > LIMIT:
            continue
        messages = messages_for(batch[i])
        messages.extend([{"role": "assistant", "content": text},
                         {"role": "user", "content": "Restate your numerical result in this exact layout:\n"
                          "#### <number>\nReplace <number> with your result. Return only that line."}])
        request = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
        (ending, extra), = generate(net, tok, [request], 16)
        drafts[i] = (text + "\n" + ending, length + extra)
    return drafts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="none, adapter directory, or Hub ID")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-style", choices=("plain", "worked", "finish", "finish_final"))
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    settings = Path(__file__).with_name("inference.json")
    default = load_json(settings) if settings.exists() else {"style":"plain", "batch_size":16}
    batch_size = default["batch_size"] if args.batch_size is None else args.batch_size
    if batch_size < 1:
        parser.error("--batch-size must be positive")
    predict(args.adapter, args.input, args.output, batch_size, args.prompt_style or default["style"])
