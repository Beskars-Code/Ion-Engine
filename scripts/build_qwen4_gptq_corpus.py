
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from urllib.parse import urlencode
from urllib.request import urlopen

from tokenizers import Tokenizer

SOURCES = [
    ("multi", "wikimedia/wikipedia", f"20231101.{language}", "train")
    for language in ("pl", "vi", "da", "eu", "es", "fr", "zh", "ja", "ar", "ru", "de", "hi")
] + [
    ("chat", "HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
    ("code", "iamtarun/python_code_instructions_18k_alpaca", "default", "train"),
    ("reason", "openai/gsm8k", "main", "train"),
    ("tools", "glaiveai/glaive-function-calling-v2", "default", "train"),
]
SPAN = 48

def load_rows(source):
    domain, dataset, config, split = source
    request = dict(dataset=dataset, config=config, split=split)
    endpoint = "first-rows" if domain == "multi" else "rows"
    if domain != "multi":
        request.update(offset=4096, length=100)
    url = f"https://datasets-server.huggingface.co/{endpoint}?{urlencode(request)}"
    with urlopen(url, timeout=90) as response:
        rows = json.load(response)["rows"]
    return [(f"{dataset}/{config}/{split}/{item['row_idx']}", item["row"]) for item in rows]

def turn(role, content):
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"

def passages(domain, config, row):
    if domain == "multi":
        sentences = row["text"].splitlines()
        chunks, chunk = [], row["title"]
        for sentence in sentences:
            if len(chunk) >= 850:
                chunks.append(chunk)
                chunk = ""
            chunk += "\n" + sentence
        if len(chunk) >= 140:
            chunks.append(chunk)
        return [(f"multi_{config.split('.')[-1]}", chunk) for chunk in chunks[:4]]
    if domain == "chat":
        return [(domain, "".join(turn(m["role"], m["content"]) for m in row["messages"]))]
    if domain == "code":
        return [(domain, turn("user", row["instruction"] + "\n" + row["input"])
                 + turn("assistant", row["output"]))]
    if domain == "reason":
        return [(domain, turn("user", row["question"]) + turn("assistant", row["answer"]))]
    return [(domain, turn("system", row["system"]) + row["chat"])]

def spans(ids):
    return (tuple(ids[i:i + SPAN]) for i in range(len(ids) - SPAN + 1))

def assemble(inputs, tokenizer, seen):
    fit, heldout = [], []
    rejected = 0
    for source, rows in zip(SOURCES, inputs):
        domain, _, config, _ = source
        random.Random(2708).shuffle(rows)
        for position, (source_id, row) in enumerate(rows):
            destination = heldout if position % 5 == 0 else fit
            for label, passage in passages(domain, config, row):
                ids = tokenizer.encode(passage, add_special_tokens=False).ids[:512]
                if len(ids) < 16:
                    continue
                keys = set(spans(ids))
                if not keys.isdisjoint(seen):
                    rejected += 1
                    continue
                seen.update(keys)
                destination.append({"domain": label, "text": passage, "source": source_id})
    return fit, heldout, rejected

def balance(rows, per_domain):
    groups = {}
    for row in rows:
        groups.setdefault(row["domain"].split("_")[0], []).append(row)
    for domain, group in groups.items():
        random.Random(1951).shuffle(group)
        if len(group) < per_domain:
            raise ValueError(f"Only {len(group)} distinct calibration passages for {domain}")
    return [group[i] for i in range(per_domain) for group in groups.values()]

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Build mixed GPTQ fit and held-out corpora with Basalt token overlap screening.'
        ) if sys.flags.optimize < 2 else None,
    )
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("basalt_corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    seen = set()
    with args.basalt_corpus.open(encoding="utf-8") as corpus:
        for line in corpus:
            seen.update(spans(json.loads(line)["ids"]))
    with ThreadPoolExecutor(max_workers=8) as pool:
        inputs = list(pool.map(load_rows, SOURCES))
    fit, heldout, rejected = assemble(inputs, tokenizer, seen)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows, count in (("fit", fit, 48), ("heldout", heldout, 12)):
        result = balance(rows, count)
        (args.output / f"{name}-corpus.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        print(f"{name}: {len(result)} passages, {count} in each domain")
    print(f"Rejected {rejected} passages with a shared {SPAN}-token span")

if __name__ == "__main__":
    main()
