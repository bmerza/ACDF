"""Export instruction/response pairs to ``data/corpus/train.jsonl``.

Example (Magicoder, 2,000 Python/Rust/C++ examples):

    PYTHONPATH=src python3 scripts/prepare_training_data.py --limit 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acdf.config import ALL_DOMAINS, LANG_TO_DOMAIN, TRAIN_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ise-uiuc/Magicoder-OSS-Instruct-75K-Instruction-Response")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--prompt-field", default="instruction")
    parser.add_argument("--completion-field", default="response")
    parser.add_argument("--lang-field", default="lang")
    parser.add_argument("--domain", choices=ALL_DOMAINS, default=None,
                        help="force one ACDF domain (ignore the language column)")
    parser.add_argument("--output", type=Path, default=TRAIN_PATH)
    parser.add_argument("--append", action="store_true", help="append to the existing file")
    parser.add_argument("--raw", action="store_true",
                        help="save every row without filtering or domain mapping")
    args = parser.parse_args()

    from datasets import load_dataset  # already installed in this environment

    ds = load_dataset(args.dataset, split=args.split)
    if not args.raw and not args.domain and args.lang_field in ds.column_names:
        ds = ds.filter(lambda r: str(r.get(args.lang_field, "")).lower() in LANG_TO_DOMAIN)
    ds = ds.shuffle(seed=0).select(range(min(args.limit, len(ds))))

    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("a" if args.append else "w", encoding="utf-8") as handle:
        for row in ds:
            if args.raw:
                record = {key: row[key] for key in (args.lang_field, args.prompt_field,
                                                    args.completion_field) if key in row}
            else:
                domain = args.domain or LANG_TO_DOMAIN.get(str(row.get(args.lang_field, "")).lower())
                prompt, completion = row.get(args.prompt_field), row.get(args.completion_field)
                if not domain or not isinstance(prompt, str) or not isinstance(completion, str):
                    continue
                if not prompt.strip() or not completion.strip():
                    continue
                record = {"domain": domain, "prompt": prompt, "completion": completion}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    print(f"wrote {written} examples to {path}")


if __name__ == "__main__":
    main()
