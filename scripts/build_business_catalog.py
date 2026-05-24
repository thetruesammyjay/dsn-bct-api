#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def compact_attributes(attrs: Any, max_len: int = 800) -> str:
    if not attrs:
        return ""
    try:
        s = json.dumps(attrs, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        s = str(attrs)
    if len(s) > max_len:
        return s[: max_len - 1] + "…"
    return s


def business_text_block(b: dict[str, Any]) -> str:
    cats = b.get("categories") or ""
    parts = [
        f"name: {b.get('name', '')}",
        f"categories: {cats}",
        f"location: {b.get('city', '')}, {b.get('state', '')} {b.get('postal_code', '')}",
        f"address: {b.get('address', '')}",
        f"business_avg_stars: {b.get('stars', '')}",
        f"business_review_count: {b.get('review_count', '')}",
        f"is_open: {b.get('is_open', '')}",
    ]
    attr = compact_attributes(b.get("attributes"))
    if attr:
        parts.append(f"attributes_json: {attr}")
    return "\n".join(parts)


def main() -> None:
    root = repo_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--business-json", type=Path, default=root / "yelp_dataset" / "extracted" / "yelp_academic_dataset_business.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "business_catalog.jsonl")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--only-open", action="store_true")
    args = parser.parse_args()

    if not args.business_json.is_file():
        raise SystemExit(f"Missing {args.business_json}")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with args.business_json.open(encoding="utf-8", errors="replace") as fin, args.output.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            b = json.loads(line)
            if args.only_open and int(b.get("is_open", 0)) != 1:
                continue
            bid = b.get("business_id")
            if not bid:
                continue
            row = {
                "business_id": bid,
                "name": b.get("name") or "",
                "categories": b.get("categories") or "",
                "city": b.get("city") or "",
                "state": b.get("state") or "",
                "stars": float(b.get("stars") or 0),
                "review_count": int(b.get("review_count") or 0),
                "is_open": int(b.get("is_open") or 0),
                "text_for_embedding": business_text_block(b),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if args.max_rows is not None and n >= args.max_rows:
                break

    print(f"Wrote {n} businesses -> {args.output}")


if __name__ == "__main__":
    main()
