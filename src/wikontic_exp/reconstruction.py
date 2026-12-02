"""Shared prompts, requests, and validation for reconstruction evaluations."""

import json
import re

from .experiment_io import ROOT
from .extraction import _strict_json


PROMPT_DIR = ROOT / "prompts/reconstruction"
LABELS = ("full", "partial", "omitted", "contradicted")


def load_prompt(filename):
    return (PROMPT_DIR / filename).read_text(encoding="utf-8").removesuffix("\n")


RECONSTRUCT = load_prompt("reconstruct.txt")
COMPARE = load_prompt("compare.txt")


def build_request(model, instruction, payload):
    return {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }


def parse_comparison(raw, checklist, passage, *, allow_extra_item_fields=False):
    """Validate checklist verdicts and quotes, optionally discarding extra item fields."""
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.I | re.S)
    review = _strict_json(fence[1] if fence else text)
    if not isinstance(review, dict) or review.keys() != {"items", "unsupported_additions"}:
        raise ValueError("Expected items and unsupported_additions.")
    items = review["items"]
    if not isinstance(items, dict) or items.keys() != checklist.keys():
        raise ValueError("Expected exactly one verdict per checklist item.")

    def is_quote(quote):
        return isinstance(quote, str) and bool(quote.strip()) and quote in passage

    required_fields = {"status", "quote"}
    verdicts = {}
    for name, item in items.items():
        if (
            not isinstance(item, dict)
            or not required_fields <= item.keys()
            or (not allow_extra_item_fields and item.keys() != required_fields)
        ):
            raise ValueError(f"{name}: expected status and quote.")
        status, quote = item["status"], item["quote"]
        valid_quote = quote == "" if status == "omitted" else is_quote(quote)
        if status not in LABELS or not valid_quote:
            raise ValueError(f"{name}: expected a valid verdict with a verbatim quote, or omitted with no quote.")
        verdicts[name] = {"status": status, "quote": quote}

    extras = review["unsupported_additions"]
    if not isinstance(extras, list) or not all(is_quote(quote) for quote in extras):
        raise ValueError("Unsupported additions must be verbatim quotes from the reconstruction.")
    return {"items": verdicts, "unsupported_additions": extras}


def token_usage(rows, field):
    counts = []
    for row in rows:
        usage = row.get("usage")
        if isinstance(usage, dict):
            value = usage.get(field)
            if type(value) is int and value >= 0:
                counts.append(value)
    if not counts:
        return "unreported"
    return f"{sum(counts):,} ({len(counts)}/{len(rows)} calls reported)"
