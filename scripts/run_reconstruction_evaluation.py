"""Reconstruct text from saved triplet lists and compare it with a shared checklist."""

import argparse
import json
import math
from itertools import groupby
from pathlib import Path
from textwrap import indent

from wikontic_exp import api_client, experiment_io, extraction, reconstruction, recorded_calls
from wikontic_exp.experiment_io import comparison_lists, digest, load_sources, read_jsonl, select_ids

if __package__:
    from . import run_judging
else:
    import run_judging


COMPARE = "\n".join((
    reconstruction.COMPARE,
    reconstruction.load_prompt("compare_evaluation_rules.txt"),
))


def load_checklists(path, ids):
    checklists = extraction._strict_json(path.read_text(encoding="utf-8"))
    if not isinstance(checklists, dict):
        raise ValueError("Checklists must be an object keyed by input_id.")
    for iid in ids:
        items = checklists.get(iid)
        if not isinstance(items, dict) or not items or not all(
            name and isinstance(text, str) and text.strip() for name, text in items.items()
        ):
            raise ValueError(f"{iid}: expected a nonempty object mapping item names to claims.")
    return checklists


def reconstruction_tasks(answers, sources, checklists):
    tasks = []
    for answer in answers:
        source = sources[answer["input_id"]]
        triplets = answer["triplets"]
        meta = {
            "input_id": answer["input_id"], "method": answer["method"],
            "extraction_status": answer["status"], "extraction_model": answer["model"],
            "extraction_source": answer["source"], "triplets": triplets,
            "title": source["title"], "paragraph_text": source["paragraph_text"],
            "checklist": checklists[answer["input_id"]],
        }
        if answer["status"] != "ok":
            task = {"body": None, "without_call": {"status": "no_extraction"}}
        elif not triplets:
            task = {"body": None, "without_call": {"status": "empty", "raw_text": ""}}
        else:
            task = {"body": reconstruction.build_request(
                run_judging.JUDGE_MODEL, reconstruction.RECONSTRUCT, {"triplets": triplets},
            )}
        tasks.append({"metadata": meta, **task})
    return tasks


def comparison_tasks(tasks, reconstructions):
    comparisons = []
    for task, row in zip(tasks, reconstructions, strict=True):
        meta = {
            **task["metadata"], "reconstruction": row.get("raw_text"),
            "reconstruction_result_file": row["result_file"],
        }
        if row["status"] == "ok":
            task = {"body": reconstruction.build_request(run_judging.JUDGE_MODEL, COMPARE, {
                "title": meta["title"], "source": meta["paragraph_text"],
                "checklist": meta["checklist"], "reconstruction": meta["reconstruction"],
            })}
        elif row["status"] == "empty":
            items = {name: {"status": "omitted", "quote": ""} for name in meta["checklist"]}
            task = {"body": None, "without_call": {
                "status": "empty", "review": {"items": items, "unsupported_additions": []},
            }}
        else:
            task = {"body": None, "without_call": {
                "status": "no_reconstruction", "error": row.get("error", row["status"]),
            }}
        comparisons.append({"metadata": meta, **task})
    return comparisons


def parse_review(raw, meta):
    review = reconstruction.parse_comparison(
        raw, meta["checklist"], meta["reconstruction"], allow_extra_item_fields=True,
    )
    return {"status": "ok", "review": review}


def render_review(ids, reconstructions, comparisons):
    methods = sorted({row["method"] for row in comparisons})
    accepted = {(row["input_id"], row["method"]): row["review"] for row in comparisons if "review" in row}
    common = [iid for iid in ids if all((iid, method) in accepted for method in methods)]
    lines = [
        "# Reconstruction evaluation", "",
        "Each checklist comes from the source and is shared by all methods for that paragraph. "
        "The table summarizes what the judge found in the reconstructions. "
        "For a disputed detail, read the source, triplets and reconstruction together, "
        "and record the supporting triplet numbers and your verdict in the last column.", "",
        f"Paragraphs with comparable results: {len(common)}/{len(ids)}.", "",
        "| Method | Full | Partial | Omitted | Contradicted |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in methods:
        statuses = [
            item["status"] for iid in common for item in accepted[iid, method]["items"].values()
        ]
        lines.append(f"| {method} | " + " | ".join(str(statuses.count(label)) for label in reconstruction.LABELS) + " |")
    lines.extend(["", "| Stage | Input tokens | Output tokens |", "|---|---:|---:|"])
    stages = (
        ("Reconstruction", reconstructions, {"empty", "no_extraction"}),
        ("Comparison", comparisons, {"empty", "no_reconstruction"}),
    )
    for stage, rows, skipped in stages:
        calls = [row for row in rows if row["status"] not in skipped]
        tokens = [reconstruction.token_usage(calls, field)
                  for field in ("prompt_tokens", "completion_tokens")]
        lines.append(f"| {stage} | {' | '.join(tokens)} |")

    for iid, group in groupby(comparisons, key=lambda row: row["input_id"]):
        rows = list(group)
        source = rows[0]
        lines.extend(["", f"## {source['title']} (`{iid}`)", "", source["paragraph_text"], "", "**Checklist**", ""])
        lines.extend(f"- `{name}`: {claim}" for name, claim in source["checklist"].items())
        for row in rows:
            lines.extend(["", f"### {row['method']}", "", "**Triplets**", ""])
            lines.extend(f"    {i}. {json.dumps(t, ensure_ascii=False)}"
                         for i, t in enumerate(row["triplets"] or [], start=1))
            if not row["triplets"]:
                lines.append(f"Extraction status: `{row['extraction_status']}`; no triplets.")
            passage = row["reconstruction"]
            lines.extend(["", "**Reconstruction**", "", indent(passage or "(none)", "    "), ""])
            if review := row.get("review"):
                lines.extend(["| Item | Verdict | Quote | Triplet numbers / reviewer notes |", "|---|---|---|---|"])
                for name, item in review["items"].items():
                    quote = " ".join(item["quote"].splitlines()).replace("|", r"\|")
                    lines.append(f"| `{name}` | {item['status']} | {quote} | |")
                lines.extend(["", "**Unsupported by the source:** "
                              + json.dumps(review["unsupported_additions"], ensure_ascii=False)])
            else:
                lines.append(f"**Comparison unavailable:** {row['error']}")
            lines.extend(["", f"[Reconstruction log]({row['reconstruction_result_file']}) · "
                          f"[Comparison log]({row['result_file']})"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--checklists", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--creds-file", type=Path, default=api_client.DEFAULT_CREDS_FILE)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--execute", action="store_true", help="send requests to Claude via OpenRouter")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")

    reconstruction_path = args.out_dir / "reconstructions.jsonl"
    comparison_path = args.out_dir / "comparisons.jsonl"
    report_path = args.out_dir / "review.md"
    inputs = {path.resolve() for path in (args.sample, args.checklists, args.answers, experiment_io.INPUTS)}
    if inputs.intersection(path.resolve() for path in (reconstruction_path, comparison_path, report_path)):
        parser.error("Output files must be separate from the inputs.")
    try:
        sources = load_sources()
        ids = select_ids(sources, sample=args.sample)
        checklists = load_checklists(args.checklists, ids)
        tasks = reconstruction_tasks(comparison_lists(ids, path=args.answers), sources, checklists)
        calls = sum(task["body"] is not None for task in tasks)
        print(f"{len(ids)} paragraphs, {len(tasks)} lists, up to {calls} reconstructions and {calls} comparisons.",
              flush=True)
        if not args.execute:
            return
        if report_path.exists():
            raise FileExistsError(f"Review already exists: {report_path}")
        version_paths = (
            __file__, reconstruction.__file__, run_judging.__file__,
            api_client.__file__, experiment_io.__file__, extraction.__file__, recorded_calls.__file__,
        )
        options = {
            "base_url": run_judging.JUDGE_URL, "api_key": run_judging.read_openrouter_key(args.creds_file),
            "timeout": args.timeout, "limit": None,
            "version": digest([Path(path).read_text(encoding="utf-8") for path in version_paths]),
        }
        recorded_calls.run_recorded(reconstruction_path, tasks, stage="reconstruction",
                                    parse=lambda text, meta: {"status": "ok"}, **options)
        reconstructions = read_jsonl(reconstruction_path)
        recorded_calls.run_recorded(comparison_path, comparison_tasks(tasks, reconstructions),
                                    stage="comparison", parse=parse_review, **options)
        comparisons = read_jsonl(comparison_path)
        report = render_review(ids, reconstructions, comparisons)
        with report_path.open("x", encoding="utf-8") as file:
            file.write(report)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Manual review: {report_path}")
    if unavailable := sum("review" not in row for row in comparisons):
        parser.exit(1, f"Comparison unavailable for {unavailable} lists. See the report.\n")


if __name__ == "__main__":
    main()
