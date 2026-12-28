"""Turn answers saved in the cloud listening page's `judgments` collection into
the feedback JSON that preference.py reads.

Input documents may be a JSON array or JSON lines, each either the document's
data itself or a wrapper with a `data` field (as the artifact db tools return).

    python research/jpop/feedback_from_db.py --batch listening/batch.json \
        --docs judgments.jsonl --out research/jpop/feedback/<batch>/feedback-<batch>.json
"""
import argparse, json
from pathlib import Path


def read_docs(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        items = json.loads(text)
    else:
        items = [json.loads(line) for line in text.splitlines() if line.strip().startswith("{")]
    return [x.get("data", x) if isinstance(x.get("data"), dict) else x for x in items]


def convert(batch, docs):
    pairs = {(p["a"], p["b"]) for p in batch["pairs"]}
    judgments = {}
    for d in docs:
        if d.get("batch") != batch["batch"]:
            continue
        if (d["a"], d["b"]) not in pairs:
            raise ValueError(f"answer for a pair that is not in this batch: {d['a']} vs {d['b']}")
        j = {k: d[k] for k in ("a", "b", "preference", "tags", "memo", "listened", "order", "at") if k in d}
        key = (d["a"], d["b"])
        if key not in judgments or j.get("at", "") > judgments[key].get("at", ""):
            judgments[key] = j
    if not judgments:
        raise ValueError(f"no answers for batch {batch['batch']}")
    return dict(version=1, kind="pairwise-listening", batch=batch["batch"], feature_names=batch["feature_names"],
                scale="preference: +2 = A clearly better, -2 = B clearly better",
                candidates=[dict(id=c["id"], features=c["features"]) for c in batch["candidates"]],
                judgments=sorted(judgments.values(), key=lambda j: j.get("order", 0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fb = convert(json.loads(a.batch.read_text(encoding="utf-8")), read_docs(a.docs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(fb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(fb['judgments'])} answers for batch {fb['batch']} -> {a.out}")


if __name__ == "__main__":
    main()
