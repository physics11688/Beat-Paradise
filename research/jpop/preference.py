"""Fit a listener preference model from pairwise listening feedback.

Inputs are feedback JSON files exported by listening_review.html (they carry
the candidates' features). Optional batch.json files add pipeline labels for
the report. The model is a regularized Bradley-Terry / logistic model on
feature differences, in the same format as the other rankers, so
pop_generate.py can load it with --preference.

    python research/jpop/preference.py --dir research/jpop/feedback --out result/preference.json

Unlike the synthetic corruption rankers, this model is trained on actual
listener choices. With few judgments it is weak: the report says how well it
predicts held-out judgments and marks it unusable when it does not beat chance.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import train

FEATURES = list(train.FEATURES)


def load_feedback(paths):
    feats, judgments, batches = {}, [], set()
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "pairwise-listening":
            raise ValueError(f"{path}: not a pairwise listening export")
        if data["feature_names"] != FEATURES:
            raise ValueError(f"{path}: feature names differ from train.FEATURES")
        for c in data["candidates"]:
            v = np.array(c["features"], float)
            if c["id"] in feats and not np.allclose(feats[c["id"]], v, atol=1e-5):
                raise ValueError(f"{path}: candidate {c['id']} has inconsistent features")
            feats[c["id"]] = v
        for j in data["judgments"]:
            pref = int(j["preference"])
            if pref not in (-2, -1, 0, 1, 2) or j["a"] == j["b"]:
                raise ValueError(f"{path}: invalid judgment {j}")
            judgments.append(dict(a=j["a"], b=j["b"], preference=pref, tags=j.get("tags", []),
                                  memo=j.get("memo", ""), batch=data["batch"]))
        batches.add(data["batch"])
    missing = {x for j in judgments for x in (j["a"], j["b"])} - set(feats)
    if missing:
        raise ValueError(f"judgments refer to unknown candidates: {sorted(missing)}")
    return feats, judgments, batches


def load_labels(paths):
    labels = defaultdict(list)
    for path in paths:
        for c in json.loads(Path(path).read_text(encoding="utf-8"))["candidates"]:
            for label in c.get("labels", []):
                if label not in labels[c["id"]]:
                    labels[c["id"]].append(label)
    return dict(labels)


def examples(judgments, vec):
    """Rows (x, y, weight). A tie contributes half a win each way."""
    X, y, w = [], [], []
    for j in judgments:
        x = vec(j["a"]) - vec(j["b"])
        p = j["preference"]
        if p == 0:
            X += [x, x]; y += [1, 0]; w += [.5, .5]
        else:
            X.append(x); y.append(1 if p > 0 else 0); w.append(abs(p) / 2 + .5)  # 1 for "slightly", 1.5 for "clearly"
    return np.array(X, float).reshape(len(X), -1), np.array(y, float), np.array(w, float)


def fit_logistic(X, y, w, l2, steps=3000):
    """No intercept: the presentation side is randomized, so A-vs-B bias is not a melody property."""
    beta = np.zeros(X.shape[1])
    if not len(X):
        return beta
    # Fixed small step with exact gradient; the problem is convex and tiny.
    lr = 1 / (.25 * np.max(np.sum(X * X, axis=1)) + l2 + 1e-9)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -40, 40)))
        grad = X.T @ (w * (p - y)) / w.sum() + l2 * beta
        beta -= lr * grad
    return beta


def heldout_accuracy(judgments, feats, scale, l2, group):
    """Hold out each group (one judgment, or one batch), predict the strict judgments in it."""
    hits = total = 0
    for g in sorted({group(j) for j in judgments}):
        train_j = [j for j in judgments if group(j) != g]
        test_j = [j for j in judgments if group(j) == g and j["preference"] != 0]
        if not train_j or not test_j:
            continue
        beta = fit_logistic(*examples(train_j, lambda i: feats[i] / scale), l2)
        for j in test_j:
            s = float((feats[j["a"]] - feats[j["b"]]) / scale @ beta)
            if s == 0:
                hits += .5
            else:
                hits += float((s > 0) == (j["preference"] > 0))
            total += 1
    return (hits / total if total else None), total


def candidate_strengths(judgments, ids, l2=.1):
    """Feature-free Bradley-Terry scores per candidate, for the report."""
    index = {c: k for k, c in enumerate(ids)}
    def onehot(c):
        v = np.zeros(len(ids)); v[index[c]] = 1; return v
    beta = fit_logistic(*examples(judgments, onehot), l2)
    return {c: float(beta[index[c]] - beta.mean()) for c in ids}


def fit(feedback_paths, batch_paths=(), l2=1.0):
    feats, judgments, batches = load_feedback(feedback_paths)
    if not judgments:
        raise ValueError("no judgments in feedback files")
    labels = load_labels(batch_paths)
    ids = sorted({x for j in judgments for x in (j["a"], j["b"])})
    scale = np.maximum(np.std([feats[i] for i in ids], axis=0), .01)
    beta = fit_logistic(*examples(judgments, lambda i: feats[i] / scale), l2)
    strict = [j for j in judgments if j["preference"] != 0]
    loo, loo_n = heldout_accuracy(judgments, feats, scale, l2, lambda j: id(j))
    lobo, lobo_n = heldout_accuracy(judgments, feats, scale, l2, lambda j: j["batch"]) if len(batches) > 1 else (None, 0)
    # Repeated pairs (either order) show how consistent the listener is.
    seen = defaultdict(list)
    for j in judgments:
        key, sign = ((j["a"], j["b"]), 1) if j["a"] < j["b"] else ((j["b"], j["a"]), -1)
        seen[key].append(np.sign(j["preference"]) * sign)
    repeats = [v for v in seen.values() if len(v) > 1]
    consistency = (float(np.mean([abs(np.mean(v)) for v in repeats])) if repeats else None)
    side = float(np.mean([np.sign(j["preference"]) for j in strict])) if strict else 0.
    strengths = candidate_strengths(judgments, ids)
    record = defaultdict(lambda: [0, 0, 0])
    for j in judgments:
        p = j["preference"]
        win, lose = (j["a"], j["b"]) if p > 0 else (j["b"], j["a"])
        if p == 0:
            record[j["a"]][2] += 1; record[j["b"]][2] += 1
        else:
            record[win][0] += 1; record[lose][1] += 1
    tags = defaultdict(int)
    for j in strict:
        for t in j["tags"]:
            tags[t] += 1
    warnings = []
    if len(strict) < 20:
        warnings.append(f"only {len(strict)} non-tie judgments; treat weights as a rough hint")
    if loo is None or loo <= .5:
        warnings.append("held-out accuracy does not beat chance; do not steer generation with this model")
    if abs(side) > .5 and len(strict) >= 6:
        warnings.append("strong A/B side bias in answers; check that both sides were really compared")
    usable = loo is not None and loo > .5 and len(strict) >= 8
    order = np.argsort(-np.abs(beta))
    return dict(
        version=1, kind="listener-preference", usable=usable, warnings=warnings,
        model=dict(feature_names=FEATURES, weights=[float(x) for x in beta], scale=[float(x) for x in scale], l2=l2),
        data=dict(judgments=len(judgments), strict=len(strict), ties=len(judgments) - len(strict),
                  candidates=len(ids), batches=sorted(batches)),
        evaluation=dict(leave_one_judgment_out_accuracy=loo, evaluated=loo_n,
                        leave_one_batch_out_accuracy=lobo, batch_evaluated=lobo_n,
                        repeat_consistency=consistency, side_bias=side,
                        note="accuracy on held-out strict judgments; 0.5 is chance"),
        top_features=[dict(feature=FEATURES[k], weight=float(beta[k]),
                           direction="listener prefers higher" if beta[k] > 0 else "listener prefers lower")
                      for k in order[:6] if abs(beta[k]) > 1e-6],
        candidates=sorted([dict(id=c, labels=labels.get(c, []), strength=strengths[c], wins=record[c][0],
                                losses=record[c][1], ties=record[c][2]) for c in ids],
                          key=lambda r: -r["strength"]),
        reasons=dict(sorted(tags.items(), key=lambda kv: -kv[1])),
        memos=[j["memo"] for j in judgments if j["memo"]],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feedback", nargs="*", type=Path, default=[])
    ap.add_argument("--batch", nargs="*", type=Path, default=[], help="batch.json files for pipeline labels")
    ap.add_argument("--dir", type=Path, help="folder with feedback-*.json and batch*.json (searched recursively)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--l2", type=float, default=1.0)
    a = ap.parse_args()
    feedback, batches = list(a.feedback), list(a.batch)
    if a.dir:
        feedback += sorted(a.dir.rglob("feedback-*.json"))
        batches += sorted(a.dir.rglob("batch*.json"))
    if not feedback:
        ap.error("no feedback files given")
    report = fit(feedback, batches, a.l2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("usable", "warnings", "data", "evaluation", "top_features", "candidates")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
