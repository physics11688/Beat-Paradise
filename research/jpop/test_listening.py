"""Tests for the listening loop with synthetic listeners (no corpus, no audio).

    python -m unittest discover -s research/jpop -p 'test_listening.py'

A simulated listener is not evidence of musical quality; these tests only check
that judgments flow from the page format into a model that pop_generate uses.
"""
import json, random, tempfile, unittest
from pathlib import Path
import numpy as np
import train
import listening_batch as lb
import preference
import feedback_from_db
import pop_generate
import motif_learning
from pop_seed import MELODY

LEAP = train.FEATURES.index("mean_interval")
DENSITY = train.FEATURES.index("note_density")


def variants(n, seed=1):
    rng = random.Random(seed)
    seen, out = {lb.melody_id(lb.check_melody(MELODY))}, []
    while len(out) < n:
        mel = []
        for s in range(0, 32, 4):
            mel += pop_generate.mutate(rng, s) if rng.random() < .8 else [list(b) for b in MELODY[s:s + 4]]
        mel = lb.check_melody(mel)
        if lb.melody_id(mel) not in seen:
            seen.add(lb.melody_id(mel)); out.append(mel)
    return out


def simulated_feedback(meta, pick, noise=0., seed=0):
    """Answer every pair of a batch with a listener who prefers larger pick(features)."""
    rng = random.Random(seed)
    feats = {c["id"]: np.array(c["features"]) for c in meta["candidates"]}
    judgments = []
    for k, p in enumerate(meta["pairs"]):
        d = pick(feats[p["a"]]) - pick(feats[p["b"]]) + rng.gauss(0, noise)
        pref = 0 if abs(d) < 1e-9 else (2 if d > 0 else -2) if abs(d) > .02 else (1 if d > 0 else -1)
        judgments.append(dict(a=p["a"], b=p["b"], preference=pref, tags=[], memo="", listened=dict(a=20, b=20), order=k))
    return dict(version=1, kind="pairwise-listening", batch=meta["batch"], feature_names=meta["feature_names"],
                candidates=[dict(id=c["id"], features=c["features"]) for c in meta["candidates"]], judgments=judgments)


class ListeningLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def batch(self, n=8, pairs=28, name="b", **kw):
        cands = [("seed", MELODY)] + [(f"v{i}", m) for i, m in enumerate(variants(n - 1, seed=sum(map(ord, name))))]
        return lb.build(cands, self.tmp / name, pairs=pairs, **kw)

    def test_batch_is_blind_and_complete(self):
        meta = self.batch(6, pairs=8)
        html = (self.tmp / "b" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("__BATCH__", html)
        self.assertNotIn('"labels"', html)          # pipeline names never reach the page
        self.assertNotIn('"melody"', html)
        page = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
        self.assertEqual(len(page["pairs"]), 8)
        heard = {x for p in page["pairs"] for x in (p["a"], p["b"])}
        self.assertEqual(heard, {c["id"] for c in page["candidates"]})   # everyone gets heard
        self.assertEqual(len({tuple(sorted((p["a"], p["b"]))) for p in page["pairs"]}), 8)
        self.assertTrue(all(len(c["features"]) == len(train.FEATURES) for c in page["candidates"]))
        self.assertEqual(meta["candidates"][0]["labels"] or None, meta["candidates"][0]["labels"])

    def test_duplicates_are_merged(self):
        meta = lb.build([("a", MELODY), ("b", MELODY), ("c", variants(1)[0])], self.tmp / "d", pairs=5)
        self.assertEqual(len(meta["candidates"]), 2)
        self.assertEqual(len(meta["pairs"]), 1)
        self.assertIn(["a", "b"], [c["labels"] for c in meta["candidates"]])

    def test_tied_over_barline_accepted(self):
        mel = [list(map(list, b)) for b in MELODY]
        mel[15] = mel[15][:-1] + [[74, 3.0, 1.75]]          # tied into bar 17
        mel[16] = [[n[0], n[1], n[2]] for n in mel[16] if n[1] >= .75]
        lb.check_melody(mel)
        with self.assertRaises(ValueError):
            lb.check_melody(mel[:31] + [[[67, 0, 4.5]]])     # runs past the end of the song
        with self.assertRaises(ValueError):
            lb.check_melody(mel[:31] + [[[67, 4.0, .5]]])    # onset outside its bar

    def test_cloud_answers_convert(self):
        meta = self.batch(5, pairs=4, name="c")
        fb = simulated_feedback(meta, lambda v: v[DENSITY])
        for k, j in enumerate(fb["judgments"]):
            j["preference"] = 2 if k % 2 == 0 else -1
        docs = [dict(data=dict(j, batch=meta["batch"], at="2026-12-19T00:00:00Z")) for j in fb["judgments"]]
        old = dict(docs[0]["data"], preference=-docs[0]["data"]["preference"], at="2000-01-01")
        docs.append(dict(data=old))                                   # an older answer to the same pair
        docs.append(dict(data=dict(docs[1]["data"], batch="other")))  # another batch is ignored
        path = self.tmp / "docs.jsonl"
        path.write_text("\n".join(json.dumps(d) for d in docs))
        out = feedback_from_db.convert(json.loads((self.tmp / "c" / "batch.json").read_text(encoding="utf-8")),
                                       feedback_from_db.read_docs(path))
        self.assertEqual(len(out["judgments"]), 4)
        self.assertEqual(out["judgments"][0]["preference"], fb["judgments"][0]["preference"])
        p = self.tmp / "feedback-c.json"; p.write_text(json.dumps(out))
        preference.fit([p])

    def test_song_vector_is_window_mean(self):
        mel = variants(1)[0]
        windows = [lb.window_vector(mel[s:s + 4], s) for s in range(0, 32, 4)]
        np.testing.assert_allclose(lb.song_vector(mel), np.mean(windows, axis=0))

    def test_model_learns_simulated_taste(self):
        files = []
        for k, name in enumerate(["b1", "b2"]):
            meta = self.batch(10, pairs=30, name=name)
            fb = simulated_feedback(meta, lambda v: -v[LEAP], noise=.01, seed=k)
            path = self.tmp / f"feedback-{name}.json"
            path.write_text(json.dumps(fb)); files.append(path)
        report = preference.fit(files, [self.tmp / n / "batch.json" for n in ("b1", "b2")])
        self.assertTrue(report["usable"], report["warnings"])
        self.assertGreater(report["evaluation"]["leave_one_judgment_out_accuracy"], .7)
        self.assertGreater(report["evaluation"]["leave_one_batch_out_accuracy"], .7)
        self.assertLess(report["model"]["weights"][LEAP], 0)        # prefers smaller melodic steps
        self.assertTrue(all(c["labels"] for c in report["candidates"]))

    def test_random_listener_is_flagged(self):
        meta = self.batch(8, pairs=28)
        rng = random.Random(3)
        fb = simulated_feedback(meta, lambda v: rng.random())
        path = self.tmp / "feedback-r.json"; path.write_text(json.dumps(fb))
        report = preference.fit([path])
        acc = report["evaluation"]["leave_one_judgment_out_accuracy"]
        if acc is not None and acc <= .5:
            self.assertFalse(report["usable"])
            self.assertTrue(any("chance" in w for w in report["warnings"]))

    def test_inconsistent_features_rejected(self):
        meta = self.batch(4, pairs=3)
        fb = simulated_feedback(meta, lambda v: v[DENSITY])
        bad = json.loads(json.dumps(fb)); bad["candidates"][0]["features"][0] += 1
        p1, p2 = self.tmp / "feedback-1.json", self.tmp / "feedback-2.json"
        p1.write_text(json.dumps(fb)); p2.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            preference.fit([p1, p2])

    def test_uncertain_pairs_first(self):
        meta = self.batch(8, pairs=28, name="u1")
        fb = simulated_feedback(meta, lambda v: v[DENSITY])
        path = self.tmp / "feedback-u.json"; path.write_text(json.dumps(fb))
        model = self.tmp / "pref.json"; model.write_text(json.dumps(preference.fit([path])))
        w = lb.load_preference(model)
        cands = [(c["labels"][0], c["melody"]) for c in meta["candidates"]]
        nxt = lb.build(cands, self.tmp / "u2", pairs=4, preference=model)
        vec = {c["id"]: np.array(c["features"]) for c in nxt["candidates"]}
        gaps = sorted(abs(float((vec[a] - vec[b]) @ w)) for a, b in
                      [(x["id"], y["id"]) for i, x in enumerate(nxt["candidates"]) for y in nxt["candidates"][i + 1:]])
        asked = [abs(float((vec[p["a"]] - vec[p["b"]]) @ w)) for p in nxt["pairs"]]
        self.assertLessEqual(np.median(asked), np.median(gaps) + 1e-9)

    def test_pop_generate_follows_listener(self):
        models = self.tmp / "models"; models.mkdir()
        zero = lambda names: dict(feature_names=list(names), weights=[0.] * len(names), scale=[1.] * len(names))
        (models / "rwc.json").write_text(json.dumps(dict(ranker=dict(zero(train.FEATURES), section_profiles={},
                                                                     train_songs=0, heldout_songs=0))))
        (models / "motifs.json").write_text(json.dumps(dict(model=dict(zero(motif_learning.FEATURES), train_songs=0))))
        weights = [0.] * len(train.FEATURES); weights[DENSITY] = 50.
        pref = self.tmp / "pref.json"
        pref.write_text(json.dumps(dict(kind="listener-preference", usable=True, warnings=[],
                                        model=dict(feature_names=list(train.FEATURES), weights=weights,
                                                   scale=[1.] * len(weights)))))
        plain, _ = pop_generate.generate(models, population=64)
        steered, report = pop_generate.generate(models, population=64,
                                                preference=pop_generate.load_preference(pref), preference_weight=2.)
        count = lambda m: sum(len(b) for b in m)
        self.assertGreater(count(steered), count(plain))
        self.assertTrue(any(p["listener_delta_clipped"] > 0 for p in report["phrases"]))

    def test_unusable_model_refused(self):
        pref = self.tmp / "pref.json"
        pref.write_text(json.dumps(dict(kind="listener-preference", usable=False, warnings=["too few"],
                                        model=dict(feature_names=list(train.FEATURES), weights=[0.] * 17, scale=[1.] * 17))))
        with self.assertRaises(ValueError):
            pop_generate.load_preference(pref)
        self.assertEqual(len(pop_generate.load_preference(pref, force=True)), 17)


if __name__ == "__main__":
    unittest.main()
