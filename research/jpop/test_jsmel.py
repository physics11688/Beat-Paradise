"""Tests for the JSMel scorer and its use in pop_generate (synthetic melodies, no download).

    python -m unittest discover -s research/jpop -p 'test_jsmel.py'
"""
import json, random, tempfile, unittest
from fractions import Fraction
from pathlib import Path
import jsmel
import jsmel_score
import pop_generate
import train
import motif_learning
from pop_seed import MELODY

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def spell(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def corpus(n=60, unit=1, seed=3):
    """Melodies in JSMel's text format: mostly steps of 1-2 semitones in eighth notes."""
    rng = random.Random(seed); files = {}
    for k in range(n):
        p = 67 + rng.randrange(-3, 4); ps, ds = [], []
        for i in range(24):
            if i and i % 8 == 0:
                ps.append("rest"); ds.append(str(Fraction(1, 2) / unit))
            ps.append(spell(p)); ds.append(str(Fraction(1, 2) / unit if rng.random() < .85 else Fraction(1) / unit))
            p += rng.choice([-2, -1, 1, 2, 0])
        files[f"P_T{k:03d}.txt"] = " ".join(ps).encode()
        files[f"D_T{k:03d}.txt"] = " ".join(ds).encode()
    return files


def fitted(unit=1, **kw):
    songs, rejected = jsmel.parse(corpus(unit=unit, **kw))
    assert not rejected, rejected
    return jsmel.learn(songs)


class JSMelScorer(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def save(self, model):
        path = self.tmp / "jsmel.json"
        # Same layout as jsmel.py writes: {"model": {"scorer": ...}}.
        path.write_text(json.dumps(dict(source="test", model=model)))
        return path

    def test_scorer_round_trip_and_counts(self):
        model = fitted()
        s = jsmel_score.Scorer.load(self.save(model))
        self.assertEqual(s.melodies, 60)
        self.assertEqual(s.unit_beats, 1.)
        self.assertEqual(s.total, sum(s.joint.values()))
        # Scorer is fitted on every melody, the held-out report on 4/5 of them.
        self.assertGreater(s.total, model["training_events"])

    def test_whole_note_unit_is_inferred(self):
        self.assertEqual(fitted(unit=4)["scorer"]["duration_unit_beats"], 4.)
        a = jsmel_score.Scorer(dict(scorer=fitted(unit=1)["scorer"]))
        b = jsmel_score.Scorer(dict(scorer=fitted(unit=4)["scorer"]))
        notes = jsmel_score.flatten(MELODY[:4])
        self.assertAlmostEqual(a.mean_bits(notes), b.mean_bits(notes), places=9)

    def test_typical_motion_scores_lower(self):
        s = jsmel_score.Scorer(dict(scorer=fitted()["scorer"]))
        steps = [(67 + (i % 3), i * .5, .5) for i in range(12)]
        leaps = [(60 + (i % 2) * 11, i * .75, .75) for i in range(12)]
        self.assertLess(s.mean_bits(steps) + 1, s.mean_bits(leaps))

    def test_contour_learns_what_follows_a_leap(self):
        # Corpus: every upward fourth is answered by a step down.
        files = {}
        for k in range(30):
            ps = [60, 65, 63, 62, 67, 65, 64, 69, 67, 65, 60]
            files[f"P_L{k:03d}.txt"] = " ".join(spell(p + k % 5) for p in ps).encode()
            files[f"D_L{k:03d}.txt"] = " ".join(["1/2"] * len(ps)).encode()
        songs, _ = jsmel.parse(files)
        s = jsmel_score.Scorer(dict(model=jsmel.learn(songs)))
        self.assertLess(s.interval_bits(5, -2), s.interval_bits(5, 5))
        recover = [(60, 0, .5), (65, .5, .5), (63, 1, .5)]
        onward = [(60, 0, .5), (65, .5, .5), (70, 1, .5)]
        self.assertLess(s.mean_bits(recover), s.mean_bits(onward))
        # A rest of a beat or more starts a new phrase (no previous interval).
        self.assertEqual(jsmel_score.contour_pairs([(5, 12, 0), (-2, 12, 24)], 1.), [(99, 5), (99, -2)])

    def test_events_follow_training_alphabet(self):
        # Rest before a note is the gap from the previous note's end, in units.
        ev = jsmel_score.events([(60, 0, .5), (62, 1, .5), (59, 1.5, 2)], unit_beats=1)
        self.assertEqual(ev, [(2, 12, 12), (-3, 48, 0)])

    def test_pop_generate_uses_jsmel(self):
        models = self.tmp / "models"; models.mkdir()
        zero = lambda names: dict(feature_names=list(names), weights=[0.] * len(names), scale=[1.] * len(names))
        (models / "rwc.json").write_text(json.dumps(dict(ranker=dict(zero(train.FEATURES), section_profiles={},
                                                                     train_songs=0, heldout_songs=0))))
        (models / "motifs.json").write_text(json.dumps(dict(model=dict(zero(motif_learning.FEATURES), train_songs=0))))
        s = jsmel_score.Scorer.load(self.save(fitted()))
        plain, _ = pop_generate.generate(models, population=64)
        steered, report = pop_generate.generate(models, population=64, jsmel=s, jsmel_weight=3.)
        bits = lambda m: s.mean_bits(jsmel_score.flatten(m))
        self.assertLess(bits(steered), bits(plain))
        self.assertTrue(any(p["jsmel_delta_clipped"] > 0 for p in report["phrases"]))
        self.assertEqual(report["jsmel_melodies"], 60)
        self.assertTrue(pop_generate.validate(steered, 0))


if __name__ == "__main__":
    unittest.main()
