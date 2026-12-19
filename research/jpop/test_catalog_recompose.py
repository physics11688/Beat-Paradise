"""Recomposition rules on real catalog songs (no audio, a zero scoring model).

    python -m unittest discover -s research/jpop -p 'test_catalog_recompose.py'
"""
import json, unittest
from pathlib import Path
import numpy as np
import catalog_recompose as c
import game_song
import train

ROWS = json.loads((c.ROOT / "tools/audio-score.json").read_text(encoding="utf-8"))["tracks"]


class Flat:
    """JSMel stand-in: every melody equally typical."""
    def mean_bits(self, notes, rhythm=False):
        return 0.


def run(i, population=800):
    return c.recompose(ROWS[i], np.zeros(len(train.FEATURES)), Flat(), seed=i + 1, population=population)


class CatalogRecompose(unittest.TestCase):
    def test_changes_a_lot_and_keeps_the_rules(self):
        for i in (0, 3, 34, 80):  # funk, pop, 32-bar jazz, ballad
            song = c.Song(ROWS[i])
            lead, rep = run(i)
            self.assertGreaterEqual(rep["change"], .3, ROWS[i]["title"])
            self.assertTrue(all((t * 4) % 1 == 0 for t, _, _ in lead))
            self.assertTrue(all(b[0] > a[0] for a, b in zip(lead, lead[1:])))
            self.assertEqual(lead[-1][:2], song.lead[-1][:2])  # same final note
            orig = {(t, p) for t, p, _, _ in song.lead}
            for t, p, d in lead:
                self.assertTrue(song.lo <= p <= song.hi)
                if (t % 2 == 0 or d >= 1) and (t, p) not in orig:
                    self.assertIn(p % 12, song.tone_set(t))
            self.assertLessEqual(abs(len(lead) - len(song.lead)), .3 * len(song.lead) + 2)

    def test_keeps_the_songs_own_character(self):
        # The learned scores made every genre repeat notes like a nursery rhyme;
        # the default style score must keep repeats and steps near the original.
        def rates(ps):
            iv = np.diff(ps)
            return np.mean(iv == 0), np.mean(np.abs(iv) <= 2)
        before, after = [], []
        for i in (0, 3, 6, 34, 55, 80):
            before.append(rates([n for _, n, _, _ in c.Song(ROWS[i]).lead]))
            after.append(rates([p for _, p, _ in c.recompose(ROWS[i], seed=i + 1, population=2000)[0]]))
        (rb, sb), (ra, sa) = np.mean(before, axis=0), np.mean(after, axis=0)
        self.assertLess(abs(ra - rb), .04)
        self.assertLess(abs(sa - sb), .06)

    def test_returning_section_reuses_new_melody(self):
        lead, rep = run(34)
        reused = [w for w in rep["windows"] if "reused_from" in w]
        for w in reused:
            a, b = (w["reused_from"] - 1) * 4, (w["window"] - 1) * 4
            pa = [(t - a, p) for t, p, _ in lead if a <= t < a + 16]
            pb = [(t - b, p) for t, p, _ in lead if b <= t < b + 16]
            self.assertEqual([t for t, _ in pa], [t for t, _ in pb])
            self.assertEqual(len({q - p for (_, p), (_, q) in zip(pa, pb)}), 1)  # same melody, maybe moved

    def test_chart_and_score_stay_consistent(self):
        import sys
        sys.path.insert(0, str(c.ROOT / "tools"))
        from composer_ai import validate
        row = ROWS[3]
        lead, _ = run(3)
        bars = c.to_bars(lead, row["bars"])
        stage = dict(title=row["title"], bpm=row["bpm"], bars=game_song.stage_bars(bars))
        game_song.check(bars, stage)
        validate(c.new_row(row, lead, 80, "x.mp3"), stage)

    def test_double_stop_keeps_top_note(self):
        row = dict(events=[[2, 0, 60, 1, 80], [2, 0, 67, 1, 80], [2, 1, 62, 1, 80]])
        self.assertEqual([n for _, n, _, _ in c.lead_of(row)], [67, 62])


if __name__ == "__main__":
    unittest.main()
