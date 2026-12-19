"""Chart conversion for game_song.py (no audio).

    python -m unittest discover -s research/jpop -p 'test_game_song.py'
"""
import unittest
import game_song as g
from pop_seed import MELODY


class GameSong(unittest.TestCase):
    def test_seed_chart_taps_every_onset(self):
        stage = dict(title="t", bpm=g.BPM, bars=g.stage_bars(MELODY))
        g.check(MELODY, stage)
        self.assertEqual(len(g.onsets(stage)), sum(len(b) for b in MELODY))

    def test_long_note_is_tied_and_rests_fill_the_bar(self):
        bar = g.stage_bars([[(74, 2.5, 1.25), (71, .5, .5)]])[0]  # unsorted on purpose
        self.assertEqual(bar, [[.5, 0, 0, 0], [.5, 1, 0, 0], [1, 0, 0, 0], [.5, 0, 0, 0],
                               [1, 1, 0, 0], [.25, 1, 0, 1], [.25, 0, 0, 0]])

    def test_short_gate_rounds_to_grid(self):
        bar = g.stage_bars([[(71, 3.5, .43)]])[0]
        self.assertEqual(bar[-1], [.5, 1, 0, 0])
        self.assertEqual(sum(d for d, *_ in bar), 4)

    def test_chorus_phrase_starts_are_accented(self):
        bars = g.stage_bars(MELODY)
        first_hit = lambda bar: next(x for x in bar if x[1])
        self.assertEqual([first_hit(bars[i])[2] for i in (0, 16, 17, 20, 24, 28)], [0, 1, 0, 1, 1, 1])

    def test_levels_tap_subsets_on_the_beat(self):
        full = sum(len(b) for b in MELODY)
        easy, normal = g.level_melody(MELODY, "easy"), g.level_melody(MELODY, "normal")
        self.assertTrue(all(n[1] % 2 == 0 for b in easy for n in b))
        self.assertLess(sum(map(len, easy)), sum(map(len, normal)))
        self.assertLess(sum(map(len, normal)), full)
        for part in (easy, normal):
            g.check(part, dict(bars=g.stage_bars(part)))
        with self.assertRaises(ValueError):
            g.level_melody([[(60, .5, .5)]], "normal")

    def test_held_note_is_cut_at_next_onset(self):
        self.assertEqual(g.stage_bars([[(60, 0, 1), (62, .5, .5)]])[0][:2], [[.5, 1, 0, 0], [.5, 1, 0, 0]])

    def test_chord_in_melody_rejected(self):
        with self.assertRaises(ValueError):
            g.stage_bars([[(60, 0, 1), (64, 0, 1)]])


if __name__ == "__main__":
    unittest.main()
