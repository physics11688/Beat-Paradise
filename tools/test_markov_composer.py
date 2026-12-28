import math
import unittest
from markov_composer import Chain, Model, make_piece, generate, catalog_candidates
from composer_ai import load_catalog, validate, GENRES

class MarkovTests(unittest.TestCase):
    def test_probabilities_and_backoff(self):
        m=Chain(6,(-1,0,1))
        for _ in range(20):
            m.observe([1,0,-1],(0,1),1)
            m.observe([-1,0,-1],(0,1),-1)
        p=m.distribution([1,0,-1],(0,1))
        self.assertAlmostEqual(sum(p.values()),1)
        self.assertGreater(p[1],p[-1])
        self.assertAlmostEqual(p[1],m.probability([1,0,-1],(0,1),1))
        self.assertAlmostEqual(sum(m.distribution([99],(99,)).values()),1)

    def test_generation_deterministic(self):
        lead=[(t,60+(t//4)%5,3) for t in range(0,128,4)]
        back=[(t,48,4) for t in range(0,128,4)]
        p=make_piece("fixture",8,lead,back)
        m=Model(6);m.learn(p)
        a=generate(m,p,33);b=generate(m,p,33)
        self.assertEqual(a,b)
        self.assertTrue(all(x[1]+x[3]<=y[1] for x,y in zip(a,a[1:])))
        self.assertGreaterEqual(len(a),16)
        self.assertTrue(math.isfinite(m.score(p)["pitch"][0]))

    def test_all_catalog_genres(self):
        rows,stages=load_catalog()
        items,rejected=catalog_candidates(rows,stages,GENRES,2,20261216)
        self.assertFalse(rejected)
        self.assertEqual(len(items),2*len(GENRES))
        for item in items:
            validate(item["score"],item["stage"])
            self.assertGreaterEqual(item["training_tracks"],1)

if __name__=="__main__":
    unittest.main()
