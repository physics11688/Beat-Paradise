import unittest
from composer_ai import chart, normalize_lead, candidate, load_catalog, GENRES, validate
class ComposerTests(unittest.TestCase):
    def test_chart_cross_bar(self):
        lead=[[2,0,60,1,80],[2,3.5,64,1,80],[2,5,67,.75,90]]
        b=chart(lead,2)
        self.assertEqual(b[1][0],[.5,1,0,1])
        self.assertTrue(all(sum(t[0] for t in bar)==4 for bar in b))
    def test_polyphony_and_overlap(self):
        notes=[[2,0,60,2,80],[2,.01,67,2,80],[2,1,65,1,80]]
        self.assertEqual(normalize_lead(notes,1),[[2,0,67,1,80],[2,1,65,1,80]])
    def test_all_catalog_genres(self):
        rows,stages=load_catalog()
        self.assertEqual(set(GENRES),{s["genre"] for s in stages if s.get("genre")})
        for genre in GENRES:
            r,s=next((r,s) for r,s in zip(rows,stages) if s.get("genre")==genre)
            fixture=[[2,i,60+(i%5),.75,80] for i in range(r["bars"]*4)]
            c=candidate(r,s,fixture,"melody",7,"synthetic-test")
            validate(c["score"],c["stage"])
            self.assertEqual([e for e in r["events"] if e[0]!=2],[e for e in c["score"]["events"] if e[0]!=2])
    def test_empty(self):
        r,s=next(zip(*load_catalog()))
        with self.assertRaises(ValueError):
            candidate(r,s,[],"melody",0,"test")
if __name__=="__main__":
    unittest.main()
