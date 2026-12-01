import unittest
from generate_data import generate
from analytics import prepare, anomalies, evaluate, estimate_rul
class TestBatteryIQ(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.d=prepare(generate())
    def test_data(self):
        self.assertEqual(len(self.d),7200)
        self.assertTrue(self.d.soh_pct.between(0,110).all())
    def test_anomalies(self): self.assertGreater(anomalies(self.d).anomaly.sum(),0)
    def test_model(self):
        p,m=evaluate(self.d); self.assertEqual(p.cell_id.nunique(),3); self.assertLess(m['mae'],m['baseline_mae'])
    def test_lifetime(self): self.assertEqual(len(estimate_rul(self.d)),12)
if __name__=='__main__': unittest.main()
