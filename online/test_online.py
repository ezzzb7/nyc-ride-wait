from app import app,P
from engine import *
import unittest
from fastapi.testclient import TestClient
@unittest.skipIf(P is None,'需要 data/history_2025-07.npz（python scripts/download_data.py --online）')
class Test(unittest.TestCase):
 def test_predict(self):
  c=TestClient(app); a=c.post('/api/predict',json={'issue':980,'h':2});self.assertEqual(a.status_code,200);j=a.json();self.assertEqual(len(j['rows']),len(IDS));self.assertNotIn('actual',j['rows'][0]);self.assertEqual(j['target'],'2025-07-21T10:30');self.assertEqual(c.get('/api/actual?issue=980&h=2').status_code,200)
 def test_future(self):
  q=P.copy();q[:,980:]=999999;np.testing.assert_array_equal(features(P[:,:980],980,2),features(q[:,:980],980,2))
 def test_external(self):
  c=TestClient(app);a=c.post('/api/predict',json={'mode':'external','h':1,'origin':'2026-12-01T00:00','zone_ids':IDS.tolist(),'pickup':P[:,:336].tolist()});self.assertEqual(a.status_code,200);self.assertEqual(a.json()['target'],'2026-12-08T00:00')
 def test_invalid(self):self.assertEqual(TestClient(app).post('/api/predict',json={'issue':10,'h':1}).status_code,400)
if __name__=='__main__':unittest.main()
