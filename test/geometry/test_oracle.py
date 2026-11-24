import unittest
from fractions import Fraction as F
from oracle import MeshReference,bits,distance2

class ExactOracle(unittest.TestCase):
 def test_closed_primitive(self):
  self.assertEqual(distance2([[F(0),F(0)],[F(1),F(0)]],[F(2),F(1)]),2)
  self.assertEqual(distance2([[F(0),F(0)]]*3,[F(1),F(1)]),2)
 def test_segment_and_ray_differ(self):
  mesh=MeshReference(dict(dim=2,vertices=[[bits(x) for x in p] for p in [[0.,0.],[1.,0.],[0.,1.]]],cells=[[0,1,2]]))
  self.assertEqual(mesh.segment([.25,.25],[.375,.375])['exit'],1)
  self.assertEqual(mesh.segment([.25,.25],[1.,1.])['exit'],F(1,3))
 def test_first_gap_is_not_reentry(self):
  points=[[0.,0.],[1.,0.],[0.,1.],[2.,0.],[3.,0.],[2.,1.]]
  mesh=MeshReference(dict(dim=2,vertices=[[bits(x) for x in p] for p in points],cells=[[0,1,2],[3,4,5]]))
  self.assertLess(mesh.segment([.125,.125],[2.25,.125])['exit'],1)
 def test_outside_start_rejected(self):
  mesh=MeshReference(dict(dim=2,vertices=[[bits(x) for x in p] for p in [[0.,0.],[1.,0.],[0.,1.]]],cells=[[0,1,2]]))
  with self.assertRaises(ValueError):mesh.segment([-.125,.125],[.25,.25])
if __name__=='__main__':unittest.main()
