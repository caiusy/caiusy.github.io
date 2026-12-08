import unittest
import numpy as np
import torch
from experiment import calc,decode
class Checks(unittest.TestCase):
    def test_two_images_perfect(self):
        def t(s):return ([s],np.ones((10,1),bool),np.zeros((10,1),bool),1)
        self.assertAlmostEqual(calc({1:t(.9),2:t(.8)},[1,2]),100.)
    def test_missed_gt(self):
        a=([.9],np.ones((10,1),bool),np.zeros((10,1),bool),1)
        b=([],np.zeros((10,0),bool),np.zeros((10,0),bool),1)
        self.assertAlmostEqual(calc({1:a,2:b},[1,2]),100*51/101)
    def test_letterbox_undo_and_nms(self):
        p=torch.zeros((84,2));p[:4,:]=torch.tensor([[9.,9.],[13.,13.],[8.,8.],[12.,12.]])
        p[4,:]=torch.tensor([.9,.8])
        y=decode(p,(2.,2.,1,1,20,20),2)
        self.assertEqual(len(y),1);self.assertEqual(y[0]['bbox'],[2,3,4,6]);self.assertEqual(y[0]['image_id'],2)
if __name__=='__main__':unittest.main()
