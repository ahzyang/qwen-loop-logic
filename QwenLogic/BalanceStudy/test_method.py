"""CPU regression tests for permutation alignment, stopping and repeated measurements."""
import unittest
import numpy as np
from gate import apply,choose,LAYERS
from audit import comparisons

class Design(unittest.TestCase):
    def test_permutation_labels(self):
        content_scores=np.array([[-1.,0.,2.,3.],[2.,-5.,0.,-1.]])
        for offset in range(4):
            order=[(i+offset)%4 for i in range(4)]
            inv=[order.index(i) for i in range(4)]
            shifted=content_scores[:,order]
            np.testing.assert_array_equal(shifted[:,inv],content_scores)
            np.testing.assert_array_equal(np.array(order)[shifted.argmax(-1)],content_scores.argmax(-1))
    def test_branch_budget(self):
        logits=np.zeros((1562,3,4))
        y=np.ones(len(logits),dtype=int)
        logits[:,2,1]=4
        logits[:1270,0,1]=6
        logits[1270:1500,1,1]=6
        choice=choose(logits,y)
        idx=apply(logits,choice['thresholds'])
        self.assertEqual(choice['exit_counts'],[1270,230,62])
        self.assertEqual(choice['layer_sum'],sum(np.array(LAYERS)[idx]))
        self.assertTrue((idx[:1270]==0).all())
        self.assertTrue((idx[1500:]==2).all())
        logits[:,2]=0
        np.testing.assert_array_equal(apply(logits,choice['thresholds']),idx)
    def test_no_forced_exit(self):
        logits=np.zeros((1562,3,4))
        logits[:,:2,1]=8
        logits[:,2,2]=6
        y=np.full(len(logits),2)
        self.assertEqual(choose(logits,y)['exit_counts'],[0,0,1562])
    def test_same_stem_is_not_three_samples(self):
        a=np.tile([True,True,False],(3,1))
        b=~a
        out=comparisons({'a':a,'b':b},[('a','b')],np.array([3,3,3]))['a-b']
        self.assertEqual(out['net'],[1,1,1])
        self.assertEqual(out['ci95'],[33.3333,33.3333])
    def test_order_average(self):
        a=np.array([[1.,.25],[.25,.75],[0.,.5]])
        b=np.full_like(a,.25)
        pair=comparisons({'a':a,'b':b},[('a','b')],np.array([0,1]))['a-b']
        self.assertEqual(pair['pp'],20.8333)
        self.assertTrue(pair['ci95'][0]<=pair['pp']<=pair['ci95'][1])

if __name__=='__main__':unittest.main()
