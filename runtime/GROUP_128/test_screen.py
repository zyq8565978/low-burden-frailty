"""Only invented inputs. No clinical data or GPU."""
import unittest
from vault import Fault
class InputDecision(unittest.TestCase):
    def test_use_both_fixed_inputs_and_preserve_order(self):
        from screen12 import route,classes
        self.assertEqual(classes(["b","a","b","b","a","b"]),[0,1,0,0,1,0])
        self.assertEqual(route([0]*32,16),[])
        self.assertEqual(route([0,1,1,1,1,1,1,1],4),[0])
        self.assertEqual(route([0,0,0,0,0,0,1,0],4),[2])
        self.assertEqual(route([0,0,1,2,0,0,1,2],4),[2,3])
        self.assertEqual(route([0,1,1,0],2),[0,1])
        self.assertEqual(route([0,0],1),[])
        self.assertEqual(route([0,1],1),[0])
        self.assertEqual(route([0,1,0,1],2),[1])
    def test_fail_closed_on_bad_metadata(self):
        from screen12 import route
        for bad in ([],[1,1,1,1],[0,2,1,0],[0,0,True,0],[-1,0,0,0],[0,0,0]):
            with self.assertRaises(Fault):route(bad,2)
