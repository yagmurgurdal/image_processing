import unittest
import numpy as np
from codec import dct,idct,encode,decode,metrics

class CodecTests(unittest.TestCase):
    def test_dct_inverse(self):
        a=np.arange(64).reshape(8,8)
        np.testing.assert_allclose(idct(dct(a)),a,atol=1e-10)
    def test_constant(self):
        a=np.full((8,8),128,dtype=np.uint8)
        np.testing.assert_array_equal(decode(encode(a)),a)
    def test_dimensions_and_modes(self):
        rng=np.random.default_rng(1)
        for shape in [(9,13),(9,13,3),(1,1)]:
            a=rng.integers(0,256,shape,dtype=np.uint8)
            for mode in (True,False):
                data=encode(a,90,mode)
                b=decode(data)
                self.assertEqual(a.shape,b.shape)
                self.assertEqual(b.dtype,np.uint8)
                self.assertGreater(metrics(a,b,len(data))["PSNR_dB"],15)
    def test_corruption(self):
        data=encode(np.zeros((8,8),dtype=np.uint8))
        for bad in (data[:-1],b"",data+b"x"):
            with self.assertRaises(ValueError): decode(bad)
if __name__=="__main__": unittest.main()
