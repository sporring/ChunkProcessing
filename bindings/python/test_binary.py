"""Whole-array packed masks. Test the public module and a pinned backend."""
import unittest
import numpy as np
import chunkprocessing as cp


class BinaryTests(unittest.TestCase):
    def test_roundtrip(self):
        for shape in [(1,), (2, 63), (2, 3, 64), (2, 3, 65), (1, 2, 3, 1025)]:
            data = np.resize(np.array([2, 0, 255, 1, 0], np.uint8), shape)
            expected = data != 0
            raw = data.copy()
            mask = data.view(bool)
            mask.flags.writeable = False
            owner = np.full(shape[:-1]+((shape[-1]+63)//64,), 77, np.uint64)
            packed = cp.PackedMask(owner, shape[-1])
            self.assertIs(packed.words, owner)
            self.assertIs(cp.pack_mask_into(mask, packed), packed)
            self.assertEqual(cp.packed_count(packed), expected.sum())
            for x in range(shape[-1]):
                np.testing.assert_array_equal((owner[...,x//64] >> (x%64)) & 1, expected[...,x])
            out = np.empty_like(mask)
            self.assertIs(cp.unpack_mask_into(packed, out), out)
            np.testing.assert_array_equal(out.view(np.uint8), expected.astype(np.uint8))
            np.testing.assert_array_equal(data, raw)

    def test_predicates_and_logic(self):
        lib = cp.open_backend()
        x = np.arange(330, dtype=np.uint16).reshape(2, 3, 55)
        y = x[..., ::-1].copy()
        a, b, d = (lib.PackedMask.empty(x.shape) for _ in range(3))
        out = np.empty(x.shape, bool)
        self.assertIs(lib.threshold_packed_into(x, 100, a), a)
        for op, func in zip(("eq","ne","lt","le","gt","ge"),
                            (np.equal,np.not_equal,np.less,np.less_equal,np.greater,np.greater_equal)):
            self.assertIs(lib.compare_packed_into(x, y, op, b), b)
            np.testing.assert_array_equal(lib.unpack_mask_into(b,out),func(x,y))
        for op, expected in (("and",(x>100)&(x>=y)), ("or",(x>100)|(x>=y)),
                             ("xor",(x>100)^(x>=y)), ("difference",(x>100)&(x<y))):
            self.assertIs(lib.packed_logic_into(a,b,op,d),d)
            np.testing.assert_array_equal(lib.unpack_mask_into(d,out),expected)
        self.assertIs(lib.packed_not_into(a,d),d)
        self.assertEqual(lib.packed_count(d),101)
        np.testing.assert_array_equal(lib.unpack_mask_into(d,out), x<=100)

    def test_no_drift_at_a_word_boundary(self):
        a = np.zeros((9, 9, 69), dtype=bool)
        a[2:7, 2:7, 62:67] = True
        src, out, work = (cp.PackedMask.empty(a.shape) for _ in range(3))
        cp.pack_mask_into(a, src)
        for op in ("open", "close"):
            cp.packed_zonohedral_into(src, op, 1, out, scratch=work)
            np.testing.assert_array_equal(out.words, src.words)

    def test_directional_volume(self):
        shape = (3, 3, 65)
        src, out, work = (cp.PackedMask.empty(shape) for _ in range(3))
        x = np.zeros(shape, bool)
        x[1,1,64] = True
        cp.pack_mask_into(x, src)
        out.words.fill(77)
        with self.assertRaises(ValueError):
            cp.packed_zonohedral_into(src, "dilate", 1, out, scratch=out)
        with self.assertRaises(ValueError):
            cp.packed_zonohedral_into(src, "dilate", 1, out)
        np.testing.assert_array_equal(out.words, 77)
        self.assertIs(cp.packed_zonohedral_into(src, "dilate", 1, out, scratch=work), out)
        expected = np.zeros_like(x)
        expected[:2,1:,63:] = True
        np.testing.assert_array_equal(cp.unpack_mask_into(out, np.empty_like(x)), expected)
        cp.packed_zonohedral_into(src, "open", 1, out, scratch=work)
        self.assertEqual(cp.packed_count(out), 0)
        cp.packed_zonohedral_into(src, "close", 0, out)
        np.testing.assert_array_equal(out.words, src.words)
        # Reusing the same storage must not reuse a past padding check.
        src.words[-1, -1, -1] = 2
        out.words.fill(77)
        work.words.fill(99)
        with self.assertRaises(ValueError):
            cp.packed_zonohedral_into(src, "open", 3, out, scratch=work)
        np.testing.assert_array_equal(out.words, 77)
        np.testing.assert_array_equal(work.words, 99)

    def test_invalid(self):
        a = cp.PackedMask(np.array([4],np.uint64), 2)
        out = np.zeros(2,bool)
        with self.assertRaises(ValueError):
            cp.unpack_mask_into(a,out)
        self.assertFalse(out.any())
        a.words.fill(1)
        with self.assertRaises(ValueError):
            cp.packed_not_into(a,a)
        with self.assertRaises(ValueError):
            cp.packed_not_into(a,cp.PackedMask.empty((1,2)))
        with self.assertRaises(ValueError):
            cp.pack_mask_into(out.view(np.uint8),a)
        with self.assertRaises(ValueError):
            cp.threshold_packed_into(np.ones(2,np.uint16),65536,a)
        with self.assertRaises(ValueError):
            cp.PackedMask(np.ones(4,np.uint64)[::2],65)
        with self.assertRaises(ValueError):
            cp.PackedMask(np.empty(1,np.uint64),65)
        a.words.flags.writeable=False
        with self.assertRaises(ValueError):
            cp.pack_mask_into(out,a)
        self.assertEqual(cp.packed_count(a),1)


if __name__ == "__main__":
    unittest.main()
