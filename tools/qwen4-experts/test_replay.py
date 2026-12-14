import contextlib
import io
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from replay import ORDER, hot, records, replay


class ReplayTest(unittest.TestCase):
    def test_route_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"trace"
            p.write_bytes(struct.pack("<II", 0x8000000d, 8) + bytes(8192) +
                          struct.pack("<II", 40, 1) + bytes(range(8)))
            tap, route = records(p)
            self.assertEqual(tap[0], 13)
            self.assertEqual(route[0], 40)
            self.assertEqual(route[2].tolist(), [list(range(8))])
            p.write_bytes(struct.pack("<II", 12, 1) + bytes(8))
            with self.assertRaises(ValueError):
                list(records(p))

    def test_admit_without_duplicate_transfers(self):
        # Start with 0..127. One shared miss in both passes and one second-pass-only miss.
        prior = np.full((40, 256), 1/256, dtype=np.float32)
        ids = {l: np.arange(8, dtype=np.uint8)[None, :] for l in ORDER}
        ids[12][0, 0] = 200
        ids[40][0, :2] = [200, 201]
        buf = io.BytesIO()
        with contextlib.redirect_stdout(io.StringIO()):
            replay([{"ids": ids}]*2, prior, {}, 128, buf)
        masks = np.unpackbits(np.frombuffer(buf.getvalue(), "u1"), bitorder="little").reshape(2, 3, 40, 256)
        np.testing.assert_array_equal(masks[0, 0], hot(prior, 128))
        self.assertEqual(masks[0, 1].sum(), 2)
        self.assertEqual(masks[0, 1, 12, 200:202].sum(), 2)
        np.testing.assert_array_equal(masks[0, 2], masks[1, 0])
        self.assertEqual(masks[1, 1].sum(), 0)
        self.assertTrue((masks[:, 2].sum(axis=2) == 128).all())


if __name__ == "__main__":
    unittest.main()
