import unittest
import numpy as np
from detector import as_text, prepare, decode
from segments import read, POINTS, PATTERNS, classify


class TestMeter(unittest.TestCase):
    def test_letterbox(self):
        frame = np.full((720, 1280, 3), (0, 0, 255), np.uint8)
        x, transform = prepare(frame)
        self.assertEqual(x.shape, (1, 3, 640, 640))
        self.assertEqual(transform, (0, 140, 0.5, 0.5))
        np.testing.assert_allclose(x[0, :, 250, 250], [1, 0, 0])
        np.testing.assert_allclose(x[0, :, 0, 0], 114 / 255)

    def test_decode(self):
        # 3 identical boxes, two same-class duplicates and one other class.
        frame = np.zeros((720, 1280, 3), np.uint8)
        _, tx = prepare(frame)
        raw = np.zeros((1, 19, 8400), np.float32)
        raw[0, :4, :3] = np.array([204, 244, 65, 114])[:, None] / 640
        raw[0, 12, :2] = [0.92, 0.75]
        raw[0, 14, 2] = 0.8
        found = decode(raw, tx, frame.shape)
        self.assertEqual(len(found), 2)
        self.assertEqual(set(as_text(found)), set("8."))
        np.testing.assert_allclose(found[0][2], [343, 94, 473, 322], atol=0.01)
        self.assertEqual(decode(raw * 0, tx, frame.shape), [])

    def test_fixed_slots(self):
        grid = np.array([POINTS * 100 + [60 + 100 * i, 70] for i in range(3)])
        for bits, char in PATTERNS.items():
            frame = np.zeros((140, 330, 3), np.uint8)
            for (x, y), on in zip(np.rint(grid[2]).astype(int), bits):
                if on == "1":
                    frame[y - 7 : y + 8, x - 7 : x + 8, 1] = 255
            self.assertEqual(read(frame, grid, 100), char.strip())
        self.assertEqual(classify("8.8.8."), "ALL_ON")
        self.assertEqual(classify("3..1"), "INVALID")
        self.assertEqual(classify("-0.9"), "VALUE")
        self.assertEqual(classify(""), "INVALID")
        self.assertEqual(classify("2?"), "INVALID")


if __name__ == "__main__":
    unittest.main()
