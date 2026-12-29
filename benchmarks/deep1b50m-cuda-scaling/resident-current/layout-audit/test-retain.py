"""Check every retained link against an exhaustive integer-distance sort."""

import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

EXE = Path(sys.argv.pop(1)).resolve()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def reference(layout, graph):
    # Binary32 coordinates are integer multiples of 2^-149, including subnormals.
    xy = [(int(math.ldexp(x, 149)), int(math.ldexp(y, 149)))
          for x, y in struct.iter_unpack("<ff", layout)]
    masks = bytearray()
    scales = bytearray()
    hits = {5: 0, 10: 0, 30: 0}
    zero = 0
    for i, ((a, b), row) in enumerate(zip(xy, struct.iter_unpack("<30I", graph)), 1):
        ordered = sorted(((x-a)**2 + (y-b)**2, j)
                         for j, (x, y) in enumerate(xy, 1) if j != i)
        ranks = {j: r for r, (_, j) in enumerate(ordered[:30])}
        mask = sum(1 << r for r, j in enumerate(row) if j in ranks)
        masks.extend(struct.pack("<I", mask))
        zero += mask == 0
        overlap = {k: sum(ranks.get(j, 30) < k for j in row[:k]) for k in hits}
        scales.append(overlap[10] + 16 * overlap[5])
        for k in hits:
            hits[k] += overlap[k]
    return dict(rows=len(xy), layout_sha256=digest(layout), graph_sha256=digest(graph),
                mask_sha256=digest(masks), scales_sha256=digest(scales),
                overlap5=hits[5], overlap10=hits[10], overlap30=hits[30], zero=zero)


class Retention(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.layout = Path(tmp.name) / "layout.f32"
        self.graph = Path(tmp.name) / "graph.u32"
        self.rng = random.Random(8675)

    def run_command(self, layout, graph, workers):
        self.layout.write_bytes(layout)
        self.graph.write_bytes(graph)
        return subprocess.run([EXE, self.layout, self.graph, str(workers)],
                              capture_output=True, timeout=30)

    def encode(self, points):
        xy = b"".join(struct.pack("<ff", *p) for p in points)
        ids = list(range(1, len(points)+1))
        rows = (self.rng.sample(ids[:i] + ids[i+1:], 30) for i in range(len(ids)))
        return xy, b"".join(struct.pack("<30I", *r) for r in rows)

    def compare(self, points):
        layout, graph = self.encode(points)
        expected = reference(layout, graph)
        for workers in (1, 8):
            with self.subTest(rows=len(points), workers=workers):
                proc = self.run_command(layout, graph, workers)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                got = json.loads(proc.stdout)
                self.assertEqual({k: got[k] for k in expected}, expected)

    def test_splits(self):
        for n in (31, 32, 63, 64, 65, 127, 128, 129, 513):
            self.compare([(self.rng.uniform(-10, 10), self.rng.gauss(0, 0.2))
                          for _ in range(n)])

    def test_ties_and_extremes(self):
        self.compare([(0, 0)] * 131)
        self.compare([(i % 5, i % 9) for i in range(261)])
        values = [0, 2.0**-149, -(2.0**-126), 1, -(2.0**100), (2-2.0**-23)*2**127]
        self.compare([(x, y) for x in values for y in values] * 3)
        # The y component distinguishes candidates tied in binary64 arithmetic.
        self.compare([(0, 0)] + [(1, i * 2.0**-90) for i in reversed(range(89))])

    def test_reject_invalid_inputs(self):
        xy, ids = self.encode([(i, -i) for i in range(50)])
        for bad in (ids[:-1], ids+b"\x00", ids[4:8]+ids[4:], struct.pack("<I", 0)+ids[4:],
                    struct.pack("<I", 1)+ids[4:], struct.pack("<I", 51)+ids[4:]):
            self.assertNotEqual(self.run_command(xy, bad, 1).returncode, 0)
        for bad in (xy[:-1], xy[:-8], struct.pack("<f", math.nan)+xy[4:],
                    xy[:-4]+struct.pack("<f", math.inf)):
            self.assertNotEqual(self.run_command(bad, ids, 1).returncode, 0)
        for workers in (0, 9, "1x"):
            self.assertNotEqual(self.run_command(xy, ids, workers).returncode, 0)


if __name__ == "__main__":
    unittest.main()
