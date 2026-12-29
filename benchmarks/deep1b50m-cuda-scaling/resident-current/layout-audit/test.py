"""Compare the standalone C++ scorer with exhaustive integer arithmetic."""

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


def xy_bytes(points):
    return b"".join(struct.pack("<ff", x, y) for x, y in points)


def id_bytes(ids):
    return b"".join(struct.pack("<i", i) for i in ids)


def units(x):
    return int(math.ldexp(x, 149))


def exact(points, query):
    """Squared distances in units of 2^-298, ordered by distance and ID."""
    a, b = points[query - 1]
    return sorted(
        ((x - a) ** 2 + (y - b) ** 2, i)
        for i, (x, y) in enumerate(points, 1)
        if i != query
    )


class LayoutAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.layout = root / "coordinates.f32"
        self.panel = root / "queries.i32"
        self.output = root / "neighbors.i32"

    def invoke(self, rows=None):
        args = [EXE, self.layout, self.panel, self.output]
        if rows is not None:
            args.append(str(rows))
        return subprocess.run(args, capture_output=True, timeout=60)

    def compare(self, points, queries, sample=None):
        raw = xy_bytes(points)
        panel = id_bytes(queries)
        self.layout.write_bytes(raw)
        self.panel.write_bytes(panel)
        result = self.invoke(len(points))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        output = self.output.read_bytes()
        self.assertEqual(len(output), len(queries) * 120)
        self.assertEqual(report["rows"], len(points))
        self.assertEqual(report["queries"], len(queries))
        self.assertEqual(report["k"], 30)
        self.assertEqual(report["index_base"], 1)
        for label, data in (("layout", raw), ("queries", panel),
                            ("neighbors", output)):
            self.assertEqual(report[label + "_sha256"],
                             hashlib.sha256(data).hexdigest())

        coords = [(units(x), units(y)) for x, y in struct.iter_unpack("<ff", raw)]
        ties = aliases = 0
        for i in range(len(queries)) if sample is None else sample:
            ordered = exact(coords, queries[i])
            ties += len(ordered) > 30 and ordered[29][0] == ordered[30][0]
            aliases += ordered[0][0] == 0
            reference = id_bytes(j for _, j in ordered[:30])
            self.assertEqual(output[120 * i:120 * (i + 1)], reference)
        if sample is None:
            self.assertEqual(report["cutoff_ties"], ties)
            self.assertEqual(report["queries_with_zero_distance"], aliases)
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertEqual(self.output.read_bytes(), output)
        return report

    def test_minimum_layout(self):
        self.compare([(i, -i) for i in range(31)], [31, 2, 1])

    def test_mixed_density(self):
        rng = random.Random(42)
        points = [(rng.uniform(-.001, .001), rng.uniform(-.001, .001))
                  for _ in range(780)]
        points.extend([(1., 0.), (1.001, 1.)])
        report = self.compare(points, [781, 780, 5, 2, 1, 56, 602, 782])
        self.assertEqual(report["queries_per_pass"], [8, 2, 2])

    def test_coincident(self):
        report = self.compare([(0., -0.)] * 43, [37, 43, 1, 22, 3])
        self.assertEqual(report["cutoff_ties"], 5)

    def test_ties_by_id(self):
        self.compare([(i % 11, i // 11) for i in range(121)], [1, 61, 121, 25])

    def test_tiny_coordinates(self):
        h = 2. ** -149
        self.compare([(0., 0.)] * 30 + [(h, h), (h, 0.)], [31, 32])

    def test_rounding_and_extremes(self):
        # The smaller ID is farther away, though both squared distances
        # round to 1 in binary64. Exact distance must win over ID order.
        h = 2. ** -149
        largest = float.fromhex("0x1.fffffep+127")
        points = [(0., h * i) for i in range(30)]
        points.extend([(1., h), (1., 0.), (largest, -largest), (-largest, largest)])
        report = self.compare(points, [1, 31, 32, 33, 34])
        self.assertGreater(report["exact_fallbacks"], 0)

    def test_multiple_blocks(self):
        # Include queries on both sides of a scan-block boundary.
        points = [(i % 512, i // 512) for i in range(262147)]
        self.compare(points, [262145, 1, 262144, 262147])

    def test_panel_limit(self):
        n = 16384
        points = [(i % 128, i // 128) for i in range(n)]
        # Check all output bytes by digest and independently sort selected
        # rows, keeping this capacity test short on a single CPU.
        self.compare(points, list(range(n, 0, -1)),
                     sample=[0, 1, 125, 2048, 4985, 8191, 8192, n - 2, n - 1])

    def test_invalid_inputs(self):
        raw = xy_bytes([(i, i) for i in range(34)])
        first = id_bytes([1])
        cases = [(raw, id_bytes(ids), 34)
                 for ids in ([], [0], [35], [1, 1], [-1])]
        cases.extend([
            (raw, b"123", 34), (raw + b"0", first, 34),
            (raw, first, 35), (raw[:8 * 30], first, 30),
            (xy_bytes([(i, 0) for i in range(16385)]),
             id_bytes(range(1, 16386)), 16385),
        ])
        for y in (math.inf, -math.inf, math.nan):
            cases.append((raw[:-8] + xy_bytes([(0., y)]), first, 34))
        for data, queries, rows in cases:
            self.layout.write_bytes(data)
            self.panel.write_bytes(queries)
            self.assertNotEqual(self.invoke(rows).returncode, 0)
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
