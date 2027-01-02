"""CPU fixture for the optional Deep1B duplicate audit."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def main():
    exe = Path(sys.argv[1]).resolve(strict=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        x = np.zeros((71, 96), dtype="<f4")
        x[1, 0] = -0.0
        x[33:, 6] = np.arange(1, 39)
        x[33] = x[34]
        x[40, 6] = np.nextafter(x[41, 6], np.float32(0))
        src = root / "input.f32"
        x.tofile(src)
        d = np.linalg.norm(x[:, None, :].astype(np.float64) - x[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        a = np.argsort(d, axis=1, kind="stable")[:, :30]
        b = a.copy()
        a[33, 0], b[34, 0] = 60, 61
        b[0, 0] = 32  # Another valid neighbor among 32 exact matches.
        a[32, 29] = 60

        def graph(name, ids):
            destination = root / name
            destination.mkdir(exist_ok=True)
            dist = np.take_along_axis(d, ids, axis=1)
            order = np.argsort(dist, axis=1, kind="stable")
            idx = np.take_along_axis(ids, order, axis=1) + 1
            idx.astype("<u4").tofile(destination / "knn.indices.u32")
            values = np.take_along_axis(dist, order, axis=1)
            values.astype("<f4").tofile(destination / "knn.distances.f32")
            return destination

        def run(error=None):
            p = subprocess.run([exe, src, root / "a", root / "b"],
                               capture_output=True, text=True)
            if error:
                if not p.returncode or error not in p.stderr or p.stdout:
                    raise AssertionError((error, p))
                return
            p.check_returncode()
            return json.loads(p.stdout)

        graph("a", a)
        candidate = graph("b", b)
        report = run()
        assert report["rows_with_duplicates"] == 35
        assert report["duplicate_groups"] == 2
        assert report["expected_links"] == 992
        assert report["control"]["missing_links"] == 2
        assert report["candidate"]["missing_links"] == 1
        assert report["more_than_k_duplicates"] == 33
        assert report["rows_gained"] == 2 and report["rows_lost"] == 1
        header = np.array(x.shape, "<u4").tobytes()
        src.write_bytes(header + x.tobytes())
        assert run() == report
        path = candidate / "knn.distances.f32"
        with path.open("r+b") as stream:
            stream.write(np.float32(1).tobytes())
        run("Incorrect zero-distance label")
        b[1, 0] = b[1, 3]
        graph("b", b)
        run("Repeated zero-distance ID")
        b[1, 0] = 1
        graph("b", b)
        run("Invalid or self ID")
        graph("b", a)
        path.write_bytes(path.read_bytes()[:-1])
        run("Truncated input")
        src.write_bytes(bytes(8) + x.tobytes())
        run("Invalid fbin header")
        print("PASS duplicate membership, ties, signed zeros and input validation")


if __name__ == "__main__":
    main()
