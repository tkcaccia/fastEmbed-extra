#!/usr/bin/env python3
"""Verify CPU UMAP edge arithmetic on sparse, wide virtual layouts.

Run: python3 -IB check_umap.py /path/to/fastEmbedR [--extra]
Requires Python 3.9+, a 64-bit POSIX host with anonymous mmap, and a C++17
compiler. Set CXX to a compiler executable if needed. No installed package,
dataset, accelerator or third-party modules are needed. Point TMPDIR at a
private, executable location. The largest default case reserves about 112
GiB of virtual address space, or 193 GiB with --extra. Only selected pages
are made accessible. A virtual-memory limit can prevent this reservation.

These are CPU component tests, not a complete graph, layout or UMAP fit.
The harness recompiles the selected implementation bodies without changing
them, rather than probing private symbols in a particular package binary.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
ORDINAL = (1 << 32) + 17
SOURCES = {
    "fast_knn_umap.cpp": (
        "umap_pow", "mix_seed", "deterministic_vertex", "clean_splitmix64",
        "clean_umap_rng_key", "fastembedr_umap_pow", "fastembedr_umap_negative_vertex",
    ),
    "massive_matrix.cpp": (
        "massive_umap_l2_coefficient", "massive_umap_attract", "massive_umap_repulse",
    ),
}

# Compile separately from the driver. A changed signature must fail to link.
HEADERS = """\
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include "umap_optimizer_common.h"
"""
DRIVER = HEADERS + r"""
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>

using U = std::uint64_t;
using V = std::array<float, 3>;
static_assert(sizeof(std::size_t) == 8 && sizeof(float) == 4 && sizeof(double) == 8);
void massive_umap_attract(float*, U, U, int, double, double, double);
void massive_umap_repulse(float*, U, U, int, double, double, double, double);

struct Layout {
    const U page, length;
    const int dim;
    float* data;
    std::set<U> touched;
    Layout(U n, int d, U p)
        : page(p), length((n*d*sizeof(float) + p-1)/p*p), dim(d) {
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
        flags |= MAP_NORESERVE;
#endif
        void* mem = mmap(nullptr, length, PROT_NONE, flags, -1, 0);
        if (mem == MAP_FAILED) throw std::runtime_error("virtual address reservation failed");
        data = static_cast<float*>(mem);
    }
    Layout(const Layout&) = delete;
    ~Layout() { munmap(data, length); }
    void put(U i, const V& values) {
        const U first = i*dim*sizeof(float), end = first + dim*sizeof(float);
        if (end > length) throw std::runtime_error("row outside layout");
        for (U p = first/page; p <= (end-1)/page; ++p) {
            if (touched.insert(p).second &&
                mprotect(reinterpret_cast<char*>(data)+p*page, page, PROT_READ|PROT_WRITE))
                throw std::runtime_error("cannot make selected page writable");
        }
        std::copy_n(values.begin(), dim, data+i*dim);
    }
    bool equal(U i, const V& values) const {
        return std::equal(values.begin(), values.begin()+dim, data+i*dim);
    }
    void print(U i) const {
        for (int a = 0; a < dim; ++a) std::cout << ' ' << data[i*dim+a];
    }
};

int main() try {
    U n, edge, expected;
    int dim, seed;
    if (!(std::cin >> n >> dim >> seed >> edge >> expected) || (dim!=2 && dim!=3)
        || n < 10000000000ULL || n > (1ULL<<34)+17)
        throw std::runtime_error("invalid fixture");
    const U head = n-4096, tail = n-8192;
    const U neg = fastembedr_umap_negative_vertex(n, seed, 1, edge, 0);
    if (neg != expected || neg <= UINT32_MAX || neg >= n-1 ||
        neg == fastembedr_umap_negative_vertex(n, seed, 1, edge & UINT32_MAX, 0))
        throw std::runtime_error("incorrect wide negative sample or truncated edge");
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("unknown page size");
    Layout layout(n, dim, static_cast<U>(page));
    const V mark{16, -8, 4}, sampled{0.125f, -1, 0.5f};
    std::set<U> guards;
    for (const auto row : {head, tail, neg}) {
        guards.insert(row & UINT32_MAX);
        guards.insert(row-1);
        guards.insert(row+1);
    }
    if (guards.size()!=9 || guards.count(head) || guards.count(tail) || guards.count(neg))
        throw std::runtime_error("non-distinct guards");
    for (auto row : guards) layout.put(row, mark);
    layout.put(head, {-1, 0.25f, 2});
    layout.put(tail, {1, 1.5f, 1.25f});
    layout.put(neg, sampled);
    auto check = [&] {
        if (!layout.equal(neg, sampled)) throw std::runtime_error("sampled vertex changed");
        for (auto row : guards)
            if (!layout.equal(row, mark)) throw std::runtime_error("guard changed");
    };
    massive_umap_attract(layout.data, head, tail, dim, 1, 1, 0.75);
    check();
    std::cout << std::setprecision(17) << neg << ' ' << layout.length << ' '
              << layout.page*layout.touched.size() << ' ' << guards.size();
    layout.print(head);
    layout.print(tail);
    massive_umap_repulse(layout.data, head, neg, dim, 1, 1, 1, 0.75);
    check();
    layout.print(head);
    layout.print(tail);
    std::cout << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build(src, tmp):
    harness = tmp / "driver.cpp"
    harness.write_text(DRIVER, encoding="utf-8")
    parts, hashes = [HEADERS], {}
    for filename, names in SOURCES.items():
        raw = (src / filename).read_bytes()
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        for name in names:
            # These standalone functions have column-zero signatures and
            # closing braces. Reject missing, overloaded or reformatted code.
            pattern = rf"^(?:double|int|void|std::uint(?:32|64)_t) {name}\([^;{{]*\{{.*?^\}}"
            hits = re.findall(pattern, text, re.MULTILINE | re.DOTALL)
            require(len(hits) == 1, f"expected one definition of {name} in {filename}")
            parts.append(hits[0])
    header = "umap_optimizer_common.h"
    hashes[header] = hashlib.sha256((src / header).read_bytes()).hexdigest()
    translation = tmp / "implementation.cpp"
    translation.write_text("\n".join(parts) + "\n", encoding="utf-8")
    executable = tmp / "probe"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    "-I", str(src), str(translation), str(harness), "-o", str(executable)],
                   cwd=tmp, check=True, timeout=40)
    return executable, hashes


def negative_oracle(rows, seed, edge):
    # Epoch 1, sample 0 and zero vertex keys in the wide CPU stream.
    x = (seed ^ (2 * 0x9E3779B97F4A7C15) ^ 0xBF58476D1CE4E5B9
         ^ 0x94D049BB133111EB ^ ((edge + 1) * 0x2545F4914F6CDD1D)
         ^ 0x369DEA0F31A53F85) & MASK64
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) % rows


def gradient(origin, target, repulsive):
    # Specialize the CPU exponent interpolation to a=b=gamma=1, alpha=3/4.
    diff = [a - b for a, b in zip(origin, target)]
    distance = sum(v * v for v in diff)
    power = distance * struct.unpack("=d", struct.pack("=Q", 1072632447 << 32))[0]
    coeff = (2 / ((0.001 + distance) * (1 + power)) if repulsive
             else -2 * power / (distance * (1 + power)))
    limit = 4 / math.sqrt(distance)
    return [0.75 * max(-limit, min(limit, coeff)) * v for v in diff]


def f32(x):
    return struct.unpack("=f", struct.pack("=f", x))[0]


def run_case(executable, n, d):
    head, tail = n - 4096, n - 8192
    seed, neg = next((s, i) for s in range(128)
                     if MASK32 < (i := negative_oracle(n, s, ORDINAL)) < n-1
                     and i not in (head, tail)
                     and i != negative_oracle(n, s, ORDINAL & MASK32))
    run = subprocess.run([str(executable)], cwd=executable.parent,
                         input=f"{n} {d} {seed} {ORDINAL} {neg}\n",
                         text=True, stdout=subprocess.PIPE, check=True, timeout=5)
    fields = run.stdout.split()
    require(len(fields) == 4 + 4*d, "unexpected probe output")
    selected, reserved, touched, guards = map(int, fields[:4])
    require(selected == neg and guards == 9 and 0 < touched < reserved
            and reserved >= 4 * n * d, "unexpected index, guard or address-space count")
    ah, at, rh, rt = [list(map(float, fields[i:i+d])) for i in range(4, len(fields), d)]
    x, y, z = (-1, 0.25, 2)[:d], (1, 1.5, 1.25)[:d], (0.125, -1, 0.5)[:d]
    step = gradient(x, y, False)
    require(ah == [f32(p + g) for p, g in zip(x, step)], "head attraction")
    require(at == [f32(p - g) for p, g in zip(y, step)], "tail attraction")
    require(rt == at, "repulsion altered the positive neighbor")
    expected = [f32(p + g) for p, g in zip(ah, gradient(ah, z, True))]
    # The implementation subtracts float coordinates before double promotion.
    require(all(abs(p - q) <= 2e-7 for p, q in zip(rh, expected)), "repulsion")
    return dict(logical_rows=n, dimensions=d, head_zero_based=head,
                tail_zero_based=tail, negative_zero_based=selected, seed=seed,
                edge_ordinal=ORDINAL, coordinate_virtual_bytes=reserved,
                coordinate_touched_page_bytes=touched, head_after_attraction=ah,
                tail_after_attraction=at, head_after_repulsion=rh,
                expected_head_after_repulsion=expected, guard_rows_intact=guards, passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="trusted fastEmbedR source root")
    parser.add_argument("--extra", action="store_true", help="also test 2^34 + 17 rows")
    args = parser.parse_args()
    sizes = [10_000_000_000, 10_000_032_768]
    if args.extra:
        sizes.append((1 << 34) + 17)
    with tempfile.TemporaryDirectory(prefix="umap-wide-") as tmp:
        probe, hashes = build(args.package.resolve() / "src", Path(tmp).resolve())
        cases = [run_case(probe, n, d) for n in sizes for d in (2, 3)]
    print(json.dumps({"source_sha256": hashes, "cases": cases}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
