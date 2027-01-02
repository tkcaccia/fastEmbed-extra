#!/usr/bin/env python3
"""Check the local benchmark map for every numbered publication display."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent.parent
MAPPING = ROOT / "benchmarks/publication-benchmarks.csv"
INDEX = ROOT / "manuscript/jss/replication/publication-index.csv"
IDENTITY = ("document", "kind", "number", "label")
LOCATORS = ("runbook", "runner", "evidence")
DOCUMENTARY = {"input_provenance", "source_reference", "protocol_reference"}
COMPILED_AUX = {
    "article": "fastEmbedR_JSS.aux",
    "supplement": "fastEmbedR_JSS_supplement.aux",
}
LABEL = re.compile(r"^\\newlabel\{((fig|tab):[^}]+)\}\{\{([SE]?\d+)\}\{")
CONTENTS = re.compile(
    r"^\\@writefile\{lo[fte]\}\{\\contentsline\s*\{(figure|table|examplefigure)\}"
    r"\{\\numberline\s*\{([SE]?\d+)\}"
)


def read_rows(path, fields, *, exact=False):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if not set(fields) <= set(columns) or (exact and columns != fields):
            raise ValueError(f"{path.relative_to(ROOT)} has unexpected columns")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path.relative_to(ROOT)} has malformed rows")
    return rows


def display_key(row):
    return tuple(row[key] for key in IDENTITY)


def display_name(key):
    document, kind, number, label = key
    return f"{document} {kind} {number} ({label})"


def literal_path(locator):
    if (any(char in locator for char in "*?[]{}:#\\")
            or any(part in ("", ".", "..") for part in locator.split("/"))
            or any(ord(char) < 32 for char in locator)):
        raise ValueError(f"expected a literal repository-relative path, got {locator!r}")
    path = ROOT / locator
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"missing or unreadable path {locator!r}") from error
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"path escapes the repository: {locator!r}")
    if not (resolved.is_file() or resolved.is_dir()):
        raise ValueError(f"expected a file or directory: {locator!r}")
    return locator


def compiled_displays(build_dir):
    """Read numbered floats and their independent labels from the JSS build."""
    displays = Counter()
    for document, name in COMPILED_AUX.items():
        captions, labels = Counter(), Counter()
        with (build_dir / name).open(encoding="utf-8") as handle:
            for line in handle:
                if match := CONTENTS.match(line):
                    kind, number = match.groups()
                    if kind == "examplefigure":
                        kind = "example figure"
                    captions[kind, number] += 1
                if match := LABEL.match(line):
                    label, prefix, number = match.groups()
                    kind = "figure" if prefix == "fig" else "table"
                    if number.startswith("E") and prefix == "fig":
                        kind = "example figure"
                    labels[kind, number] += 1
                    displays[document, kind, number, label] += 1
        if not captions or labels != captions or any(count != 1 for count in captions.values()):
            raise ValueError(f"{name}: numbered captions and unique fig:/tab: labels differ")
    return displays


def check(build_dir=None):
    publication = read_rows(INDEX, (*IDENTITY, "evidence_status"))
    mapping = read_rows(MAPPING, (*IDENTITY, *LOCATORS), exact=True)
    expected = Counter(map(display_key, publication))
    observed = Counter(map(display_key, mapping))
    errors = []
    if not publication or any(count != 1 for count in expected.values()):
        errors.append("publication index must identify distinct displays")
    if build_dir is not None:
        computed = compiled_displays(build_dir)
        if list(computed) != list(expected):
            errors.append("publication order differs from compiled displays")
        for key in computed.keys() - expected.keys():
            errors.append(f"compiled display missing from index: {display_name(key)}")
        for key in expected.keys() - computed.keys():
            errors.append(f"indexed display missing from the compiled PDFs: {display_name(key)}")
    if list(map(display_key, publication)) != list(map(display_key, mapping)):
        errors.append("display mapping differs from publication order")
    for key in expected.keys() - observed.keys():
        errors.append(f"missing display mapping: {display_name(key)}")
    for key in observed.keys() - expected.keys():
        errors.append(f"unexpected display mapping: {display_name(key)}")
    for key, count in observed.items():
        if count != 1:
            errors.append(f"duplicate display mapping: {display_name(key)}")

    statuses = {display_key(row): row["evidence_status"] for row in publication}
    locators = {}
    for row in mapping:
        key = display_key(row)
        designation = display_name(key)
        status = statuses.get(key)
        if status == "":
            errors.append(f"{designation}: missing publication evidence status")
        empirical = status is not None and status not in DOCUMENTARY
        references = {}
        for field in LOCATORS:
            text = row[field].strip()
            references[field] = []
            if not text:
                if field == "runbook" or empirical:
                    errors.append(f"{designation}: missing {field}")
                continue
            for candidate in text.split("|"):
                try:
                    references[field].append(literal_path(candidate.strip()))
                except ValueError as error:
                    errors.append(f"{designation}, {field}: {error}")
        locators[key] = references
    if errors:
        raise ValueError("\n".join(sorted(errors)))
    return [(display_key(row), locators[display_key(row)]) for row in publication]


def show_links(rows):
    def links(paths):
        return ", ".join(f"[`{path}`]({quote(path, safe='/')})" for path in paths) or "—"

    print("| Display | Runbook | Runner | Evidence |")
    print("| --- | --- | --- | --- |")
    for key, references in rows:
        cells = [display_name(key), *(links(references[field]) for field in LOCATORS)]
        print("| " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links", action="store_true", help="Print repository-relative Markdown links.")
    parser.add_argument("--build-dir", type=Path,
                        help="Verify the index against both compiled JSS auxiliary files.")
    args = parser.parse_args()
    try:
        rows = check(args.build_dir)
    except (OSError, ValueError) as error:
        print(f"Publication benchmark link check failed.\n{error}", file=sys.stderr)
        return 1

    source = " in the compiled JSS files" if args.build_dir else ""
    print(f"Verified local paths for {len(rows)} publication displays{source}. "
          "Consult case receipts for execution status.")
    if args.links:
        print()
        show_links(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
