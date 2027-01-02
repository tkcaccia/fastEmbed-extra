#!/usr/bin/env python3
"""Offline checks for the published display index. No benchmark is run."""

from collections import Counter
import csv
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).with_name("build-replication-site.py").resolve()


class Site(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.hrefs = []
        self.files = {}
        self.display = None

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if tag in ("script", "iframe", "object", "embed", "form") or "src" in props:
            raise ValueError(f"Unexpected active or embedded content: {tag}")
        if "id" in props:
            self.ids.append(props["id"])
        if tag == "article":
            self.display = props["id"]
            self.files[self.display] = []
        if tag == "a":
            url = props["href"]
            self.hrefs.append(url)
            if self.display and not url.startswith("#"):
                self.files[self.display].append(url)

    def handle_endtag(self, tag):
        if tag == "article":
            self.display = None


class GuideTest(unittest.TestCase):
    def test_all_publication_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            command = [sys.executable, "-B", BUILDER, "--output", out]
            subprocess.run(command, cwd=tmp, check=True)
            self.assertEqual({p.name for p in out.iterdir()}, {"index.html", "guide.css"})
            page = (out / "index.html").read_text(encoding="utf-8")
            self.assertIn('href="guide.css"', page)
            self.assertNotIn(str(ROOT), page)
            probe = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
            self.assertNotEqual(probe.returncode, 0)
            self.assertIn("empty or new", probe.stderr)
            self.assertEqual(page, (out / "index.html").read_text(encoding="utf-8"))

        site = Site()
        site.feed(page)
        site.close()
        self.assertEqual(len(site.ids), len(set(site.ids)))
        for href in site.hrefs:
            if href.startswith("#"):
                self.assertIn(href[1:], site.ids)
            else:
                self.assertTrue(href.startswith("https://"), href)
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        expected = {}
        with (ROOT / "benchmarks/publication-benchmarks.csv").open(
                newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                kind = row["kind"].replace(" ", "-")
                key = f'{row["document"]}-{kind}-{row["number"].lower()}'
                self.assertIn("#" + key, site.hrefs)
                expected[key] = []
                for column in ("runbook", "runner", "evidence"):
                    for path in map(str.strip, row[column].split("|")):
                        if path:
                            kind = "tree" if (ROOT / path).is_dir() else "blob"
                            expected[key].append(
                                f"https://github.com/tkcaccia/fastEmbed-extra/"
                                f"{kind}/{sha}/{quote(path, safe='/')}")
        self.assertEqual(site.files, expected)
        self.assertTrue(all(Counter(site.hrefs)["#" + k] >= 2 for k in expected))


if __name__ == "__main__":
    unittest.main()
