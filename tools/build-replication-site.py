#!/usr/bin/env python3
"""Build the public display index from the two checked publication manifests."""

import argparse
from html import escape
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/tkcaccia/fastEmbed-extra"
CHECKER = ROOT / "benchmarks/check-publication-benchmarks.py"
CSS = Path(__file__).with_name("replication-guide.css")
DOCUMENTS = {"article": "Main article", "supplement": "Supplement"}
GROUPS = {"runbook": "Runbook", "runner": "Code", "evidence": "Evidence"}
STATUS = {
    "historical_measured": "Archived measurements",
    "historical_measured_mixed_scope": "Archived measurements · mixed scope",
    "historical_measured_redrawn": "Redrawn from archived results",
    "historical_measured_with_exclusions": "Archived measurements · exclusions",
    "input_provenance": "Input provenance",
    "protocol_reference": "Study protocol",
    "source_reference": "Source reference",
    "verified_complete_mac_series": "Verified Mac series",
    "verified_measured": "Verified measurements",
    "verified_terminal_with_capacity_and_quality_failures": "Includes failed fits",
    "verified_worked_example": "Worked example",
    "verified_measured_distinct_stage_scopes": "Measured stages differ",
    "verified_terminal_with_capacity_limits": "Includes memory limits",
    "verified_ada_rerun": "Recomputed on Ada",
    "verified_terminal_two_cohorts": "Two benchmark cohorts",
    "verified_terminal": "Verified outcomes",
    "verified_component_fixtures": "Component checks",
    "verified_measured_single_fit": "One fit per setting",
    "verified_complete_layouts": "Complete layouts",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def manifests():
    """Use the repository checker for row identity, coverage and path safety."""
    spec = spec_from_file_location("publication_checks", CHECKER)
    checks = module_from_spec(spec)
    spec.loader.exec_module(checks)
    entries = checks.check()
    rows = checks.read_rows(
        checks.INDEX,
        (*checks.IDENTITY, "display_title",
         "scope_and_remaining_gaps", "evidence_status"),
    )
    displays = {doc: [] for doc in DOCUMENTS}
    ids = set()
    for row, (key, refs) in zip(rows, entries, strict=True):
        doc, kind, number, _ = key
        anchor = f"{doc}-{kind.replace(' ', '-')}-{number.lower()}"
        valid = r"[1-9][0-9]*" if doc == "article" else r"S[1-9][0-9]*"
        if kind == "example figure" and doc == "article":
            valid = r"E[1-9][0-9]*"
        elif kind not in ("figure", "table"):
            raise ValueError(f"Invalid display kind: {key}")
        if (checks.display_key(row) != key or doc not in displays
                or not re.fullmatch(valid, number)
                or anchor in ids or not row["display_title"].strip()
                or row["evidence_status"] not in STATUS
                or not row["scope_and_remaining_gaps"].strip()):
            raise ValueError(f"Invalid publication display: {key}")
        ids.add(anchor)
        displays[doc].append((anchor, row, refs))
    if not all(displays.values()):
        raise ValueError("Both documents need indexed displays")
    return displays


def link(url, text):
    return f'<a href="{escape(url)}">{escape(text)}</a>'


def github_links(commit):
    """Require all published paths to exist at the revision in the URLs."""
    tracked = set(git("ls-tree", "-r", "-t", "--name-only", "-z", commit).split("\0"))
    for path in (CHECKER, ROOT / "benchmarks/publication-benchmarks.csv",
                 ROOT / "manuscript/jss/replication/publication-index.csv"):
        rel = path.relative_to(ROOT).as_posix()
        if rel not in tracked or git("diff", "--name-only", commit, "--", rel):
            raise ValueError(f"Commit the checked source before building: {rel}")

    def pinned(path, text):
        if path not in tracked:
            raise ValueError(f"No committed publication resource: {path}")
        kind = "tree" if (ROOT / path).is_dir() else "blob"
        return link(f"{REPO}/{kind}/{commit}/{quote(path, safe='/')}", text)
    return pinned


def references(refs, pinned):
    groups = []
    for field, group in GROUPS.items():
        paths = refs[field]
        items = []
        for path in paths:
            name = Path(path).name
            if name == "README.md" or sum(Path(p).name == name for p in paths) > 1:
                name = "/".join(Path(path).parts[-2:])
            items.append(f"<li>{pinned(path, name)}</li>")
        if not items:
            items.append("<li>No separate script</li>")
        groups.append(f"<div><dt>{group}</dt><dd><ul>{''.join(items)}</ul></dd></div>")
    return "<dl>" + "".join(groups) + "</dl>"


def display(anchor, row, refs, pinned):
    name = f"{row['kind'].capitalize()} {row['number']}"
    status = STATUS[row["evidence_status"]]
    return f"""
    <article id="{anchor}" aria-labelledby="{anchor}-heading">
      <div class="meta"><a href="#{anchor}">{name}</a>
        <span>{escape(status)}</span></div>
      <h3 id="{anchor}-heading">{escape(row['display_title'])}</h3>
      <p>{escape(row['scope_and_remaining_gaps'])}</p>
      {references(refs, pinned)}
    </article>"""


def navigation(displays):
    groups = []
    for doc, title in DOCUMENTS.items():
        links = [f'<h2>{link("#" + doc, title)}</h2>']
        for kind in ("example figure", "figure", "table"):
            anchors = [f'<a href="#{anchor}" aria-label="{title}, {kind} {row["number"]}">'
                       f'{row["number"]}</a>' for anchor, row, _ in displays[doc]
                       if row["kind"] == kind]
            if anchors:
                label = "Worked example" if kind == "example figure" else kind.capitalize() + "s"
                links.append(f'<h3>{label}</h3><div>{"".join(anchors)}</div>')
        groups.append("<section>" + "".join(links) + "</section>")
    return '<nav aria-label="Jump to a figure or table">' + "".join(groups) + "</nav>"


def build_page():
    commit = git("rev-parse", "HEAD").strip()
    pinned = github_links(commit)
    displays = manifests()
    sections = []
    for doc, title in DOCUMENTS.items():
        content = "".join(display(*entry, pinned) for entry in displays[doc])
        sections.append(f'<section id="{doc}"><h2>{title}</h2>{content}'
                        '<a class="back" href="#index">Back to index ↑</a></section>')
    replication = "manuscript/jss/replication/"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Find the code, evidence and scope of each fastEmbedR figure and table in the article and supplement.">
  <title>Reproducing fastEmbedR benchmarks · fastEmbed-extra</title>
  <link rel="stylesheet" href="guide.css">
</head>
<body>
<a class="skip" href="#index">Skip to the display index</a>
<header>
  <div class="wrap mast">
    <strong>fastEmbed<span>-extra</span></strong>
    <div>{link("https://tkcaccia.github.io/fastEmbedR/reference/", "fastEmbedR docs")}
      {link("https://tkcaccia.github.io/faissR/reference/", "faissR docs")}
      {link(REPO, "GitHub")}</div>
  </div>
  <div class="wrap intro">
    <p class="kicker">Research companion &nbsp; / &nbsp; fastEmbedR</p>
    <h1>Reproduce the benchmarks</h1>
    <p>Find the protocol, code and evidence for each figure and table.
       Read the study notes for the scope of each comparison and any exclusions.</p>
    <div class="start">
      {pinned(replication + "README.md", "CPU quick start")}
      {pinned("DATASETS.md", "Datasets")}
      {pinned(replication + "replay-map.md", "Replay guide")}
    </div>
  </div>
</header>
<main class="wrap" id="index">
  {navigation(displays)}
  <div class="entries">
    <aside aria-label="Source revision">
      Study links point to {link(REPO + "/commit/" + commit, "revision " + commit[:10])}.
      See each study for the package versions used. The index checks file locations
      without rerunning the experiments.
    </aside>
    {''.join(sections)}
  </div>
</main>
<footer class="wrap">
  <strong>Source indexes</strong>
  {pinned("benchmarks/publication-benchmarks.csv", "Benchmark map (CSV)")}
  {pinned(replication + "publication-index.csv", "Publication index (CSV)")}
  {pinned("benchmarks/numerical-validation.md", "Numerical audit")}
</footer>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="An empty or new directory for the two public files")
    dest = parser.parse_args().output
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        parser.error("Output must be an empty or new directory")
    try:
        page, css = build_page(), CSS.read_bytes()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "guide.css").write_bytes(css)
    (dest / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
