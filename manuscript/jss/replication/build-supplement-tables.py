"""Regenerate archival numerical tables without fitting any embedding."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
from unicodedata import normalize

from comparator_order import order_inputs

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "supplement-evidence"
DATA_NAMES = {"COIL20": "COIL-20", "FlowRepository": "FlowRepository"}
CPU_TABLE_HEADS = {
    "PCA": ("fastEmbedR", "irlba", "scikit-learn"),
    "t-SNE": ("fastEmbedR", "FIt-SNE", "Rtsne", "scikit-learn", "openTSNE"),
    "UMAP": (r"\shortstack{fastEmbedR\\fuzzy}", r"\shortstack{fastEmbedR\\binary}",
             "uwot", r"\shortstack{uwot\\fast SGD}", "umap (R)", "umap-learn"),
}
ROW_END = r" \\"


def value(text):
    return (text.replace("†", r"${}^{\dagger}$").replace("∗", r"${}^{\ast}$")
                .replace("KNN guard", "Recall cutoff").replace("2 h limit", "Time limit"))


def table(headers, rows):
    return "\n".join([
        r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        r"\toprule", " & ".join(headers) + ROW_END, r"\midrule",
        *(" & ".join(value(item) for item in row) + ROW_END for row in rows),
        r"\bottomrule", r"\end{tabular}",
    ])


def panel(title, content):
    return "\n".join([r"{\bfseries " + title + r"}\par\smallskip", content])


def cpu_comparison():
    record = json.loads((EVIDENCE / "s2-display.json").read_text())
    result = []
    for number, family in enumerate(("PCA", "t-SNE", "UMAP")):
        values = record[family]
        inputs = {row["dataset"]: row["cells"] for row in values["rows"]}
        rows = [[DATA_NAMES.get(name, name), *(inputs[name][key] for key in values["methods"])]
                for name in order_inputs(inputs)]
        assert len(rows) == 11 and all(len(row) == len(CPU_TABLE_HEADS[family]) + 1 for row in rows)
        result.append(panel(f"{'ABC'[number]}. {family}",
                            table(("Data set", *CPU_TABLE_HEADS[family]), rows)))
    return "\n\\par\\medskip\n".join(result)


def cuda_comparison():
    with (EVIDENCE / "s3-cases.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 44 and sum(row["status"] == "pass" for row in records) == 43
    cells = {(r["label"], r["method"]): r["table_seconds"] or "Invalid KL" for r in records}
    methods = ("fastembedr_tsne", "cuml_tsne", "fastembedr_umap", "cuml_umap")
    sizes = {}
    for record in records:
        name, count = record["label"], int(record["fitted_rows"])
        if sizes.setdefault(name, count) != count:
            raise ValueError(f"CUDA methods used different row counts for {name}")
    rows = [[key, *(cells[key, method] for method in methods)] for key in order_inputs(sizes, sizes=sizes)]
    return table(("Data set", "fastEmbedR t-SNE", "cuML t-SNE", "fastEmbedR UMAP", "cuML UMAP"), rows)


def published_scales(pdf, page):
    text = subprocess.check_output(["/usr/bin/pdftotext", "-f", str(page), "-l", str(page),
                                   "-layout", pdf, "-"], text=True)
    pattern = re.compile(r"^\s*(.*?)\s*(t-SNE|UMAP)\s+([0-9.].*)$")
    text = normalize("NFKC", text)
    phase_boundary = text.index("Host RSS high-water mark")
    sections = {"Elapsed time (s)": text[:phase_boundary],
                "Host peak RSS (GiB)": text[phase_boundary:]}
    by_method = {"t-SNE": [], "UMAP": []}
    for title, section in sections.items():
        data = ""
        parsed = {"t-SNE": [], "UMAP": []}
        for line in section.splitlines():
            match = pattern.match(line)
            if match is None:
                continue
            label, method, numbers = match.groups()
            if label:
                data = DATA_NAMES.get(label.strip(), label.strip())
            values = numbers.split()
            if len(values) == 10 and values[-1] == "*":
                values[-2] += "∗"
                values.pop()
            values = [item.replace("*", "∗") for item in values]
            assert data and len(values) == 9
            parsed[method].append([data, *values])
        assert all(len(rows) == 12 for rows in parsed.values())
        for method in by_method:
            by_method[method].append(panel(title, table(
                ("Data set", "1", "2", "4", "8", "12", "16", "24", "32", "40"),
                parsed[method])))
    return {method: "\n\\par\\medskip\n".join(plots) for method, plots in by_method.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-scale-pdf", type=Path,
                        help="Read page 11 of the full archived supplement instead.")
    args = parser.parse_args()
    parts = {"s2": cpu_comparison(), "s3": cuda_comparison()}
    source = args.legacy_scale_pdf or EVIDENCE / "ada-scaling-source-page.pdf"
    scales = published_scales(source, 11 if args.legacy_scale_pdf else 1)
    parts.update(s9=scales["t-SNE"], s10=scales["UMAP"])
    for key, content in parts.items():
        (HERE / f"supplement-{key}.tex").write_text(content + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
