"""Stage a local Ada comparator recipe with a same-call audit of the retina HNSW graph."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
from shutil import copy2, copytree
from tempfile import TemporaryDirectory


PILOT = (0, 2, 5, 6, 10, 142, 145, 146)
OTHER_ARRAY = "1,3-4,7-9,11-141,143-144,147-153"
RETINA_METHODS = ("fastembedr_tsne", "fastembedr_umap", "fastembedr_umap_binary")
REFERENCE_SHA256 = "75df246bcefd8ebd1a1584e6f4e624a941a6be28d2fffbc381dcca8991d4b229"
FEATURE_SHA256 = "0947f2f999e286dbbe90b9b7a82946b79ee23566652a34e1aa0406bae22843ac"
ARCHIVED_WRAPPER_SHA256 = "c80c9233d3d852f42c0202727de7c72a93cd3c309d8824eda12fcfbf594d0319"
A3_FASTEMBEDR = "d6489386a9123960caca9f3171040eae0b594762"
A3_CAMPAIGN = "/scratch/firenze/NN/benchmarks/ada-table-s2-bundled-20261214-a3"
A2_CAMPAIGN = "/scratch/firenze/NN/benchmarks/ada-table-s2-bundled-20261214-a2"
A3_BASE_SHA256 = "15b600745f2ed6faba08ac0ade385ba718c54c4480e99d8bc2eefb75e2eade50"
A3_BASE_IMAGE = (
    "/scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/"
    "release-image-main-e75f331-layer-a1/resident-cuda.sif"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def replace(path, old, new):
    text = path.read_text()
    need(text.count(old) == 1, f"The maintained control changed: {path.name}")
    path.write_text(text.replace(old, new))


def write_checksums(root, name):
    out = root / name
    files = sorted(path for path in root.rglob("*") if path.is_file() and path != out)
    with out.open("w", encoding="utf-8") as stream:
        for path in files:
            stream.write(f"{sha(path)}  {path.relative_to(root).as_posix()}\n")


def build_recall_wrapper(companion, benchmark):
    reference = (companion / "provenance/runs/20261125-jss-ada-retina-comparator-retry-a1/"
                 "controls/reference.rds")
    reference_payload = reference.with_name("input.sha256").read_text().splitlines()[0].split()[0]
    need(sha(reference) == REFERENCE_SHA256 and reference_payload == FEATURE_SHA256,
         "The independent reference or its input identity changed")
    copy2(reference, benchmark / "common/retina-independent-reference.rds")
    old = (companion / "benchmarks/linux/jss-memory-aware-20261124/run-retina-hnsw-comparator.R")
    need(sha(old) == ARCHIVED_WRAPPER_SHA256, "The audited same-fit wrapper changed")
    wrapper = benchmark / "common/run-retina-hnsw-comparator.R"
    copy2(old, wrapper)
    replace(wrapper, "options(faissR.knn.report_recall_miss = FALSE,",
            """# A missed safety margin may return the measured graph. The hook and
# independent exact-reference audit still enforce the selected recall.
options(faissR.knn.report_recall_miss = TRUE,""")
    replace(wrapper, """            capture_start <- proc.time()[["elapsed"]]
""", """            if (!isTRUE(returned$recall_audited) ||
                !isTRUE(returned$target_met) || returned$target_recall != 0.99 ||
                !is.finite(returned$pilot_recall) || returned$pilot_recall < 0.99)
                stop("The native HNSW pilot missed selected recall 0.99.",
                    call. = FALSE)
            capture_start <- proc.time()[["elapsed"]]
""")
    replace(wrapper, """    meta$recall_status == "pilot_exact_reference_passed",
    meta$pilot_recall >= meta$pilot_guard_recall,""", """    meta$recall_status %in% c("pilot_exact_reference_passed",
        "pilot_exact_reference_missed_guard"),
    meta$pilot_recall >= meta$target_recall,
    meta$pilot_guard_recall >= meta$target_recall,
    identical(meta$pilot_recall >= meta$pilot_guard_recall,
        meta$recall_status == "pilot_exact_reference_passed"),""")
    replace(wrapper, """    native_hnsw = meta)""", """    native_hnsw = meta, target_recall = 0.99,
    guard_policy = "pilot_target_plus_independent_exact_halves")""")


def add_recall_controls(benchmark, qualifier, submit, report):
    group = benchmark / "group.sbatch"
    replace(group, "            layout-audit.json layout-audit.log process.time.txt process.exit.txt replication-policy.json; do",
            """            layout-audit.json layout-audit.log process.time.txt process.exit.txt replication-policy.json \\
            knn-audit.json knn-audit.json.csv; do""")
    replace(group, """        command=("${command_base[@]}" /opt/r46/bin/Rscript --vanilla "$benchmark/common/run_r_comparator.R"
""", """        local script="$benchmark/common/run_r_comparator.R"
        if [[ "$dataset" == Macosko2015_retina &&
             "$method" =~ ^fastembedr_(tsne|umap|umap_binary)$ ]]; then
            expected=$(awk '$2=="data_float32.bin" {print $1}' "$work/data.sha256")
            [[ "$expected" == """ + FEATURE_SHA256 + """ ]]
            script="$benchmark/common/run-retina-hnsw-comparator.R"
            export APPTAINERENV_FER_RETINA_RECALL_REFERENCE="$benchmark/common/retina-independent-reference.rds"
            export APPTAINERENV_FER_RETINA_RECALL_OUTPUT="$work/knn-audit.json"
        fi
        command=("${command_base[@]}" /opt/r46/bin/Rscript --vanilla "$script"
""")
    replace(group, '        if [[ "$code" == 0 ]]; then outcome=pass; fi', """        if [[ "$code" == 0 ]]; then
            outcome=pass
            if [[ -f "$work/knn-audit.json" ]]; then
                outcome=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
                    "$work/knn-audit.json")
            fi
        fi""")
    checker = benchmark / "check-result.py"
    replace(checker, '    audit = validator.validate_layout(', """    if case["dataset"] == "Macosko2015_retina" and case["method"] in {
        "fastembedr_tsne", "fastembedr_umap", "fastembedr_umap_binary"
    }:
        knn = json.loads((local / "knn-audit.json").read_text())
        if knn["status"] not in {"pass", "recall_miss"}:
            raise ValueError("Invalid outcome for the independently audited KNN graph.")
        reporter.read_same_fit_recall(local, fit, knn["status"])
        meta = knn["native_hnsw"]
        if (knn["target_recall"] != 0.99 or meta["target_recall"] != 0.99
                or not 0.99 <= meta["pilot_recall"] <= 1
                or meta["backend_used"] != "faiss_hnsw"
                or knn["guard_policy"] != "pilot_target_plus_independent_exact_halves"):
            raise ValueError("Macosko recall evidence does not match the locked target and backend.")
    audit = validator.validate_layout(""")
    replace(qualifier, "phase=verified", """for method in fastembedr_tsne fastembedr_umap fastembedr_umap_binary; do
    for seed in 42 43 44; do
        case_dir="cases/Macosko2015_retina__${method}__s${seed}"
        [[ -s "$case_dir/layout-audit.json" && -s "$case_dir/knn-audit.json" &&
           -s "$case_dir/knn-audit.json.csv" &&
           "$(cat "$case_dir/terminal.tsv")" == $'pass\t0' &&
           "$(cat "$case_dir/exit-code")" == 0 ]]
        printf '%s\t%s\tpass\n' "$method" "$seed" >> "$out/retina-passes.tsv"
    done
done
phase=verified""")
    replace(submit, "--array=0,2,5,6,10%4", f"--array={','.join(map(str, PILOT))}%4")
    replace(submit, "0,2,5,6,10%%4", f"{','.join(map(str, PILOT))}%%4")
    replace(submit, "--array=1,3-4,7-9,11-153%8", f"--array={OTHER_ARRAY}%8")
    replace(submit, "1,3-4,7-9,11-153%%8", f"{OTHER_ARRAY}%%8")
    replace(report, "index in {0, 2, 5, 6, 10}", f"index in {set(PILOT)}")
    replace(report, 'if completion == "pass":', 'if completion in {"pass", "recall_miss"}:')
    replace(report, 'if completion != "pass":', 'if completion not in {"pass", "recall_miss"}:')


def bind_a3(benchmark, runtime):
    """Reproduce the frozen A3 bindings to the already verified A2 artifacts."""
    runtime_dir = f"{A2_CAMPAIGN}/runtime-results/build-1758195"
    inputs_dir = f"{A2_CAMPAIGN}/comparator-inputs"
    verification = f"{A2_CAMPAIGN}/input-verification"
    worker = benchmark / "group.sbatch"
    submit = runtime / "submit-benchmark.sh"
    input_pattern = "/scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/comparator-inputs-a1"
    for path in (worker, submit):
        replace(path, f'"$inputs" == {input_pattern}', f'"$inputs" == "{inputs_dir}"')
    replace(worker, '"$root" == /scratch/firenze/NN/benchmarks/ada-table-s2-*',
            f'"$root" == {A3_CAMPAIGN}')
    replace(worker, '"$runtime" == /scratch/firenze/NN/benchmarks/ada-table-s2-*/runtime-results/build-*',
            f'"$runtime" == "{runtime_dir}"')
    replace(worker, 'verification="$root/input-verification"', f'verification="{verification}"')
    replace(submit, '"$campaign" == /scratch/firenze/NN/benchmarks/ada-table-s2-bundled-*',
            f'"$campaign" == {A3_CAMPAIGN}')
    replace(submit, '"$runtime" == "$campaign/runtime-results/build-"*',
            f'"$runtime" == "{runtime_dir}"')
    replace(submit, '"$campaign/input-verification/terminal.tsv"',
            f'"{verification}/terminal.tsv"')
    base = runtime / "base-image.tsv"
    original_sha, original_image = base.read_text().strip().split("\t")
    replace(worker, f'"$image_sha" == {original_sha}', f'"$image_sha" == {A3_BASE_SHA256}')
    replace(worker, f'"$image" == {original_image}', f'"$image" == {A3_BASE_IMAGE}')
    base.write_text(f"{A3_BASE_SHA256}\t{A3_BASE_IMAGE}\n")
    build = runtime / "build.sbatch"
    replace(build, 'stamp=$(image_identity "$base")',
            'stamp=$(TZ=Africa/Johannesburg image_identity "$base")')
    replace(build, '[[ "$stamp" == "$(image_identity "$base")" ]]',
            '[[ "$stamp" == "$(TZ=Africa/Johannesburg image_identity "$base")" ]]')
    replace(runtime / "smoke.R",
            'stopifnot(file.exists("/opt/fit-sne/bin/fast_tsne"))',
            'stopifnot(file.access("/opt/fit-sne/bin/fast_tsne", 1L) == 0L,\n'
            '    file.access("/opt/fit-sne/bin/fast_tsne.R", 4L) == 0L)')


def verify_a3(output):
    manifest = Path(__file__).with_name("a3-replay.sha256")
    for line in manifest.read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        need(sha(output / name) == checksum, f"A3 replay differs from the frozen record: {name}")


def stage(companion, output, fastembedr_commit, *, replay_a3=False):
    need(re.fullmatch(r"[0-9a-f]{40}", fastembedr_commit), "Supply the full verified fastEmbedR commit")
    old = companion / "benchmarks/linux/ada-table-s2-rerun-20261211"
    with (old / "runner/groups.tsv").open(newline="") as stream:
        groups = list(csv.reader(stream, delimiter="\t"))
    expected = [["Macosko2015_retina", "r", method] for method in RETINA_METHODS]
    need(len(groups) == 154 and [groups[i] for i in PILOT[-3:]] == expected,
         "Published group mapping changed")
    with (old / "inputs/original-inputs.csv").open(newline="") as stream:
        matched = [row for row in csv.reader(stream) if row[0] == "Macosko2015_retina"]
    need(len(matched) == 1 and FEATURE_SHA256 in matched[0] and matched[0][3:5] == ["44808", "50"],
         "Published normalized retina input changed")
    output.mkdir()
    bench = output / "benchmark"
    inputs = output / "input-recipe"
    report = output / "report-recipe"
    qualification = output / "qualification-recipe"
    runtime = output / "runtime"
    copytree(old / "runner", bench)
    copytree(old / "inputs", inputs)
    copytree(old / "report", report)
    qualification.mkdir()
    qualifier = qualification / "qualify.sbatch"
    copy2(bench / "qualify.sbatch", qualifier)
    (bench / "qualify.sbatch").unlink()
    runtime.mkdir()
    for name in ("ada-common.sh", "base-image.tsv", "smoke.R"):
        copy2(old / "runtime" / name, runtime / name)
    for name in ("build.sbatch", "build-in-image.sh", "runtime-env.sh", "submit-benchmark.sh"):
        copy2(old / "bundled-faiss" / name, runtime / name)
    package_lock = (old / "bundled-faiss/source-lock.tsv").read_text()
    lines = package_lock.splitlines()
    need([row.split("\t")[0] for row in lines] == ["gpuinfo", "faissR", "fastEmbedR"],
         "Published native package order changed")
    package_lock = "\n".join(lines[:2] + [f"fastEmbedR\t{fastembedr_commit}"]) + "\n"
    for location in (bench, runtime):
        (location / "source-lock.tsv").write_text(package_lock)
    build_recall_wrapper(companion, bench)
    add_recall_controls(bench, qualifier, runtime / "submit-benchmark.sh", report / "collect-s2.py")
    copy2(runtime / "runtime-env.sh", bench / "runtime-env.sh")
    copy2(Path(__file__).with_name("run-pinned-r.sh"), bench / "run-pinned-r.sh")
    replace(bench / "group.sbatch",
            '/opt/r46/bin/Rscript --vanilla "$script"',
            '/bin/bash "$benchmark/run-pinned-r.sh" "$script"')
    replace(bench / "group.sbatch",
            'export APPTAINERENV_R_LIBS=/opt/fer-ada-latest/library:/opt/cagra-library\n'
            'export APPTAINERENV_R_LIBS_USER=/opt/fer-ada-latest/library\n'
            'export APPTAINERENV_R_ENVIRON_USER=/dev/null APPTAINERENV_R_PROFILE_USER=/dev/null\n', '')
    replace(bench / "common/run_r_comparator.R",
            '    stopifnot(identical(unname(paths),\n'
            '        file.path("/opt/fer-ada-latest/library", pinned)))',
            '    expected <- file.path("/opt/fer-ada-latest/library", pinned)\n'
            '    if (!identical(unname(paths), expected)) {\n'
            '        stop("Source-locked R library mismatch. Resolved: ",\n'
            '            paste(paste(pinned, paths, sep = "="), collapse = ", "),\n'
            '            ". Library search path: ", paste(.libPaths(), collapse = ", "),\n'
            '            call. = FALSE)\n'
            '    }')
    if replay_a3:
        bind_a3(bench, runtime)
    for paths, seal in ((bench, "checksums.sha256"), (report, "controls.sha256"),
                        (inputs, "controls.sha256"), (runtime, "controls.sha256")):
        write_checksums(paths, seal)
    if replay_a3:
        verify_a3(output)



def replay_frozen_a3(companion, output):
    need(not output.exists() and not output.is_symlink(),
         "Use a new output directory for the frozen A3 replay")
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "a3"
        stage(companion, staging, A3_FASTEMBEDR, replay_a3=True)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("companion", type=Path)
    parser.add_argument("output", type=Path)
    version = parser.add_mutually_exclusive_group(required=True)
    version.add_argument("--fastembedr-commit")
    version.add_argument("--replay-a3", action="store_true",
                         help="Stage and verify the archived A3 deployment controls without running any jobs.")
    args = parser.parse_args()
    if args.replay_a3:
        replay_frozen_a3(args.companion, args.output)
    else:
        stage(args.companion, args.output, args.fastembedr_commit)
