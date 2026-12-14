"""Collect compact, read-only evidence for the versioned resident scaling jobs."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import tarfile
import tempfile


ACCOUNT = "tkcaccia"
CAMPAIGN = "figure4-resident-paired-20261211"
CASE = re.compile(r"(native|nvidia)-(rtx-pro-6000|h200)-g([1248])")
JOB = re.compile(r"[0-9a-f]{24}")
DIGEST = re.compile(r"[0-9a-f]{64}")
METHODS = ("knn", "pca", "umap", "tsne")
PHASES = ("qualification", "full")
ROOT_RECEIPTS = ("protocol.json", "terminal.json", "source-lock.tsv", "SHA256SUMS",
                 "source-input-receipt.json", "runtime.sha256", "devices.csv",
                 "gpu-topology.txt", "cpu.txt")
CASE_RECEIPTS = ("result.json", "attempt.json", "quality.json", "recall.json",
                 "layout-receipt.json", "comparison-error.json", "neighbors.csv")
TERMINAL = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "TIMED_OUT", "TIMEOUT", "DELETED"}
MAX_BYTES = 256 * 1024
RECOVERY_CODE = {
    "launch.sh": "86f4f523736814b172be927f12f4c04afe08e3cec32f1752a135f9ac2fe8a02b",
    "pair.py": "0f520ede3f84b927d6e337aa63bce273a9570fab28e959226e044b23714f45dd",
    "run.py": "48697d43c58089592e29955d8831252c89af4c6c4ae0d850bd22f76c8146c579",
    "score.py": "a7728e618af983704f673127da0581031ee37257701ba195a928a7521f489896",
    "nvidia/worker.py": "2e4d03745adb6c831ee9539d2999533b6fd5b353785043ac34a7298d44a79ad7",
    "exact-50m.csv": "9e8877f168375d921d0e35dd931a4d397019c134958933c0e93f927d32fe3c83",
}
RECOVERED_TERMINAL = "recovered-terminal.json"
NATIVE_LOG_CODE = {
    "launch.sh": RECOVERY_CODE["launch.sh"],
    "pair.py": "03f1833be0863b7d322769cee5a227137a11f7edcfb833598907c2c93f0c9459",
    "run.py": "b7783c79f2f812f338494c8607e1502deff67b9423557865a2de57b2932de613",
    "score.py": RECOVERY_CODE["score.py"],
    "native/fit.R": "412fc04f5d31875c41ebaad54fee3f8331be972503b08a161125008b7be5c13c",
    "native/embedding-neighbors.R": "c45a624a333b907f70baa7fdaf1b5ad3b2675b74cc7b3ae7926212e4330ac222",
    "exact-50m.csv": RECOVERY_CODE["exact-50m.csv"],
}
LOGGED_TERMINAL = "logged-terminal.json"
NATIVE_LOG_PROOF = "native-log-proof.json"
NATIVE_RUNTIME_STEPS = {
    "h200": "b6a53fe4371717cbe837b1b50bdb4398aae11bc304721a51038b3c1012f61df9",
    "rtx-pro-6000": "0ff0373b3e25c30f6335c04b66143179f08e6ac1abd33f244f3e24f2ce236d08",
}
NATIVE_V2 = "023411a76f5c619084438d4e40cd401827600d09ff09e45dab014b6a90834266"
NATIVE_V4 = "d4bab36facd4d9e7afeb55780618f427808bca3a7a7d8acb11f371991b4324e5"
NATIVE_RETRY_CASE = "native-rtx-pro-6000-g1"
NATIVE_V4_CODE = dict(NATIVE_LOG_CODE, **{
    "native/fit.R": "3697e1ac00564141314f34e2f5ac5e2e28bb7f6fe240475a337f63f57b0113de",
    "native/coordinated-umap-admission.R": "1ca659abb25fae9cde4408d3fd955d38e13d4ce778f23d2eef5284cd697c0031",
    "admission.patch": "52a40c6b772a2d055554a98fc8ad57871259419052e5531bc16e7bd6b328491f",
    "admission-source/R/fast_knn_umap.R": "ae2af56ac982cd659febf9595195519e95188e5cade3d0f60091dc556a11db55",
})
NATIVE_V2_RTX_CODE = dict(NATIVE_LOG_CODE, **{
    "pair.py": RECOVERY_CODE["pair.py"],
    "run.py": "b8f419fdd135e1ccd2af8b29f0328d8ed9b0d770f2abeceb2083a2f5daac9732",
})
NATIVE_V2_RUNTIME_STEP = "3d8d0e9e3618f642a5701021f7821b95cf52e053b348a2e3e0066739c39d0863"
WORKER_SCOPE_PROOF = "worker-scope-proof.json"
NVIDIA_RTX1_CASE = "nvidia-rtx-pro-6000-g1"
NVIDIA_RTX1_ORIGINAL = "1e60f79ebe4c9826c0c68150c6fa940d0e07448b20d6c6fc18f2c85f8406b29a"
NVIDIA_RTX_TSNE_PROOF = "rtx-tsne-proof.json"
# Only a driver whose sealed argument checks permit the single RTX scope is eligible.
NVIDIA_RTX_TSNE_DRIVERS = {
    "b41117e65fc16c2f062632cf4f5c688090671f1db7d99dea4c0b6baf363518bb": {
        "pair.py": "df9542366968151a6e0df863e1fad5adb67bed8d1a14a6dd7116e70c5f63e8fd",
        "run.py": NATIVE_LOG_CODE["run.py"],
        "rtx-tsne-scope.json": "0a24a632a7557daa3a9411f7632b15d835034174d3c1f8d5fac466eb73e6e63f",
    },
}


@dataclass(frozen=True)
class Attempt:
    case: str
    arm: str
    hardware: str
    count: int
    methods: tuple[str, ...]
    job_id: str
    bucket: str
    prefix: str
    digest: str
    archive: Path
    spec: dict


def json_file(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def submitted_jobs(log):
    raw = log.read_text()
    decoder = json.JSONDecoder()
    # Submission records are JSON objects. Skip interleaved launcher diagnostics.
    for start in re.finditer(r"(?m)^\{", raw):
        try:
            record, _ = decoder.raw_decode(raw, start.start())
        except json.JSONDecodeError:
            continue
        if "job_id" in record:
            job_id = record["job_id"]
            if not JOB.fullmatch(job_id) or record.get("url") != (
                    f"https://huggingface.co/jobs/{ACCOUNT}/{job_id}"):
                raise ValueError(f"Unexpected submission record in {log.name}")
            yield job_id


def sealed_attempt(campaign, budget, case, spec, job_id):
    match = CASE.fullmatch(case)
    if not match:
        raise ValueError(f"Invalid allocation name {case}")
    arm, hardware, count = match.groups()
    digest, archive = budget["archive_sha256"], budget["archive"]
    if not DIGEST.fullmatch(digest) or not re.fullmatch(r"[a-zA-Z0-9._-]+\.tar", archive):
        raise ValueError("Invalid sealed archive identity")
    prefix = f"{CAMPAIGN}/{digest[:12]}/{case}"
    expected_archive = f"/runner/{CAMPAIGN}/{archive}"
    methods = tuple(next(row["methods"] for row in budget["allocations"] if row["case"] == case))
    command = spec["command"]
    shell, sep, launch = command[-1].rpartition("; exec ")
    tokens = shlex.split(launch)
    if (command[:2] != ["bash", "-lc"] or not sep
            or f"{digest}  {expected_archive}" not in shell
            or f"tar -xf {expected_archive}" not in shell
            or tokens[:4] != ["/bin/bash", "/tmp/fer-worker/launch.sh", "/tmp/fer-worker", arm]
            or len(tokens) < 13 or tokens[5] != f"/results/{prefix}" or tokens[7] != spec["image"]
            or tokens[8:] != ["--gpu-count", count, "--hardware", hardware, "--methods", *methods]
            or not methods or methods != tuple(method for method in METHODS if method in methods)):
        raise ValueError(f"Reviewed command is not bound to the sealed allocation {case}")
    flavor = hardware if count == "1" else f"{hardware}x{count}"
    if spec.get("namespace") != ACCOUNT or spec.get("flavor") != flavor:
        raise ValueError(f"Wrong provider namespace or flavor for {case}")
    results = [v for v in spec["volumes"] if v.get("mount_path") == "/results"]
    if (len(results) != 1 or results[0]["type"] != "bucket" or results[0]["read_only"] is not False
            or results[0].get("path") or not results[0]["source"].startswith(f"{ACCOUNT}/")):
        raise ValueError(f"Unexpected provider results mount for {case}")
    return Attempt(case, arm, hardware, int(count), methods, job_id, results[0]["source"],
                   prefix, digest, campaign / archive, spec)


def launch_plans(campaign):
    for review in sorted(campaign.glob("jobs-*/budget.json")):
        yield review.parent, json_file(review)
    retry_review = campaign / f"retry-budget-{NATIVE_V4[:12]}.json"
    retry_directory = campaign / f"jobs-{NATIVE_V4[:12]}"
    if retry_review.is_file() and not (retry_directory / "budget.json").is_file():
        retry = json_file(retry_review)
        if (retry.get("retry_source_bundle_sha256") != NATIVE_V4
                or retry.get("methods") != ["knn", "umap"]
                or not JOB.fullmatch(retry.get("replaces_failed_umap_cell", ""))):
            raise ValueError("Native RTX retry ledger differs from the reviewed two-method retry")
        yield retry_directory, dict(archive_sha256=NATIVE_V4, archive="resident-native-v4.tar",
                                    allocations=[dict(case=NATIVE_RETRY_CASE, methods=retry["methods"])])
    for retry_review in sorted(campaign.glob("retry-budget-*.json")):
        retry = json_file(retry_review)
        if retry.get("figure_hardware") != "NVIDIA RTX PRO 6000 Blackwell Server Edition":
            continue
        digest = retry.get("runner_archive_sha256", "")
        if (not DIGEST.fullmatch(digest) or retry_review.name != f"retry-budget-{digest[:12]}.json"
                or retry.get("methods") != ["knn", "tsne"]):
            raise ValueError("The NVIDIA RTX t-SNE retry review is invalid")
        directory = campaign / f"jobs-{digest[:12]}"
        if (directory / "budget.json").is_file():
            continue
        archives = [file.name for file in campaign.glob("resident-nvidia-rtx-tsne*.tar")
                    if file_digest(file) == digest]
        if len(archives) != 1:
            raise ValueError("The NVIDIA RTX t-SNE retry must have one matching sealed archive")
        yield directory, dict(archive_sha256=digest, archive=archives[0],
                              allocations=[dict(case=NVIDIA_RTX1_CASE, methods=retry["methods"])])


def discover(campaign):
    planned, attempts = set(), {}
    for directory, budget in launch_plans(campaign):
        digest = budget["archive_sha256"]
        if not DIGEST.fullmatch(digest) or directory.name != f"jobs-{digest[:12]}":
            raise ValueError(f"Archive digest does not match {directory.name}")
        cases = [row["case"] for row in budget["allocations"]]
        if len(set(cases)) != len(cases) or any(not CASE.fullmatch(name) for name in cases):
            raise ValueError(f"Invalid or repeated allocation in {directory}")
        for case in cases:
            planned.add(case)
            log = directory / f"{case}-submission.log"
            if not log.is_file():
                continue
            spec = json_file(directory / f"{case}.json")
            for job_id in submitted_jobs(log):
                attempt = sealed_attempt(campaign, budget, case, spec, job_id)
                if job_id in attempts and attempts[job_id] != attempt:
                    raise ValueError("A provider job is bound to conflicting launch records")
                attempts[job_id] = attempt
    return sorted(planned), list(attempts.values())


def value(field):
    return getattr(field, "value", field)


def provider_record(api, attempt):
    job = api.inspect_job(namespace=ACCOUNT, job_id=attempt.job_id)
    spec = attempt.spec
    wanted = [(v["source"], v["mount_path"], v["read_only"], v["type"], v.get("path"))
              for v in spec["volumes"]]
    volumes = [(v.source, v.mount_path, v.read_only, v.type, v.path) for v in job.volumes or ()]
    if (job.id != attempt.job_id or value(job.flavor) != spec["flavor"]
            or job.owner.name != ACCOUNT or job.command != spec["command"]
            or not job.docker_image or job.docker_image.removeprefix("docker.io/") != (
                spec["image"].removeprefix("docker.io/"))
            or any((job.labels or {}).get(key) != label for key, label in spec["labels"].items())
            or sorted(volumes, key=lambda v: v[1]) != sorted(wanted, key=lambda v: v[1])):
        raise ValueError(f"Provider identity disagrees with the reviewed job {attempt.job_id}")
    stage = value(job.status.stage)
    message = job.status.message or ""
    finished = job.finished_at
    terminal = stage in TERMINAL and finished is not None
    if stage in {"TIMEOUT", "TIMED_OUT"} or (stage in {"ERROR", "CANCELED", "CANCELLED"}
            and re.search(r"\b(time\s*out|timed\s*out|time limit|deadline exceeded)\b", message, re.I)):
        state = "timed_out"
    elif stage in {"CANCELED", "CANCELLED"}:
        state = "canceled"
    elif stage == "DELETED":
        state = "deleted"
    else:
        state = stage.lower()
    return dict(provider_stage=stage, provider_outcome=state, provider_terminal=terminal,
                provider_verified=True, started_at=job.started_at.isoformat() if job.started_at else None,
                finished_at=finished.isoformat() if finished else None, message=message[:1000],
                scheduled_timeout_minutes=spec["timeout_minutes"],
                running_seconds=getattr(job.durations, "running_secs", None))


def receipt_paths(attempt):
    names = list(ROOT_RECEIPTS)
    for phase in PHASES:
        names.append(f"{phase}/input.json")
        for method in attempt.methods:
            names.extend(f"{phase}/{attempt.arm}-{method}/{name}" for name in CASE_RECEIPTS)
    return {f"{attempt.prefix}/{name}": name for name in names}


def fetch_receipts(api, attempt, destination):
    expected = receipt_paths(attempt)
    records = list(api.get_bucket_paths_info(attempt.bucket, expected))
    if (len({item.path for item in records}) != len(records)
            or any(item.path not in expected or item.size <= 0 or item.size > MAX_BYTES
                   or not DIGEST.fullmatch(item.xet_hash or "") for item in records)):
        raise ValueError("Bucket returned unexpected paths, invalid identities, or oversize receipts")
    files = []
    for item in records:
        path = destination / expected[item.path]
        path.parent.mkdir(parents=True, exist_ok=True)
        files.append((item, path))
    if files:
        api.download_bucket_files(attempt.bucket, files, raise_on_missing_files=True)
    objects = {}
    for item, path in files:
        if path.stat().st_size != item.size:
            raise ValueError(f"Incomplete bucket receipt for {expected[item.path]}")
        objects[expected[item.path]] = dict(bytes=item.size, xet_hash=item.xet_hash,
                                            sha256=file_digest(path))
    return objects


def archive_contents(attempt, *, recovery=False, code=None):
    if file_digest(attempt.archive) != attempt.digest:
        raise ValueError("The local runner archive SHA-256 differs from the launch digest")
    entries = {"protocol": "source-lock.tsv", "manifest": "SHA256SUMS",
               "input": "input-receipt.json"}
    if recovery:
        entries.update({name: name for name in (RECOVERY_CODE if code is None else code)})
    with tarfile.open(attempt.archive, mode="r:") as bundle:
        members = bundle.getmembers()
        data = {}
        for label, name in entries.items():
            found = [member for member in members if member.name.removeprefix("./") == name]
            if len(found) != 1 or not found[0].isfile() or not 0 < found[0].size <= MAX_BYTES:
                raise ValueError(f"Runner archive lacks one bounded file {name}")
            with bundle.extractfile(found[0]) as stream:
                data[label] = stream.read()
    return data


def verify_protocol(attempt, destination, objects, expected):
    for name, label in (("source-lock.tsv", "protocol"), ("SHA256SUMS", "manifest"),
                        ("source-input-receipt.json", "input")):
        if name not in objects or (destination / name).read_bytes() != expected[label]:
            raise ValueError(f"Published {name} differs from the sealed runner archive")
    if "protocol.json" not in objects:
        raise FileNotFoundError("Missing benchmark protocol")
    protocol = json_file(destination / "protocol.json")
    if (protocol.get("storage"), protocol.get("arm"), protocol.get("hardware"),
            protocol.get("requested_gpu_count"), protocol.get("methods"),
            protocol.get("image"), protocol.get("seed"), protocol.get("k"),
            protocol.get("row_limit")) != ("resident", attempt.arm, attempt.hardware, attempt.count,
                                           list(attempt.methods), attempt.spec["image"], 42, 30, 50_000_000):
        raise ValueError("Published benchmark protocol differs from the reviewed allocation")
    uuids = protocol.get("gpus", ())
    if len(uuids) != attempt.count or len(set(uuids)) != attempt.count:
        raise ValueError("Published CUDA device count differs from the reviewed allocation")
    return protocol


def check_full_input(destination, expected):
    record = json_file(destination / "full/input.json")
    if (record.get("input_sha256"), record.get("n")) != (
            json.loads(expected["input"])["prefix_sha256"], 50_000_000):
        raise ValueError("The full-run inputs differ from the locked Deep1B selection")
    return record


def verify_receipts(attempt, destination, objects):
    expected = archive_contents(attempt)
    verify_protocol(attempt, destination, objects, expected)
    if "terminal.json" not in objects:
        raise FileNotFoundError("Missing worker terminal receipt")
    terminal = json_file(destination / "terminal.json")
    if terminal.get("status") not in {"pass", "partial", "incomplete", "cleanup_unverified"}:
        raise ValueError("Unknown benchmark terminal status")
    full = terminal.get("cases", {}).get("full", {}).get(attempt.arm, {})
    if full:
        check_full_input(destination, expected)
    return terminal, bool(full)


def verify_recovery_driver(attempt, expected, code=RECOVERY_CODE, *, runtime_step=None):
    manifest = dict(line.split()[::-1] for line in expected["manifest"].decode().splitlines())
    if any(hashlib.sha256(expected[name]).hexdigest() != digest or manifest.get(name) != digest
           for name, digest in code.items()):
        raise ValueError("The sealed runner lacks the reviewed successful-exit contract")
    archive = f"/runner/{CAMPAIGN}/{attempt.archive.name}"
    quoted = shlex.quote(archive)
    command = (
        "set -euo pipefail; "
        f"printf '%s\\n' {shlex.quote(attempt.digest + '  ' + archive)} | sha256sum --strict -c -; "
        f"mkdir /tmp/fer-worker; tar -xf {quoted} -C /tmp/fer-worker"
    )
    reviewed = attempt.spec["command"][-1].rpartition("; exec ")[0]
    if runtime_step is not None:
        prefix = command + "; "
        if (not reviewed.startswith(prefix) or hashlib.sha256(
                reviewed[len(prefix):].encode()).hexdigest() != runtime_step):
            raise ValueError("Native runtime assembly differs from the reviewed launch")
    elif reviewed != command:
        raise ValueError("The reviewed launcher does not propagate the sealed driver exit")


def query_neighbors(stream):
    result = {}
    for record in csv.DictReader(stream):
        row, rank, neighbor = (int(record[name]) for name in ("row", "rank", "neighbor"))
        values = result.setdefault(row, [])
        if rank != len(values) + 1 or neighbor == row or not 1 <= neighbor <= 50_000_000:
            raise ValueError("The saved KNN recall sample violates the rank or row contract")
        values.append(neighbor)
    if not all(len(values) == len(set(values)) == 30 for values in result.values()):
        raise ValueError("The saved KNN recall sample has missing or repeated neighbors")
    return {row: set(values) for row, values in result.items()}


def check_exact_recall(case, full, exact_bytes):
    exact = query_neighbors(io.StringIO(exact_bytes.decode()))
    with (case / "neighbors.csv").open(newline="") as stream:
        observed = query_neighbors(stream)
    queries = full.get("audit_queries", ())
    if len(exact) != 128 or exact.keys() != observed.keys() or queries != sorted(exact):
        raise ValueError("Recovered KNN samples differ from the sealed 128 queries")
    scores = [len(observed[row] & exact[row]) / 30 for row in queries]
    compare = dict(queries=128, reference_rows=50_000_000, k=30,
                   reference_sha256=hashlib.sha256(exact_bytes).hexdigest(), holdout_queries=64,
                   mean_recall=sum(scores) / 128, min_recall=min(scores),
                   holdout_recall=sum(scores[1::2]) / 64)
    raw = json_file(case / "recall.json")
    for key, value in compare.items():
        observed = raw.get(key)
        if isinstance(value, float):
            same = isinstance(observed, (float, int)) and math.isclose(observed, value, abs_tol=1e-12)
        else:
            same = observed == value
        if not same:
            raise ValueError(f"Recomputed exact-reference KNN recall disagrees for {key}")


def check_recovered_knn(case, result, full, count, exact_bytes):
    graph = result.get("graph", {})
    if tuple(graph.get(key) for key in ("rows", "audited_rows", "k", "width", "gpu_count",
                                       "metric", "input_sha256")) != (
            50_000_000, 50_000_000, 30, 31, count, "euclidean", full["input_sha256"]):
        raise ValueError("The full resident KNN graph audit is missing or mismatched")
    for name, length in (("nvidia.indices.i64", 12_400_000_000), ("nvidia.distances.f32", 6_200_000_000)):
        proof = graph.get("files", {}).get(name, {})
        identity = proof.get("identity", ())
        if not DIGEST.fullmatch(proof.get("sha256", "")) or len(identity) != 5 or identity[2] != length:
            raise ValueError("The KNN graph extent or checksum audit is missing")
    check_exact_recall(case, full, exact_bytes)
    return dict(row_audit="observed_full_knn_graph", exact_reference_receipt=True)


def check_recovered_layout(case, result, full, method):
    rows, length, sha = (result.get(key) for key in ("finite_rows", "coordinate_bytes", "layout_sha256"))
    low, high = result.get("coordinate_min", ()), result.get("coordinate_max", ())
    if (rows != 50_000_000 or length != 400_000_000 or not DIGEST.fullmatch(sha or "")
            or len(low) != 2 or len(high) != 2
            or any(not math.isfinite(a) or not math.isfinite(b) or a >= b for a, b in zip(low, high))):
        raise ValueError("The full coordinate extent, finiteness or checksum is unverified")
    if method == "umap" and result.get("init_sha256") != full.get("init_sha256"):
        raise ValueError("The UMAP initializer differs from the sealed run input")
    if method == "pca":
        residual = result.get("score_relative_error")
        if not isinstance(residual, (float, int)) or not 0 <= residual <= 1e-4:
            raise ValueError("The full PCA projection has no passing score residual")
    quality_path = case / "quality.json"
    if quality_path.is_file():
        quality = json_file(quality_path)
        if tuple(quality.get(key) for key in ("rows", "all_finite", "dimensions", "sha256", "bytes")) != (
                rows, True, 2, sha, length):
            raise ValueError("The retained independent layout audit disagrees with the worker checksum")
    transfer_path = case / "layout-receipt.json"
    if transfer_path.is_file():
        transfer = json_file(transfer_path)
        if (transfer.get("sha256"), transfer.get("bytes")) != (sha, length):
            raise ValueError("The retained copy receipt disagrees with the worker checksum")
    return dict(row_audit="observed_worker_full_layout", rows=rows, coordinate_bytes=length,
                coordinate_sha256=sha, independent_layout_check="required_by_sealed_successful_exit",
                quality_scores_retained=quality_path.is_file(),
                transfer_receipt_retained=transfer_path.is_file(), durable_layout_verified=False)


def positive_measurement(number):
    return type(number) in (float, int) and math.isfinite(number) and number > 0


def recover_terminal(attempt, destination, objects, provider):
    message = provider.get("message", "")
    if (attempt.arm != "nvidia" or "terminal.json" in objects or (destination / "terminal.json").exists()
            or provider.get("provider_stage") != "COMPLETED" or provider.get("provider_verified") is not True
            or provider.get("provider_terminal") is not True or not provider.get("started_at")
            or not provider.get("finished_at") or re.search(r"exit code:?\s*[1-9]", message, re.I)):
        raise ValueError("Recovery requires a verified provider successful exit and an absent original terminal")
    expected = archive_contents(attempt, recovery=True)
    verify_recovery_driver(attempt, expected)
    protocol = verify_protocol(attempt, destination, objects, expected)
    full = check_full_input(destination, expected)
    if tuple(full.get(key) for key in ("dimensions", "k", "seed", "epochs", "distance")) != (
            96, 30, 42, 200, "euclidean"):
        raise ValueError("The full worker inputs disagree with the recovery contract")
    cells = {}
    for method in attempt.methods:
        case = destination / "full" / f"nvidia-{method}"
        result, audit = (json_file(case / file) for file in ("result.json", "attempt.json"))
        devices = protocol["gpus"][:1] if method in ("umap", "tsne") else protocol["gpus"]
        backend = {"knn": "cuda_cuvs_all_neighbors_nn_descent",
                   "pca": "cuda_cuml_pca" if attempt.count == 1 else "cuda_cuml_dask_pca",
                   "umap": "cuda_cuml_umap_precomputed_knn",
                   "tsne": "cuda_cuml_tsne_fft_precomputed_knn"}[method]
        if (result.get("status") != "pass" or result.get("stage") != method
                or result.get("input_sha256") != full["input_sha256"]
                or result.get("worker_sha256") != RECOVERY_CODE["nvidia/worker.py"]
                or result.get("storage") != "resident" or result.get("rows") != 50_000_000
                or result.get("actual_backend") != backend
                or result.get("gpu_count") != len(devices)
                or result.get("visible_devices", "").split(",") != devices
                or not positive_measurement(result.get("fit_seconds"))
                or audit.get("status") != "pass" or audit.get("cleanup_verified") is not True
                or audit.get("error") is not None or audit.get("case") != case.name
                or audit.get("scope") != "fit_call_peak_and_full_worker_peaks"
                or any(not positive_measurement(audit.get(name)) for name in (
                    "process_seconds", "peak_group_ram_bytes", "sampled_process_vram_sum_mib"))
                or any(not positive_measurement(audit.get("peak_device_vram_mib", {}).get(device))
                       for device in devices)
                or audit["process_seconds"] < result["fit_seconds"]
                or set(audit.get("device_activity_evidence", {})) != set(devices)
                or (case / "comparison-error.json").exists()):
            raise ValueError(f"The surviving result or worker-attempt receipt is insufficient for {method}")
        if method == "knn":
            evidence = check_recovered_knn(case, result, full, attempt.count, expected["exact-50m.csv"])
        else:
            evidence = check_recovered_layout(case, result, full, method)
        cells[method] = dict(evidence, result_sha256=file_digest(case / "result.json"),
                             attempt_sha256=file_digest(case / "attempt.json"))
    return dict(schema="figure4/provider-exit-recovery/1", derived=True, status="pass",
                cleanup_verified=True, cleanup_evidence="required_by_sealed_successful_exit",
                archive_sha256=attempt.digest, job_id=attempt.job_id, provider_stage="COMPLETED",
                provider_finished_at=provider["finished_at"], code_sha256=RECOVERY_CODE,
                cases={"full": {attempt.arm: {name: "pass" for name in cells}}}, cell_evidence=cells)


def provider_log_lines(api, attempt):
    for payload in api.fetch_job_logs(namespace=ACCOUNT, job_id=attempt.job_id, tail=256, follow=False):
        for line in payload.splitlines():
            if len(line) <= MAX_BYTES:
                yield line


def native_logged_records(api, attempt):
    selected = {}
    layouts = {f"{attempt.arm}-{method}": method for method in attempt.methods if method != "knn"}
    for line in provider_log_lines(api, attempt):
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("record") == "allocation_terminal":
            key = "terminal"
        elif (record.get("audit") == "all_row_layout" and record.get("fit_shape") == 50_000_000
              and record.get("case") in layouts):
            key = layouts[record["case"]]
        else:
            continue
        if key in selected and selected[key] != line:
            raise ValueError(f"Conflicting authenticated native {key} log records")
        selected[key] = line
    if "terminal" not in selected:
        raise ValueError("Authenticated logs are missing the terminal receipt")
    return selected


def native_logged_terminal(line, attempt, provider_stage):
    logged = json.loads(line)
    keys = ("status", "cleanup_verified", "cases", "wall_seconds")
    if logged.keys() != {*keys, "record", "sha256"}:
        raise ValueError("Unexpected allocation terminal log fields")
    terminal = {key: logged[key] for key in keys}
    raw = (json.dumps(terminal, indent=2) + "\n").encode()
    full_states = terminal["cases"].get("full", {}).get(attempt.arm, {})
    all_pass = full_states == {method: "pass" for method in attempt.methods}
    partial = (set(full_states) == set(attempt.methods) and "pass" in full_states.values()
               and set(full_states.values()) <= {"pass", "failed", "blocked_knn"} and not all_pass)
    outcome_matches = ((provider_stage, terminal["status"], all_pass) == ("COMPLETED", "pass", True)
                       or (provider_stage, terminal["status"], partial) == ("ERROR", "partial", True))
    if (hashlib.sha256(raw).hexdigest() != logged["sha256"] or not outcome_matches
            or terminal["cleanup_verified"] is not True or not positive_measurement(terminal["wall_seconds"])
            ):
        raise ValueError("The logged native terminal bytes or final cleanup failed verification")
    return terminal, raw


def native_worker_evidence(case, result, audit, method, gpus):
    if (result.get("status") != "pass" or result.get("method") != method
            or (result.get("storage"), result.get("rows"), result.get("dimensions")) != ("resident", 50_000_000, 96)
            or result.get("gpu_count") != len(gpus)
            or [gpu.lower() for gpu in result.get("gpu_uuids", ())] != [gpu.lower() for gpu in gpus]
            or "cuda" not in result.get("actual_backend", "").lower()
            or not positive_measurement(result.get("fit_seconds"))
            or audit.get("status") != "pass" or audit.get("cleanup_verified") is not True
            or audit.get("error") is not None or audit.get("case") != case.name
            or audit.get("scope") != "fit_call_peak_and_full_worker_peaks"
            or any(not positive_measurement(audit.get(name)) for name in (
                "process_seconds", "peak_group_ram_bytes", "sampled_process_vram_sum_mib"))
            or any(not positive_measurement(audit.get("peak_device_vram_mib", {}).get(device))
                   for device in gpus)
            or audit["process_seconds"] < result["fit_seconds"]
            or set(audit.get("device_activity_evidence", {})) != set(gpus)
            or (case / "comparison-error.json").exists()):
        raise ValueError(f"Native result or attempt does not support the logged completion of {method}")
    return dict(result_sha256=file_digest(case / "result.json"),
                attempt_sha256=file_digest(case / "attempt.json"))


def native_knn_evidence(case, result, full, exact_bytes):
    graph = result.get("graph_export", {})
    if (tuple(graph.get(name) for name in ("rows", "rows_audited", "k", "dtype", "distance_dtype",
                                           "index_base", "bytes_per_file")) != (
            50_000_000, 50_000_000, 30, "uint32", "float32", 1, 6_000_000_000)
            or not all(graph.get(name) is True for name in ("finite", "nonself", "distinct", "sorted"))
            or result.get("knn_provider") != "faissR" or result.get("metric") != "euclidean"
            or any(not DIGEST.fullmatch(graph.get(name, "")) for name in ("indices_sha256", "distances_sha256"))):
        raise ValueError("Native KNN lacks the full exported graph audit")
    check_exact_recall(case, full, exact_bytes)
    return dict(row_audit="observed_full_knn_graph", exact_reference_receipt=True)


def native_layout_extent(result):
    worker = result.get("output_audit", {})
    sha = result.get("layout_sha256", "")
    shape = (50_000_000, 2, 400_000_000)
    if (tuple(worker.get(key) for key in ("rows", "dimensions", "bytes")) != shape
            or worker.get("finite") is not True or worker.get("dtype") != "float32"
            or not DIGEST.fullmatch(sha)):
        raise ValueError("Native worker has no complete finite layout audit")
    method = result["method"]
    if method == "tsne" and (result.get("early_exaggeration_iter"), result.get("normal_iterations")) != (250, 500):
        raise ValueError("Native t-SNE schedule differs from the reviewed protocol")
    if method == "pca" and (type(result.get("score_relative_error")) not in (int, float)
                            or not 0 <= result["score_relative_error"] <= 1e-4):
        raise ValueError("Native PCA score audit is insufficient")
    if method == "umap":
        cfg = result.get("settings", {})
        if tuple(cfg.get(k) for k in ("epochs", "seed", "n_neighbors", "n_components", "graph_mode", "init")) != (
                200, 42, 30, 2, "fuzzy", "external"):
            raise ValueError("Native UMAP schedule differs from the reviewed protocol")
    lo, hi = worker.get("minimum", ()), worker.get("maximum", ())
    if (len(lo) != 2 or len(hi) != 2 or any(not math.isfinite(x) or not math.isfinite(y) or x >= y
                                           for x, y in zip(lo, hi))):
        raise ValueError("Native worker coordinates are collapsed or nonfinite")
    return dict(rows=shape[0], dimensions=shape[1], coordinate_bytes=shape[2], coordinate_sha256=sha)


def native_layout_quality(line, result, full):
    logged = json.loads(line)
    quality = {key: value for key, value in logged.items() if key not in ("case", "audit", "fit_shape")}
    extent = native_layout_extent(result)
    worker = result["output_audit"]
    if (tuple(quality.get(key) for key in ("rows", "dimensions", "bytes")) != (
            extent["rows"], extent["dimensions"], extent["coordinate_bytes"])
            or quality.get("all_finite") is not True
            or quality.get("sha256") != extent["coordinate_sha256"] or quality.get("k") != 30
            or quality.get("evaluated_rows") != len(set(full.get("evaluation_rows", ())))
            or quality.get("evaluated_rows") != 2000
            or quality.get("scope") != "exact_within_common_evaluation_rows"):
        raise ValueError("Logged layout shape, checksum or quality scope differs from the retained fit")
    for key in ("trustworthiness", "preserve_at_30"):
        if type(quality.get(key)) not in (int, float) or not 0 <= quality[key] <= 1:
            raise ValueError("Logged layout has invalid numerical quality")
    for a, b in (("minimum", "coordinate_min"), ("maximum", "coordinate_max")):
        original, recorded = worker.get(a, ()), quality.get(b, ())
        if len(original) != 2 or len(recorded) != 2 or any(not math.isclose(x, y, abs_tol=1e-12)
                                                           for x, y in zip(original, recorded)):
            raise ValueError("Logged coordinate limits do not match the worker audit")
    if any(not x < y for x, y in zip(quality["coordinate_min"], quality["coordinate_max"])):
        raise ValueError("Logged coordinates have a collapsed dimension")
    return quality


def recover_native_logs(api, attempt, destination, objects, provider):
    if (attempt.arm != "native" or attempt.hardware not in NATIVE_RUNTIME_STEPS or attempt.digest == NATIVE_V2
            or "terminal.json" in objects or (destination / "terminal.json").exists()
            or provider.get("provider_stage") not in {"COMPLETED", "ERROR"} or provider.get("provider_verified") is not True
            or provider.get("provider_terminal") is not True or not provider.get("started_at")
            or not provider.get("finished_at")):
        raise ValueError("Native log replay requires the verified terminal provider job and no original terminal")
    code = NATIVE_V4_CODE if attempt.digest == NATIVE_V4 else NATIVE_LOG_CODE
    expected = archive_contents(attempt, recovery=True, code=code)
    verify_recovery_driver(attempt, expected, code, runtime_step=NATIVE_RUNTIME_STEPS[attempt.hardware])
    protocol = verify_protocol(attempt, destination, objects, expected)
    full = check_full_input(destination, expected)
    runtime = (destination / "runtime.sha256").read_text().split()
    if (len(runtime) != 2 or runtime[1] != "runtime.tar" or not DIGEST.fullmatch(runtime[0])
            or tuple(full.get(key) for key in ("dimensions", "k", "seed", "epochs", "distance")) != (
                96, 30, 42, 200, "euclidean") or protocol.get("tsne_iterations") != [250, 500]):
        raise ValueError("Native runtime or full input differs from the sealed protocol")
    logs = native_logged_records(api, attempt)
    terminal, terminal_bytes = native_logged_terminal(logs["terminal"], attempt, provider["provider_stage"])
    cells = {}
    for method in attempt.methods:
        if terminal["cases"]["full"]["native"][method] != "pass":
            continue
        case = destination / "full" / f"native-{method}"
        result, audit = (json_file(case / name) for name in ("result.json", "attempt.json"))
        cells[method] = native_worker_evidence(case, result, audit, method, protocol["gpus"])
        if method == "knn":
            cells[method].update(native_knn_evidence(case, result, full, expected["exact-50m.csv"]))
        else:
            if method not in logs:
                raise ValueError(f"Authenticated logs are missing the full {method} layout audit")
            quality = native_layout_quality(logs[method], result, full)
            quality_path = case / "quality.json"
            if quality_path.is_file() and json_file(quality_path) != quality:
                raise ValueError("Logged and retained layout quality receipts disagree")
            if not quality_path.is_file():
                quality_path = case / "logged-quality.json"
                write_json(quality_path, quality)
            cells[method].update(row_audit="matched_logged_full_layout", rows=quality["rows"],
                                 coordinate_bytes=quality["bytes"], coordinate_sha256=quality["sha256"],
                                 quality_receipt=str(quality_path.relative_to(destination)),
                                 quality_receipt_sha256=file_digest(quality_path), durable_layout_verified=False)
    terminal_path = destination / LOGGED_TERMINAL
    terminal_path.write_bytes(terminal_bytes)
    evidence = destination / "native-provider-log.jsonl"
    evidence.write_text("\n".join(logs.values()) + "\n")
    write_json(destination / NATIVE_LOG_PROOF, dict(schema="figure4/provider-log-replay/1", job_id=attempt.job_id,
        provider_stage=provider["provider_stage"], provider_finished_at=provider["finished_at"],
        archive_sha256=attempt.digest, code_sha256=code, runtime_sha256=runtime[0],
        logged_terminal_sha256=file_digest(terminal_path), provider_log_sha256=file_digest(evidence),
        cleanup_verified=True, cell_evidence=cells))
    return terminal


def checked_runtime_digest(destination):
    runtime = (destination / "runtime.sha256").read_text().split()
    if len(runtime) != 2 or runtime[1] != "runtime.tar" or not DIGEST.fullmatch(runtime[0]):
        raise ValueError("The staged runtime checksum is absent or invalid")
    return runtime[0]


def rtx_device_signature(destination, protocol):
    with (destination / "devices.csv").open(newline="") as stream:
        devices = list(csv.reader(stream))
    if (len(devices) != 1 or len(devices[0]) != 5
            or [devices[0][0].strip()] != protocol.get("gpus")
            or "RTX PRO 6000" not in devices[0][1]
            or int(devices[0][2]) < 90 * 1024 or devices[0][4].strip() != "12.0"):
        raise ValueError("The worker does not identify a single reviewed RTX PRO 6000 allocation")
    return [field.strip() for field in devices[0][1:]]


def recover_native_worker_scope(api, attempt, destination, objects, provider):
    if (attempt.case != NATIVE_RETRY_CASE or attempt.digest != NATIVE_V2
            or attempt.methods != ("knn", "pca", "umap", "tsne")
            or provider.get("provider_stage") != "ERROR" or provider.get("provider_verified") is not True
            or provider.get("provider_terminal") is not True or not provider.get("finished_at")
            or not re.search(r"exit code:\s*1\b", provider.get("message", ""), re.I)
            or "terminal.json" in objects or (destination / "terminal.json").exists()):
        raise ValueError("Worker-scope proof requires the reviewed partial RTX1 allocation")
    expected = archive_contents(attempt, recovery=True, code=NATIVE_V2_RTX_CODE)
    verify_recovery_driver(attempt, expected, NATIVE_V2_RTX_CODE, runtime_step=NATIVE_V2_RUNTIME_STEP)
    protocol = verify_protocol(attempt, destination, objects, expected)
    full = check_full_input(destination, expected)
    runtime_sha = checked_runtime_digest(destination)
    silicon = rtx_device_signature(destination, protocol)
    methods = ("knn", "pca", "tsne")
    audits = {method: json_file(destination / "full" / f"native-{method}" / "attempt.json")
              for method in (*methods, "umap")}
    # Equality distinguishes full-worker logs from the earlier qualification round.
    seen = {}
    for line in provider_log_lines(api, attempt):
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        for method, audit in audits.items():
            if record == audit:
                seen[method] = line
    if (seen.keys() != audits.keys() or audits["umap"].get("status") != "failed"
            or audits["umap"].get("cleanup_verified") is not True):
        raise ValueError("Missing matching provider log for a full RTX1 worker release")
    cells = {}
    first_graph = None
    for method in methods:
        case = destination / "full" / f"native-{method}"
        result = json_file(case / "result.json")
        cell = native_worker_evidence(case, result, audits[method], method, protocol["gpus"])
        if method == "knn":
            cell.update(native_knn_evidence(case, result, full, expected["exact-50m.csv"]))
            first_graph = {key: result["graph_export"][key] for key in ("indices_sha256", "distances_sha256")}
        else:
            cell.update(native_layout_extent(result), row_audit="observed_worker_full_layout",
                        quality_available=False, durable_layout_verified=False)
        cells[method] = cell
    evidence = destination / "worker-provider-log.jsonl"
    evidence.write_text("\n".join(seen[method] for method in (*methods, "umap")) + "\n")
    write_json(destination / WORKER_SCOPE_PROOF, dict(schema="figure4/worker-scope-partial/1",
        status="worker_audited_partial_allocation", archive_sha256=attempt.digest,
        job_id=attempt.job_id, provider_stage="ERROR", provider_finished_at=provider["finished_at"],
        provider_log_sha256=file_digest(evidence), runtime_sha256=runtime_sha, code_sha256=NATIVE_V2_RTX_CODE,
        source_lock_sha256=file_digest(destination / "source-lock.tsv"), input_sha256=full["input_sha256"],
        device_signature=silicon, gpu_uuids=protocol["gpus"], final_cleanup_verified=False,
        worker_cleanup_verified=True, knn_graph=first_graph, cell_evidence=cells))


def ready_worker_join(staged, chosen, candidates, attempts):
    schedules = {attempt.job_id: attempt for attempt in attempts}
    retry = schedules[chosen]
    if retry.digest != NATIVE_V4:
        return {}
    current = staged / "attempts" / chosen
    provider = json_file(current / "provider.json")
    if provider.get("report_eligible") is not True:
        return {}
    terminal = json_file(current / provider["terminal_receipt"])
    if terminal.get("cases", {}).get("full", {}).get("native") != {"knn": "pass", "umap": "pass"}:
        return {}
    donors = [schedules[job] for job in candidates if schedules[job].digest == NATIVE_V2
              and (staged / "attempts" / job / WORKER_SCOPE_PROOF).is_file()]
    if len(donors) != 1:
        return {}
    donor = donors[0]
    old = staged / "attempts" / donor.job_id
    old_protocol, new_protocol = (json_file(path / "protocol.json") for path in (old, current))
    old_input, new_input = (json_file(path / "full/input.json") for path in (old, current))
    shared = ("n", "dimensions", "k", "seed", "input_sha256", "init_sha256", "tsne_init_sha256",
              "evaluation_rows", "audit_queries", "distance")
    if (file_digest(old / "source-lock.tsv") != file_digest(current / "source-lock.tsv")
            or file_digest(old / "source-input-receipt.json") != file_digest(current / "source-input-receipt.json")
            or any(old_input[key] != new_input[key] for key in shared)
            or rtx_device_signature(old, old_protocol) != rtx_device_signature(current, new_protocol)
            or any(len(set(protocol["cpu_ids"])) != 8 for protocol in (old_protocol, new_protocol))
            or old_protocol["image"] != new_protocol["image"]):
        raise ValueError("The RTX retry does not match the donor source, input, device or CPU scope")
    proof = json_file(old / WORKER_SCOPE_PROOF)
    destination = staged / NATIVE_RETRY_CASE / "worker-scope-join.json"
    write_json(destination, dict(schema="figure4/worker-scope-join/1",
        retry_job_id=chosen, retry_archive_sha256=retry.digest,
        retry_runtime_sha256=checked_runtime_digest(current), donor_job_id=donor.job_id,
        donor_archive_sha256=donor.digest, donor_runtime_sha256=proof["runtime_sha256"],
        donor_proof_sha256=file_digest(old / WORKER_SCOPE_PROOF), input_sha256=new_input["input_sha256"],
        matching_source_lock_sha256=proof["source_lock_sha256"], donor_tsne_graph=proof["knn_graph"],
        methods=["pca", "tsne"], allocation_cleanup_proof_available_for_donor=False))
    return {method: dict(job_id=donor.job_id, receipt=f"attempts/{donor.job_id}/{WORKER_SCOPE_PROOF}",
                         receipt_sha256=file_digest(old / WORKER_SCOPE_PROOF),
                         evidence="worker_audited_partial_allocation") for method in ("pca", "tsne")}


def check_nvidia_retry_worker(case, worker, input_hash, gpu, method):
    if ((worker.get("stage"), worker.get("storage"), worker.get("rows"), worker.get("gpu_count"),
         worker.get("input_sha256"), worker.get("worker_sha256"), worker.get("visible_devices")) != (
             method, "resident", 50_000_000, 1, input_hash, RECOVERY_CODE["nvidia/worker.py"], gpu)
            or len(worker.get("devices", ())) != 1
            or "RTX PRO 6000" not in worker["devices"][0].get("name", "")
            or worker["devices"][0].get("compute_capability") != "12.0"
            or (worker.get("k"), worker.get("n_features"), worker.get("epochs")) != (30, 96, 200)):
        raise ValueError(f"RTX retry worker identity disagrees with the sealed {method} scope")
    path = case / "attempt.json"
    audit = json_file(path) if path.is_file() else {}
    if audit and (audit.get("case") != case.name or audit.get("cleanup_verified") is not True
                  or audit.get("status") != worker.get("status")):
        raise ValueError(f"RTX retry has a conflicting {method} worker and attempt")
    if worker.get("status") == "pass" and (
            not positive_measurement(worker.get("fit_seconds")) or not audit
            or not positive_measurement(audit.get("peak_group_ram_bytes"))
            or not positive_measurement(audit.get("peak_device_vram_mib", {}).get(gpu))
            or not positive_measurement(audit.get("sampled_process_vram_sum_mib"))
            or set(audit.get("device_activity_evidence", {})) != {gpu}):
        raise ValueError(f"RTX retry lacks passing {method} worker measurements")
    if method == "knn" and worker.get("actual_backend") != "cuda_cuvs_all_neighbors_nn_descent":
        raise ValueError("RTX retry changed the cuVS NN-descent graph construction")
    return dict(result_sha256=file_digest(case / "result.json"),
                attempt_sha256=file_digest(path) if audit else None)


def nvidia_tsne_retry_layout(case, result, log):
    evidence = check_recovered_layout(case, result, {}, "tsne")
    quality = {key: value for key, value in json.loads(log).items() if key not in ("case", "audit", "fit_shape")}
    controls = result.get("controls", {})
    if ((quality.get("rows"), quality.get("dimensions"), quality.get("bytes"), quality.get("sha256")) != (
            50_000_000, 2, 400_000_000, result["layout_sha256"])
            or quality.get("all_finite") is not True or quality.get("evaluated_rows") != 2000
            or quality.get("scope") != "exact_within_common_evaluation_rows" or quality.get("k") != 30
            or (result.get("early_exaggeration_iter"), result.get("normal_iterations")) != (250, 500)
            or result.get("reported_iteration") not in (749, 750)
            or (result.get("actual_backend"), result.get("fit_gpu_count"), result.get("graph_build_gpu_count")) != (
                "cuda_cuml_tsne_fft_precomputed_knn", 1, 1)
            or tuple(controls.get(key) for key in ("method", "perplexity", "n_neighbors", "random_state")) != (
                "fft", 30, 31, 42)
            or any(type(quality.get(key)) not in (int, float) or not 0 <= quality[key] <= 1
                   for key in ("trustworthiness", "preserve_at_30"))):
        raise ValueError("RTX t-SNE full-layout and authenticated quality receipts disagree")
    for corner in ("coordinate_min", "coordinate_max"):
        observed = quality.get(corner, ())
        if len(observed) != 2 or any(not math.isclose(a, b, abs_tol=1e-12)
                                     for a, b in zip(observed, result[corner])):
            raise ValueError("RTX t-SNE coordinate bounds differ between the worker and log")
    path = case / "quality.json"
    if path.is_file() and json_file(path) != quality:
        raise ValueError("Direct and logged RTX t-SNE quality records disagree")
    if not path.is_file():
        path = case / "logged-quality.json"
        write_json(path, quality)
    return dict(evidence, quality_receipt=path.name, quality_receipt_sha256=file_digest(path),
                independent_layout_check="matched_authenticated_full_layout")


def verified_rtx_cuda_memory_failure(result):
    error = result.get("error", "")
    return (result.get("error_type") in {"MemoryError", "OutOfMemoryError", "RuntimeError"}
            and re.search(r"cudaHostAlloc|host allocator|pinned host", error, re.I) is None
            and re.search(r"cudaErrorMemoryAllocation|cuda_error_out_of_memory|"
                          r"(?:CUDA|GPU|device)\b.{0,120}\b(?:out[ _]of[ _]memory|insufficient memory)|"
                          r"\bout[ _]of[ _]memory\b.{0,140}\b(?:CUDA|GPU|device)", error, re.I) is not None)


def collect_nvidia_tsne_retry(api, attempt, destination, objects, provider):
    if (attempt.case != NVIDIA_RTX1_CASE or attempt.methods != ("knn", "tsne")
            or provider.get("provider_stage") not in {"COMPLETED", "ERROR"}
            or provider.get("provider_terminal") is not True or provider.get("provider_verified") is not True):
        raise ValueError("RTX t-SNE proof requires the designated one-card terminal allocation")
    code = dict(RECOVERY_CODE, **NVIDIA_RTX_TSNE_DRIVERS[attempt.digest])
    expected = archive_contents(attempt, recovery=True, code=code)
    verify_recovery_driver(attempt, expected, code)
    protocol = verify_protocol(attempt, destination, objects, expected)
    full = check_full_input(destination, expected)
    gpu, = protocol["gpus"]
    rtx_device_signature(destination, protocol)
    logs = native_logged_records(api, attempt)
    terminal, raw_terminal = native_logged_terminal(logs["terminal"], attempt, provider["provider_stage"])
    outcome = terminal["cases"]["full"]["nvidia"]
    if outcome.get("knn") != "pass" or outcome.get("tsne") not in {"pass", "failed"}:
        raise ValueError("RTX t-SNE did not reach a full-layout test after audited KNN")
    terminal_path = destination / "terminal.json"
    if terminal_path.is_file() and terminal_path.read_bytes() != raw_terminal:
        raise ValueError("Published and authenticated RTX retry terminal bytes disagree")
    knn_case = destination / "full/nvidia-knn"
    knn = json_file(knn_case / "result.json")
    check_nvidia_retry_worker(knn_case, knn, full["input_sha256"], gpu, "knn")
    check_recovered_knn(knn_case, knn, full, 1, expected["exact-50m.csv"])
    tsne_case = destination / "full/nvidia-tsne"
    tsne = json_file(tsne_case / "result.json")
    proof = check_nvidia_retry_worker(tsne_case, tsne, full["input_sha256"], gpu, "tsne")
    if tsne.get("status") != outcome["tsne"]:
        raise ValueError("RTX t-SNE worker and terminal status disagree")
    if outcome["tsne"] == "pass":
        if "tsne" not in logs:
            raise ValueError("Missing authenticated all-row RTX t-SNE layout audit")
        proof.update(nvidia_tsne_retry_layout(tsne_case, tsne, logs["tsne"]))
        status = "pass"
    else:
        if not verified_rtx_cuda_memory_failure(tsne):
            raise ValueError("RTX t-SNE failed without a verified CUDA memory allocation error")
        proof.update(failure_reason=tsne["error"], timing_available=False, peak_memory_available=False)
        status = "cuda_memory_limit"
    if not terminal_path.is_file():
        terminal_path = destination / LOGGED_TERMINAL
        terminal_path.write_bytes(raw_terminal)
    evidence = destination / "rtx-tsne-provider-log.jsonl"
    evidence.write_text("\n".join(logs.values()) + "\n")
    write_json(destination / NVIDIA_RTX_TSNE_PROOF, dict(schema="figure4/rtx-tsne-proof/1", status=status,
        archive_sha256=attempt.digest, job_id=attempt.job_id, provider_stage=provider["provider_stage"],
        provider_finished_at=provider["finished_at"], code_sha256=code, cleanup_verified=True,
        input_sha256=full["input_sha256"], provider_log_sha256=file_digest(evidence),
        terminal_receipt=terminal_path.name, terminal_sha256=file_digest(terminal_path), tsne=proof))
    return terminal_path.name, status


def ready_nvidia_tsne_join(staged, chosen, candidates, attempts):
    schedules = {attempt.job_id: attempt for attempt in attempts}
    if schedules[chosen].digest != NVIDIA_RTX1_ORIGINAL:
        return {}
    primary = staged / "attempts" / chosen
    primary_provider = json_file(primary / "provider.json")
    if primary_provider.get("report_eligible") is not True:
        return {}
    primary_terminal = json_file(primary / primary_provider["terminal_receipt"])
    if primary_terminal.get("cases", {}).get("full", {}).get("nvidia") != {
            "knn": "pass", "pca": "pass", "umap": "pass"}:
        return {}
    eligible = [job for job in candidates if schedules[job].digest in NVIDIA_RTX_TSNE_DRIVERS
                and (staged / "attempts" / job / NVIDIA_RTX_TSNE_PROOF).is_file()]
    if len(eligible) != 1:
        return {}
    job, = eligible
    retry = staged / "attempts" / job
    proof_path = retry / NVIDIA_RTX_TSNE_PROOF
    proof = json_file(proof_path)
    old_protocol, new_protocol = (json_file(run / "protocol.json") for run in (primary, retry))
    old_input, new_input = (json_file(run / "full/input.json") for run in (primary, retry))
    old_gpu, new_gpu = (rtx_device_signature(run, protocol)
                        for run, protocol in ((primary, old_protocol), (retry, new_protocol)))
    shared = ("n", "dimensions", "k", "seed", "epochs", "input_sha256", "init_sha256", "tsne_init_sha256",
              "evaluation_rows", "audit_queries", "distance")
    if (any(old_input[key] != new_input[key] for key in shared)
            or file_digest(primary / "source-lock.tsv") != file_digest(retry / "source-lock.tsv")
            or file_digest(primary / "source-input-receipt.json") != file_digest(retry / "source-input-receipt.json")
            or old_protocol["image"] != new_protocol["image"]
            or any(len(set(protocol["cpu_ids"])) != 8 for protocol in (old_protocol, new_protocol))
            or any(old_gpu[index] != new_gpu[index] for index in (0, 1, 3))):
        raise ValueError("RTX t-SNE retry and original NVIDIA worker do not share source, input or device scope")
    old_knn = json_file(primary / "full/nvidia-knn/result.json")
    if old_knn.get("worker_sha256") != proof["code_sha256"]["nvidia/worker.py"]:
        raise ValueError("RTX t-SNE retry changed the NVIDIA worker implementation")
    join = staged / NVIDIA_RTX1_CASE / "rtx-tsne-join.json"
    write_json(join, dict(schema="figure4/rtx-tsne-join/1", original_job_id=chosen,
        original_archive_sha256=schedules[chosen].digest, retry_job_id=job, retry_archive_sha256=schedules[job].digest,
        retry_proof_sha256=file_digest(proof_path), source_lock_sha256=file_digest(retry / "source-lock.tsv"),
        input_sha256=new_input["input_sha256"], worker_sha256=old_knn["worker_sha256"],
        gpu_model=new_gpu[0], original_driver=old_gpu[2], retry_driver=new_gpu[2], status=proof["status"]))
    return dict(job_id=job, evidence="source_bound_rtx_tsne_retry", status=proof["status"],
                receipt=f"attempts/{job}/{NVIDIA_RTX_TSNE_PROOF}", receipt_sha256=file_digest(proof_path))


def collect_attempt(api, attempt, destination, collision):
    result = dict(case=attempt.case, job_id=attempt.job_id,
                  url=f"https://huggingface.co/jobs/{ACCOUNT}/{attempt.job_id}",
                  namespace=ACCOUNT, bucket=attempt.bucket, results_prefix=attempt.prefix,
                  archive_sha256=attempt.digest, methods=list(attempt.methods),
                  provider_verified=False, provider_terminal=False, report_eligible=False,
                  collection_state="inspection_unavailable", artifact_state="unchecked")
    destination.mkdir(parents=True)
    try:
        result.update(provider_record(api, attempt))
        if collision:
            result["collection_state"] = "prefix_collision"
        elif not result["provider_terminal"]:
            result["collection_state"] = "pending"
        else:
            objects = fetch_receipts(api, attempt, destination)
            result["receipts"] = objects
            outcome = result["provider_outcome"]
            result["artifact_state"] = "present" if objects else "no_artifacts"
            abnormal = outcome in {"canceled", "timed_out", "deleted"}
            result["collection_state"] = outcome if abnormal or objects else "no_artifacts"
            if objects:
                if attempt.digest in NVIDIA_RTX_TSNE_DRIVERS:
                    terminal_name, status = collect_nvidia_tsne_retry(api, attempt, destination, objects, result)
                    result.update(artifact_state="bound_rtx_tsne_retry", artifact_binding_verified=True,
                                  collection_state="ready_rtx_tsne_retry", terminal_receipt=terminal_name,
                                  terminal_evidence="source_bound_rtx_tsne_retry", tsne_retry_status=status)
                    write_json(destination / "provider.json", result)
                    return result
                logged = ("terminal.json" not in objects and attempt.arm == "native" and attempt.digest != NATIVE_V2
                          and outcome in {"completed", "error"})
                recovered = ("terminal.json" not in objects and attempt.arm == "nvidia" and outcome == "completed")
                worker_only = ("terminal.json" not in objects and attempt.case == NATIVE_RETRY_CASE
                               and attempt.digest == NATIVE_V2 and outcome == "error")
                if worker_only:
                    recover_native_worker_scope(api, attempt, destination, objects, result)
                    result.update(artifact_state="bound_worker_only", artifact_binding_verified=True,
                                  collection_state="worker_audited_partial_allocation",
                                  worker_scope_proof=WORKER_SCOPE_PROOF)
                    write_json(destination / "provider.json", result)
                    return result
                elif logged:
                    terminal = recover_native_logs(api, attempt, destination, objects, result)
                    full = True
                elif recovered:
                    terminal = recover_terminal(attempt, destination, objects, result)
                    write_json(destination / RECOVERED_TERMINAL, terminal)
                    full = True
                else:
                    terminal, full = verify_receipts(attempt, destination, objects)
                result["artifact_state"] = "bound_logged" if logged else "bound_recovered" if recovered else "bound"
                result["artifact_binding_verified"] = True
                result["worker_terminal"] = terminal["status"]
                result["terminal_receipt"] = LOGGED_TERMINAL if logged else RECOVERED_TERMINAL if recovered else "terminal.json"
                result["terminal_evidence"] = "provider_log_replay" if logged else "provider_exit_recovery" if recovered else "direct"
                if logged:
                    result["terminal_proof"] = NATIVE_LOG_PROOF
                if outcome in {"completed", "error"}:
                    cleanup = terminal.get("cleanup_verified") is True
                    result["report_eligible"] = cleanup and full and terminal["status"] in {"pass", "partial"}
                    result["collection_state"] = (
                        "cleanup_unverified" if not cleanup else
                        ("ready_logged" if logged else "ready_recovered" if recovered else "ready")
                        if result["report_eligible"] else "no_full_run")
    except Exception as error:
        if result["provider_verified"]:
            result["artifact_state"] = "incomplete_or_unverified"
            if result.get("provider_outcome") not in {"canceled", "timed_out", "deleted"}:
                result["collection_state"] = "receipt_incomplete_or_unverified"
        elif isinstance(error, ValueError):
            result["collection_state"] = "provider_identity_unverified"
        result["error_type"] = type(error).__name__
        if isinstance(error, (ValueError, FileNotFoundError)):
            result["error"] = str(error)[:500]
    write_json(destination / "provider.json", result)
    return result


def collect(api, campaign, output, selection):
    planned, attempts = discover(campaign)
    candidates = defaultdict(list)
    for attempt in attempts:
        candidates[attempt.case].append(attempt.job_id)
    if any(job_id not in candidates[case] for case, job_id in selection.items()):
        raise ValueError("A selected job is absent from that allocation's launch records")
    if output.exists():
        raise FileExistsError("Choose a new snapshot directory")
    if api.whoami()["name"] != ACCOUNT:
        raise ValueError("Use the authenticated project account for this read-only collection")
    duplicate_prefixes = Counter((attempt.bucket, attempt.prefix) for attempt in attempts)
    with tempfile.TemporaryDirectory(prefix=".receipts-", dir=output.parent) as temp:
        staged = Path(temp) / "snapshot"
        staged.mkdir()
        summaries = {}
        for attempt in attempts:
            location = staged / "attempts" / attempt.job_id
            result = collect_attempt(api, attempt, location,
                                     duplicate_prefixes[(attempt.bucket, attempt.prefix)] > 1)
            summaries[attempt.job_id] = result
        index = {}
        for case in planned:
            options = candidates[case]
            chosen = selection.get(case, options[0] if len(options) == 1 else None)
            if chosen:
                shutil.copytree(staged / "attempts" / chosen, staged / case)
                index[case] = dict(job_id=chosen, available_jobs=options,
                                   collection_state=summaries[chosen]["collection_state"])
                if case == NATIVE_RETRY_CASE:
                    try:
                        joined = ready_worker_join(staged, chosen, options, attempts)
                    except (ValueError, OSError, KeyError) as error:
                        index[case]["worker_scope_join_error"] = str(error)[:500]
                    else:
                        if joined:
                            index[case]["worker_scope_methods"] = joined
                if case == NVIDIA_RTX1_CASE:
                    index[case]["tsne_retry_attempts"] = [
                        {key: summaries[job].get(key) for key in (
                            "job_id", "archive_sha256", "collection_state", "provider_stage", "finished_at")}
                        for job in options if summaries[job].get("methods") == ["knn", "tsne"]
                    ]
                    try:
                        tsne = ready_nvidia_tsne_join(staged, chosen, options, attempts)
                    except (ValueError, OSError, KeyError) as error:
                        index[case]["tsne_retry_join_error"] = str(error)[:500]
                    else:
                        if tsne:
                            index[case]["tsne_retry"] = tsne
            else:
                state = "selection_required" if options else "not_submitted"
                (staged / case).mkdir()
                index[case] = dict(collection_state=state, available_jobs=options,
                                   provider_terminal=False, report_eligible=False)
                write_json(staged / case / "provider.json", index[case])
        write_json(staged / "collection.json", dict(
            collected_utc=datetime.now(timezone.utc).isoformat(), campaign=CAMPAIGN,
            figure_hardware="rtx-pro-6000", planned=len(planned), submitted=len(summaries), cases=index))
        staged.rename(output)
    return index


def main():
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New local snapshot directory")
    parser.add_argument("--campaign", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--select", action="append", default=[], metavar="CASE=JOB_ID",
                        help="Choose a versioned attempt when an allocation has a retry")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[a-z0-9-]+=[0-9a-f]{24}", item) for item in args.select):
        parser.error("Use --select CASE=JOB_ID with a 24-digit hexadecimal job ID")
    selection = dict(item.split("=", 1) for item in args.select)
    if len(selection) != len(args.select):
        parser.error("Select at most one provider job per allocation")
    results = collect(HfApi(token=True), args.campaign, args.output.resolve(), selection)
    print(json.dumps({case: value["collection_state"] for case, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
