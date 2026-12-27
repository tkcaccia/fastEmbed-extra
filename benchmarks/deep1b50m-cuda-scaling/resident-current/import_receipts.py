"""Import native Figure 6 allocations after retrieving and verifying each job.

python3 -B import_receipts.py --source-sha256 EXPECTED --run-date YYYY-MM-DD \
    --output native.csv RETRIEVED1 RETRIEVED2 RETRIEVED4 RETRIEVED8

Each retrieved directory has a trusted job-status.json from the provider
(id, flavor, status, started, finished) and the records/ from publish_worker.
The optional transferred archive and checksum must match the extracted files
when present. Supply the authorized sources.json hash from the build, never
infer it from the results. The study date is the first job's UTC start date.
A subset of allocations may be audited. No missing cells are synthesized.
The comparator is audited separately before combining the two CSVs for render.R.
"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import tarfile

import inputs as audit
from inputs import N, D, K, require

FIELDS = ("hardware", "implementation", "allocation", "operation", "status",
          "time_s", "peak_ram_gib", "peak_total_vram_gib", "peak_card_vram_gib", "cohort",
          "run_date", "initialization", "source_date", "source_job", "memory_scope")
START = {"knn": "none", "tsne": "pca_included", "umap": "native_included"}
HARDWARE = "rtx-pro-6000"


def load(path):
    return json.loads(path.read_bytes())


def sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def positive(value):
    return number(value) and value > 0


def vector(value):
    # jsonlite::write_json(auto_unbox=TRUE) turns a one-device vector into a scalar.
    return value if isinstance(value, list) else [value]


def expect(record, **fields):
    for key, value in fields.items():
        require(record[key] == value and (isinstance(record[key], bool) ==
                isinstance(value, bool)), f"Wrong {key} in receipt")


def archive_check(directory, records):
    archive, checksum = directory/"observations.tar.gz", directory/"sha256"
    if not (archive.exists() or checksum.exists()):
        return
    require(checksum.read_text().split() == [sha256(archive.read_bytes()).hexdigest(),
                                              archive.name], "Archive checksum mismatch")
    remaining = {p.relative_to(directory).as_posix(): p
                 for p in records.rglob("*") if p.is_file()}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.isdir():
                continue
            path = remaining.pop(member.name, None)
            require(member.isfile() and path and not path.is_symlink()
                    and path.stat().st_size == member.size
                    and path.read_bytes() == tar.extractfile(member).read(),
                    "Invalid or changed archive member")
    require(not remaining, "Unattested files under records/")


def runtime(records, expected, log):
    sources = records/"sources.json"
    require(sha(expected) and sha256(sources.read_bytes()).hexdigest() == expected,
            "Source lock differs from the authorized SHA-256")
    libraries = {}
    for line in (records/"library.sha256").read_text().splitlines():
        digest, name = line.split()
        require(sha(digest) and name not in libraries, "Bad library manifest")
        libraries[name] = digest
    manifest = sha256((records/"library.sha256").read_bytes()).hexdigest()
    cubins = records/"cubins.json"
    require(libraries["sources.json"] == expected and
            libraries["cubins.json"] == sha256(cubins.read_bytes()).hexdigest(),
            "Runtime library hashes disagree with source lock or CUDA targets")
    # restore.sh verifies these files and prints the authenticated CPU build receipt.
    builds = [json.loads(s) for s in log if s.startswith("{") and '"source_lock_sha256"' in s]
    require(len(builds) == 1, "Expected one restored runtime")
    build = builds[0]
    expect(build, scope="cpu-built-sm120-no-device-fits", source_lock_sha256=expected,
           sources=load(sources), cubins=load(cubins), manifest_sha256=libraries["SHA256SUMS"])
    require(sha(build["archive_sha256"]) and "lib/validate-knn.so" in libraries,
            "Missing built runtime or graph validator")
    require(build["library_manifest_sha256"] == manifest, "Runtime manifest mismatch")
    for name in ("faissR", "fastEmbedR"):
        require(sha(build["sources"][name]["sha256"]) and
                build["cubins"][name]["sm_120"] > 0 and
                libraries[f"lib/R/library/{name}/libs/{name}.so"] ==
                build["binary_sha256"][name],
                f"Missing native {name} build")
    return build["archive_sha256"]


def inventory(records, job):
    fit = records/"fit"
    execution = load(fit/"execution.json")
    devices = vector(execution["devices"])
    count = len(devices)
    expect(execution, rows=N, storage="resident", seed=42, cpu_workers=8)
    require(count in (1, 2, 4, 8) and devices == list(range(count)), "Unexpected GPU set")
    expect(load(fit/"complete.json"), rows=N, cards=count, k=K, exported=["tsne", "umap"])
    expected = HARDWARE if count == 1 else f"{HARDWARE}x{count}"
    expect(job, status="COMPLETED", flavor=expected)
    cards, _ = monitored_devices(records, job, count)
    ids = {c[0].lower() for c in cards}
    require(len(ids) == count and len(vector(execution["identities"])) == count
            and ids == {i.lower() for i in vector(execution["identities"])},
            "CUDA identities do not match the reserved cards")
    return [int(c[3]) for c in cards]


def monitored_devices(records, job, count):
    require(job["id"] and not (records/"final-contexts.txt").read_text().strip(),
            "Missing job ID or active contexts after worker exit")
    cores = (records/"cpu-list.txt").read_text().strip().split(",")
    require(len(cores) == len(set(cores)) == 8 and all(s.isdecimal() for s in cores),
            "Expected eight distinct CPUs")
    cards = load(records/"monitor/devices.json")
    with (records/"cards.csv").open(newline="") as stream:
        listed = list(csv.reader(stream, skipinitialspace=True))
    require(listed == [c[:2] for c in cards] and len(listed) == count and
            all("RTX PRO 6000 BLACKWELL" in c[1].upper() for c in cards),
            "Wrong inventory or hardware")
    return cards, sorted(map(int, cores))


def resources(records, log, capacities, begin, finish, order=tuple(START), failed=()):
    """Use only samples entirely inside the indicated worker interval."""
    monitor = records/"monitor"
    summary = load(monitor/"resource-audit.json")
    expect(summary, exit=int(bool(failed)), remaining_contexts=[])
    stamps = [s.split() for s in log if s.startswith(("BEGIN ", "END "))]
    require([s[:2] for s in stamps] == [[tag, op] for op in order for tag in ("BEGIN","END")]
            and set(summary["stages"]) == set(order), "Wrong stage markers")
    times = [float(s[2]) for s in stamps]
    require(all(a < b for a, b in zip([begin]+times, times+[finish])),
            "Stage markers outside this job or overlapping")
    samples = []
    last = -math.inf
    with (monitor/"samples.jsonl").open() as stream:
        for line in stream:
            low, high, rss, util, gpu = json.loads(line)
            require(number(low) and number(high) and last <= low <= high
                    and len(util) == len(gpu) == len(capacities)
                    and all(number(v) and 0 <= v <= 100 for v in util)
                    and all(number(v) and 0 <= v <= m for v,m in zip(gpu, capacities)),
                    "Invalid monitor sample")
            last = high
            samples.append((low, high, rss, gpu, util))
    peaks = {}
    for i, op in enumerate(order):
        low, high = times[2*i:2*i+2]
        rows = [(rss, gpu) for t0,t1,rss,gpu,_ in samples if low <= t0 and t1 <= high]
        require(rows and all(positive(rss) for rss,_ in rows), f"Missing {op} RSS")
        rss = max(r for r,_ in rows)
        total = max(sum(g) for _,g in rows)
        cards = list(map(max,zip(*(g for _,g in rows))))
        require(all(positive(m) for m in cards), f"Missing {op} VRAM")
        expect(summary["stages"][op], samples=len(rows), peak_sampled_RSS_MiB=rss,
               peak_total_GPU_MiB=total, peak_per_GPU_MiB=cards)
        loads = [u for a,b,_,_,u in samples if low <= a and b <= high]
        means = [sum(column)/len(rows) for column in zip(*loads)]
        recorded = summary["stages"][op].get("mean_per_GPU_percent")
        require(isinstance(recorded, list) and len(recorded) == len(means)
                and all(number(x) and math.isclose(x, y, abs_tol=1e-9)
                        for x,y in zip(recorded, means)),
                f"GPU utilization mismatch in {op}")
        peaks[op] = ((high-low, None, None, None) if op in failed else
                     (high-low, rss/1024, total/1024, max(cards)/1024))
    return peaks


def input_metadata(records, meta, queries):
    entry = load(records/"input.json")
    expect(entry, n=N, dimensions=D, k=K, seed=42, epochs=200, index_base=1,
           distance="euclidean", initialization="package-native", input_sha256=audit.PREFIX,
           exact_sha256=audit.EXACT, receipt_sha256=audit.RECEIPT,
           audit_ids_sha256=audit.QUERY_IDS, evaluation_ids_sha256=audit.EVAL_IDS,
           evaluation_sha256=meta["evaluation_sha256"], evaluation_rows=meta["evaluation_rows"],
           audit_queries=queries, holdout_queries=queries[1::2])
    require(set(entry["files"]) == set(audit.STAGED_FILES) and
            entry["files"]["input.f32"][2] == 4*N*D, "Unexpected input or supplied start")
    return load(records/"fit/knn-audit.json"), load(records/"recall.json")


def check_recall(check, recall):
    expect(recall, reference_sha256=audit.EXACT, audit_ids_sha256=audit.QUERY_IDS,
           input_sha256=audit.PREFIX)
    hits = recall["hits"]
    require(sha(recall["candidate_sha256"]) and len(hits) == 128
            and all(type(x) is int and 0 <= x <= K for x in hits),
            "Invalid recall audit")
    values = [x/K for x in hits]
    expected = dict(mean_recall=sum(hits)/(128*K), holdout_recall=sum(hits[1::2])/(64*K),
                    min_recall=min(values), screen_recall=sum(hits[::2])/(64*K))
    require(min(expected["mean_recall"], expected["holdout_recall"]) > .99,
            "Insufficient full or held-out recall")
    for receipt in [check, recall]:
        expect(receipt, queries=128, reference_rows=N, k=K, holdout_queries=64, passed=True)
        for key, value in expected.items():
            require(abs(receipt[key]-value) < 1e-10, f"Wrong {key}")
    return values


def input_check(records, meta, queries):
    check, recall = input_metadata(records, meta, queries)
    compare_graph_audits(check, recall, queries)


def compare_graph_audits(check, recall, queries):
    expect(check, query_rows=queries, held_out=[i%2 == 1 for i in range(128)])
    values = check_recall(check, recall)
    require(len(check["per_query_recall"]) == 128 and all(abs(x-y) < 1e-10
            for x,y in zip(values,check["per_query_recall"])), "KNN audits disagree")


def embedding_graph(records, queries):
    """Never combine a frozen-graph series with fits on different KNN inputs."""
    shared = records/"fit/embedding-graph.json"
    repeats = records/"frozen-recall.json"
    version = load(records/"input.json").get("layout_audit")
    if version is None:
        require(not shared.exists() and not repeats.exists(), "Unversioned embedding graph")
        return ("historical",)
    require(version == audit.FULL_AUDIT and shared.is_file(), "Missing graph evidence")
    record = load(shared)
    if record == {"mode": "per-allocation"}:
        require(not repeats.exists(), "Unexpected frozen graph audit")
        return ("per-allocation",)
    expect(record, mode="frozen")
    require(sha(record["sha256"]), "Invalid frozen graph checksum")
    check = record["distance_check"]
    expect(check, queries=2128, distances=63840)
    require(number(check["max_abs_error"]) and 0 <= check["max_abs_error"] < 1e-4,
            "Frozen graph distances do not match the input")
    observed = load(repeats)
    compare_graph_audits(record["audit"], observed, queries)
    return ("frozen", record["sha256"], observed["candidate_sha256"])


def quality(records, op, meta):
    receipt = load(records/(op+"-quality.json"))
    expect(receipt, method=op, evaluated_rows=2000, k=K, initialization="package-native",
           dimensions=2, rows=N, bytes=N*8, all_finite=True, finite_rows=N,
           input_sha256=audit.PREFIX, evaluation_ids_sha256=audit.EVAL_IDS,
           evaluation_features_sha256=meta["evaluation_sha256"],
           scope="exact_within_common_evaluation_rows")
    require(sha(receipt["sha256"]) and sha(receipt["evaluation_layout_sha256"]),
            "Missing layout checksum")
    protocol = load(records/"input.json").get("layout_audit")
    if protocol is not None or "full_layout" in receipt:
        require(protocol == audit.FULL_AUDIT and isinstance(receipt.get("full_layout"), dict),
                "Missing or unknown full-layout audit")
        _, ref = audit.historical(audit.asset("input-receipt.json"), audit.asset("exact-50m.csv"))
        evidence = receipt["full_layout"]
        expected = audit.overlap_summary(evidence["neighbors"], ref, N, K, receipt["sha256"])
        expect(evidence, **expected)
        ties = evidence["cutoff_ties"]
        require(len(ties) == len(ref) and all(type(tie) is bool for tie in ties),
                "Invalid cutoff tie flags")
    low, high = receipt["coordinate_min"], receipt["coordinate_max"]
    require(len(low) == len(high) == 2 and all(number(x) and number(y) and x < y
            for x, y in zip(low, high)), "Invalid coordinate extent")
    for k in ("10","30","100"):
        for metric in ("continuity", "preservation", "trustworthiness"):
            value = receipt["metrics"][k][metric]
            require(number(value) and 0 <= value <= 1, "Missing or invalid quality metric")
    for key, label in (("trustworthiness","trustworthiness"), ("continuity","continuity"),
                       ("preserve_at_30","preservation")):
        if protocol is not None or key in receipt:
            require(number(receipt.get(key)) and receipt[key] == receipt["metrics"]["30"][label],
                    "Contradictory summary metric")
    return low, high


def native_quality(records, op, meta):
    low, high = quality(records, op, meta)
    coord = load(records/"fit"/(op+"-coordinates.json"))
    expect(coord, finite_rows=N)
    require(len(low) == len(high) == len(coord["minimum"]) == len(coord["maximum"]) == 2
            and all(number(x) and number(y) and x < y and
                    math.isclose(x, a, rel_tol=6e-8) and math.isclose(y, b, rel_tol=6e-8)
                    for x,y,a,b in zip(low,high,coord["minimum"],coord["maximum"])),
            "Native and exported coordinates disagree")


def work(values, count, total=None):
    values = vector(values)
    require(len(values) == count and all(positive(x) and x == int(x) for x in values)
            and (total is None or sum(values) == total), "Device work or total mismatch")


def verify_fit(op, fit, count, wall):
    cfg, stages, seconds = fit["config"], fit["stages"], fit["seconds"]
    devices = list(range(count))
    require(positive(seconds) and abs(fit["worker_seconds"]-wall) <= .1
            and abs(fit["outside_clock_seconds"]-max(0, fit["worker_seconds"]-seconds)) <= .02
            and seconds <= fit["worker_seconds"]+.02 and all(number(v) and v >= 0
            for v in stages.values()) and sum(stages.values()) <= seconds+.1,
            f"Invalid {op} timing")
    if op == "knn":
        def confirm(record, **values):
            require(isinstance(record, dict) and values.keys() <= record.keys(),
                    "Missing KNN evidence")
            expect(record, **values)

        confirm(cfg, knn_provider="faissR", target_recall=.99, input_bytes=N*D*4,
               output_bytes=N*K*8, nn_descent_niter=20,
               actual_backend="cuda_cuvs_cagra" if count == 1 else "cuda_cuvs_multi_cagra",
               timing_scope="Resident precompute_knn with host output, excluding input loading and audit")
        confirm(cfg["cagra_settings"], builder="nn_descent", width=4, queue=384,
               graph_degree=32, intermediate_degree=64,
               batch_rows=512 if count == 1 else 4096)
        require(stages == {"knn": seconds} and vector(cfg["gpu_devices"]) == devices
                and all(type(d) is int for d in vector(cfg["gpu_devices"])),
                "KNN clock or device mismatch")
        mode = cfg["distribution"]
        groups = {"single": 1, "sharded": 1, "hybrid": 2, "replicated": count}.get(mode)
        require(groups and (mode == "single") == (count == 1) and count % groups == 0
                and (mode != "hybrid" or count >= 4), "Invalid distribution")
        shards = count // groups
        work(cfg["per_device_work"], count, N*shards)
        work(cfg["device_reference_rows"], count, N*groups)
        plan = cfg.get("distribution_plan", {})
        search = cfg.get("search_timing", {})
        require(isinstance(plan, dict) and isinstance(search, dict), "Invalid KNN plan")
        if count > 1:
            confirm(plan, requested="auto", selected=mode, reference_shards=shards,
                   query_groups=groups)
            confirm(cfg, index_build_count=shards, replication_bytes=N*4*(D+32)*(groups-1))
            confirm(search, device_query_rows=cfg["per_device_work"])
        # Old runs predate owner reuse. Reject partial claims in either direction.
        marked = "owner_reuse" in plan
        require(marked == ("target_recall" in plan) and
                (not marked or (type(plan["owner_reuse"]) is bool and
                                plan["target_recall"] == .99)), "Invalid owner policy")
        if plan.get("owner_reuse"):
            require(count == 2 and mode == "sharded", "Invalid owner placement")
            local = [(N+1)//2, N//2]
            remote = local[::-1]
            confirm(cfg, query_merge_overlap_enabled=True,
                   device_reference_rows=local, per_device_work=[N, N])
            confirm(plan, query_and_result_bytes_upper_bound=N*(4*D+4*64+2*12*(K+1)))
            confirm(search, device_owner_rerank_rows=local, device_cagra_search_rows=remote,
                   device_owner_id_upload_bytes=[4*64*r for r in local],
                   device_query_upload_bytes=[4*D*r for r in remote],
                   device_candidate_download_bytes=[12*(K+1)*N]*2)
            selection = cfg.get("knn_selection")
            confirm(selection, provider="faissR", backend="cuda", method="cagra_width4",
                    target_recall=.99)
            confirm(selection.get("cuda_cagra_admission"), fits=True, device_count=2,
                    batch_rows=4096, largest_reference_shard_rows=local[0])
            estimated = cfg.get("device_bytes_estimate")
            free = cfg.get("device_free_bytes_at_build")
            bound = plan.get("max_device_bytes_estimate")
            limit = plan.get("min_device_budget_bytes")
            require(positive(plan.get("host_workspace_bytes")) and
                    plan["host_workspace_bytes"] == cfg.get("host_workspace_required_bytes")
                    and positive(bound) and positive(limit) and bound <= limit,
                    "Invalid KNN memory plan")
            build = cfg.get("build_timing", {})
            confirm(build, cpu_worker_limit=8, build_waves=1)
            teams = build.get("device_cpu_team_limit")
            work(teams, 2)
            require(sum(teams) <= 8, "KNN CPU worker limit exceeded")
            total = search.get("device_query_seconds")
            rerank = search.get("device_owner_rerank_seconds")
            external = search.get("device_cagra_search_seconds")
            for values in (build.get("device_build_seconds"), total, rerank, external,
                           estimated, free):
                require(isinstance(values, list) and len(values) == 2 and
                        all(positive(t) for t in values), "Missing per-device KNN evidence")
            require(max(estimated) <= bound <= .9 * min(free), "KNN VRAM limit exceeded")
            require(all(math.isclose(t, a+b, rel_tol=1e-8, abs_tol=1e-8)
                        for t,a,b in zip(total, rerank, external)), "KNN timing mismatch")
        else:
            require(not any(k.startswith(("device_owner", "device_cagra_search"))
                            for k in search), "Unexpected owner work")
            if count == 2 and mode == "sharded":
                confirm(plan, query_and_result_bytes_upper_bound=2*N*(4*D+12*(K+1)))
        return seconds
    expect(cfg, n=N, backend="cuda", nn_engine="supplied",
           timing_scope=f"Resident {op} from supplied KNN including native initialization and optimization")
    require(not any(cfg.get(key) for key in ("cpu_fallback", "landmarks", "initialization_reuse_hit"))
            and set(stages) == ({"preprocess", "supplied_graph_handling", "embedding"} |
                                ({"initialization"} if op == "tsne" else set()))
            and positive(stages["embedding"]), "Unexpected embedding route")
    if op == "tsne":
        expect(cfg, perplexity=30, n_neighbors=30, early_exaggeration_iter_actual=250,
               n_iter_actual=500, max_iter_actual=750, seed=42)
        require(positive(stages["initialization"]) and cfg["init"].startswith("pca")
                and cfg["init_backend"] in ("cuda_native_rsvd", "cuda_raft_tsvd"),
                "Missing native PCA initialization")
        if count == 1:
            expect(cfg, optimizer="opentsne_fitsne_fft_grid_native_cuda",
                   probabilities="implicit_uniform_cuda")
        else:
            expect(cfg, optimizer="cuda_resident_coordinated_nccl",
                   probabilities="implicit_uniform_cuda_shards", gpu_devices=devices,
                   fft_ownership="coordinator_global_fft")
            work(cfg["per_device_attraction_edges"], count, K*N)
    else:
        expect(cfg, optimizer="cuda_resident_umap_coordinated"+("_nccl" if count > 1 else ""),
               n_epochs=200, graph_mode="fuzzy", knn_n_neighbors=K,
               init_backend="cuda_wide_csr_diffusion", initialization_reuse_hit=False)
        init, opt = cfg["initialization_elapsed_sec"], cfg["optimization_elapsed_sec"]
        require(positive(init) and positive(opt) and init+opt <= stages["embedding"]+.1
                and vector(cfg["gpu_devices"]) == devices,
                "Missing timed spectral initialization, optimization or CUDA device")
        work(cfg["per_device_edge_visits"], count)
        build = cfg["graph_build"]
        expect(build, membership_rows_solved=N, membership_parameters_reused=True)
        work(build["device_edges"], count, cfg["graph_nnz"])
        expect(cfg["graph_cache"], graph_cache_mode="retained_device_csr")
    return seconds


def storage_bytes(info):
    """A missing measurement is distinct from a cache hit."""
    if info is None or info == {"status": "unavailable"}:
        return None
    expect(info, status="measured", source="linux_proc_self_io")
    keys = {"read_bytes", "write_bytes", "cancelled_write_bytes"}
    for field in ("before", "after", "delta"):
        item = info[field]
        require(set(item) == keys and all(type(v) in (int, float) and
                0 <= v < 2**53 and int(v) == v for v in item.values()),
                "Invalid storage counter")
    require(all(info["after"][k] - info["before"][k] == info["delta"][k]
                for k in keys), "Inconsistent storage counters")
    return info["delta"]


def allocation(directory, source, meta, queries):
    records = directory/"records"
    archive_check(directory, records)
    job = load(directory/"job-status.json")
    expect(load(records/"publication-status.json"), effective_exit=0, worker_returncode=0, missing=[])
    log = (records/"monitor/worker.log").read_text().splitlines()
    build = runtime(records, source, log)
    capacities = inventory(records, job)
    count = len(capacities)
    input_check(records, meta, queries)
    begin, finish = (datetime.fromisoformat(job[k].replace("Z","+00:00"))
                     for k in ("started", "finished"))
    require(begin.tzinfo and finish.tzinfo, "Job timestamps must include a timezone")
    peaks = resources(records, log, capacities, begin.timestamp(), finish.timestamp())
    rows = []
    for op, initialization in START.items():
        wall, rss, total, maximum = peaks[op]
        observation = load(records/"fit"/(op+".json"))
        seconds = verify_fit(op, observation, count, wall)
        storage_bytes(observation.get("storage_io"))
        card_details(records, op, observation["config"])
        if op != "knn":
            native_quality(records, op, meta)
        rows.append(dict(hardware=HARDWARE, implementation="native", allocation=count,
                         operation=op, status="pass", time_s=seconds, peak_ram_gib=rss,
                         peak_total_vram_gib=total, peak_card_vram_gib=maximum,
                         cohort="current", initialization=initialization,
                         source_date=begin.astimezone(timezone.utc).date().isoformat(),
                         source_job=job["id"], memory_scope="stage_worker_rss"))
    return rows, build, begin.astimezone(timezone.utc).date().isoformat(), job["id"]


def check_repair(controls, op, repair):
    """Same graph and method require the same repair policy and counts."""
    require(isinstance(repair, dict) and
            all(type(repair.get(key)) is int and 0 <= repair[key] <= N
                for key in ("slots", "changed_rows", "groups", "scanned_zero_rows", "search_passes"))
            and isinstance(repair.get("search_backend"), str)
            and repair["search_backend"] and repair == controls.setdefault(op, repair),
            f"Missing or inconsistent {op} repair on the frozen graph")


def collect(directories, source, run_date):
    meta, reference = audit.historical(audit.asset("input-receipt.json"), audit.asset("exact-50m.csv"))
    jobs, builds, dates, allocations, rows = set(), set(), [], set(), []
    graphs = set()
    repairs = {}
    for directory in directories:
        try:
            new, build, date, job = allocation(directory, source, meta, sorted(reference))
            graph = embedding_graph(directory/"records", sorted(reference))
            graphs.add(graph)
            if graph[0] == "frozen":
                for op in ("tsne", "umap"):
                    repair = load(directory/"records"/"fit"/(op+".json"))["repair"]
                    check_repair(repairs, op, repair)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
                tarfile.TarError, OverflowError) as exc:
            raise ValueError(f"{directory}: {exc}") from exc
        count = new[0]["allocation"]
        require(count not in allocations and job not in jobs, "Duplicate job or allocation")
        builds.add(build)
        allocations.add(count)
        jobs.add(job)
        dates.append(date)
        rows.extend(new)
    require(len(graphs) <= 1, "Inconsistent embedding graphs across allocations")
    require(len(builds) == 1 and min(dates) == run_date > "2026-12-11",
            "Mixed builds or invalid study date")
    for row in rows:
        row["run_date"] = run_date
    return sorted(rows, key=lambda row: row["allocation"])


def card_details(records, operation, config):
    """Relate monitor columns to CUDA ordinals before reporting activity."""
    order = vector(load(records/"fit/execution.json")["identities"])
    keys = [s.lower() for s in order]
    inventory = [x[0].lower() for x in load(records/"monitor/devices.json")]
    require(len(keys) == len(inventory) == len(set(keys)) and
            set(keys) == set(inventory), "Ambiguous device order")
    ids = config.get("gpu_identity")
    if ids is not None or operation == "umap" or (operation == "tsne" and len(order) > 1):
        require(ids is not None and all(isinstance(s, str) for s in vector(ids))
                and [s.lower() for s in vector(ids)] == keys, "Fit GPU UUID mismatch")
    stage = load(records/"monitor/resource-audit.json")["stages"][operation]
    peaks = stage["peak_per_GPU_MiB"]
    util = stage["mean_per_GPU_percent"]
    require(len(peaks) == len(util) == len(keys) and all(positive(v) for v in util),
            "Incomplete GPU activity record")
    return [dict(cuda=i, monitor_column=j, peak_mib=peaks[j], mean_percent=util[j])
            for i, j in enumerate(map(inventory.index, keys))]


def resource_record(directory):
    """Call only after the full allocation and archive have passed collect()."""
    import workspace_usage
    records = directory/"records"
    space = workspace_usage.audit(records, tuple(START))
    details = {}
    for op in START:
        fit = load(records/"fit"/(op+".json"))
        details[op] = dict(devices=card_details(records, op, fit["config"]),
                           process_io=storage_bytes(fit.get("storage_io")),
                           disk_samples=space[op] if space else None)
    return dict(job=load(directory/"job-status.json")["id"], methods=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--run-date", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resources", type=Path, help="Per-device and storage JSON")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        rows = collect(args.folders, args.source_sha256, args.run_date)
        if args.resources:
            require(args.resources.resolve() != args.output.resolve() and
                    not args.resources.exists(), "Expected a new resources path")
            details = [resource_record(d) for d in args.folders]
        with args.output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        if args.resources:
            with args.resources.open("x") as stream:
                json.dump(details, stream, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
