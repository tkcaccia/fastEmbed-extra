# Ada resident CPU scaling publication consumer

This consumer generates the timing and host-RSS fragments for the resident
CPU scaling tables once the Ada sweep has terminal receipts. The tables
currently appear as Supplementary Tables S7 and S8 under the stable LaTeX
labels `tab:scale-tsne` and `tab:scale-umap`. The fragments retain their
source filenames `supplement-s9.tex` and `supplement-s10.tex` and the two
nine-column panels for 1, 2, 4, 8, 12, 16, 24, 32 and 40 bound physical cores.

The driver pins the exact scheduler and summarizer code,
the native-worker audit, graph preparation job 1758350, verified Ada
CPU source revisions at launch and expected base image. It reconciles all 216
array submissions with 648 individual scheduler task identities
and the retained application receipts. The live first windows
cannot satisfy this contract.

Use the complete terminal accounting exported by the existing
`ada_accounting.py` on Ada and an intact archive of the compact run
receipts. The renderer takes the sealed `sweep/controls`, `sweep`
and a fresh result directory. Its inputs include the prepared graph
registry, source lock, runtime binding, submission ledger, each
data set's `slurm-raw.tsv`, and the exact per-fit metadata read by
`summarize-ada-sweep.py` and the worker auditor. Graph, coordinate,
feature, overlay and container payloads are unnecessary.

```bash
python3 -B publication/render.py \
  /path/to/sweep/controls /path/to/sweep /path/to/new-final-render
```

The primary outputs are `supplement-s9.tex` and `supplement-s10.tex`.
The timing column is the full embedding from saved-neighbor access
through fit return, excluding prior KNN search. Peak host RSS is the
process high-water mark at fit return, reported in GiB. Whole-process
RSS and per-seed quality remain in the accompanying case CSV.

- A standard cell needs three passing matched seeds. This verifies
  identical input, graph, image, CPU model, runtime and native team.
- A dagger identifies the single verified seed-42 fit above one hour
  with two explicit scheduler- and application-closed repeat skips.
- An asterisk identifies an observed optimizer team smaller than the
  physical binding on a small input. Above 50,000 rows, an incorrect
  native worker count rejects the publication run. Replace the
  historical caption text about every 40-core UMAP arm using 32
  workers with the new measured interpretation in
  `caption-notes.tex`.
- For a terminal failure or heterogeneous repeated fits, the table
  shows a marked dash. Its exact disposition is retained in
  `medians-and-dispositions.csv`. A pending, unsubmitted or
  uncollected cell aborts the entire render, leaving no table output.
- `publication-audit.json` records the actual CPU models, source
  identities and all graph lineage. Five graph objects differ from
  the original table, with unchanged feature cohorts and explicit
  original, alternate or rebuilt provenance. Use the actual CPU
  model list before retaining the old fixed-hardware caption.

From the parent benchmark directory, run `python3 -B publication/test_render.py`
for the offline 648-case fixture. It
covers full panels, single long fits, small effective teams,
terminal failures and mixed hardware, and rejects a live or missing
task, incorrect large optimizer team, incorrect base image,
wrong input identity and invalid repeat skip. This capsule did not
render a manuscript from the still-running Ada fits.
