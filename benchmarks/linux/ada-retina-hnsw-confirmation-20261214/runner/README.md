# Paired Ada Retina public workflow confirmation

Run this one 25-minute, 8 GiB CPU allocation only after verifying job 1758504
and its sealed screen. The prerequisite reporter confirms 11.982 to 6.202 s
for the adaptive KNN, with strict native guard and independent recall. This
follow-up measures the effect in the full public calls separately.

- Cases use the A3 Retina 44,808 by 50 feature matrix, rank 30, original
  512 nonpilot exact queries and original 2,000 scoring rows. Run t-SNE
  with A3's PCA start and 250 early plus 750 normal iterations. Run fuzzy and
  binary UMAP separately, each using its original spectral initialization
  policy and 200 epochs. Every call computes its own internal KNN.
- Measure three fresh pairs per method, seeds 42–44, with alternating arm order
  split by method and seed as specified in `plan.tsv`. Run all calls on one
  Slurm compute step with four distinct physical Xeon Gold 6442Y cores.
- Reuse A3 controls, policies, image and overlay without copying them. The
  completed KNN job cleaned its private installed package. Rebuild only its
  exact CPU faissR source once in owning node-local scratch. In the candidate
  container bind the one installed package read-only over the same path;
  verify this mount and unchanged fastEmbedR/gpuinfo identities before
  running any timed phase. Use the original comparator and validators as-is.
- Separate the exact public fit timer and native HNSW phases from GNU time RSS.
  Validate complete finite two-column coordinates and frozen row order before
  retaining compact layout receipt, sample and metrics. Preserve adverse
  outcomes. Node-local full coordinates are removed after auditing.
- The screen requires all nine candidate layouts and same-fit graph checks
  to pass, including the strict native guard and recall of at least 0.99 in
  each nonpilot half. For each method require at least 1.20× median complete
  KNN speedup, reduced median public fit time, and paired median trustworthiness
  and preservation differences within 0.01 absolute. The report labels
  a missed performance or quality threshold `no_default`. A scientific screen
  pass is distinct from whether the executor and validators completed.
- Historical A3 medians of 39.791 s, 24.102 s and 47.425 s are context. A3
  historical arm quality ranges were less than 0.007. The fresh matched
  controls are the comparison. Stay on the locked A3 runtime for both arms and
  record candidate lineage independently. This is an isolated Retina result.

## Submit only the staged capsule

`remote` is a new project-owned directory containing the files named in
`SHA256SUMS` and that checksum file. The other paths are already existing
read-only inputs on Ada.

```bash
sbatch --parsable --output="$remote/slurm-%j.log" "$remote/run.sbatch" "$remote"
```

After job accounting closes, verify `job-JOB/terminal.tsv`, the owning
Slurm numeric step's status, the read-back `results.sha256` and the full
`comparison.json`. The published terminal attests receipt integrity
separately from the explicit `promotion_screen` verdict. Stage hashes and
local fixture are recorded below. No scheduler commands were run in preparing
this capsule.

## Retry provenance

Job 1758515 exited during the checksum checks before compiling or running
any fit. The three other top-level checks all passed. The unchanged A3
deployment added the authenticated `runtime-binding.tsv` line to the
locally archived checksum manifest. Its digest is
`3b87dcaee0a3e003c2ba0a9a7c5bd420c3d2dbefecc8e3b0607014713edf079f`.
The retained copy is exactly the previous 20 lines and the single
binding addition. This retry requires that exact manifest and verifies
all 21 files it lists. A3 scientific code, recipes and fixtures are
unchanged. The original failed job and capsule remain separate.
