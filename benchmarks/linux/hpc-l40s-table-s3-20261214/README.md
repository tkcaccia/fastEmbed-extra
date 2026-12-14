# Table S3 resident CUDA replay

This offline recipe preserves the complete 11-input comparison from
`provenance/runs/20261125-jss-paired-cuda-quality-a1`.
The 44 displayed method–input cases each use seed 4, an excluded warmup
and five timed repetitions. There are 220 timed fits and 44 warmups.
The new allocation is one L40S and two physical CPU cores, with the same
128 GiB host request. The earlier campaign used four CPUs. Keep the
archived and new series separate. The historical 7,200-second method
budget remains. The prepared 2h15m Slurm envelope permits supervision,
cleanup and post-fit checking. Confirm that the actual Ada/L40S QOS and
administrator scope permit that wall clock before submitting.

Only the displayed public fastEmbedR t-SNE, fuzzy UMAP and direct cuML
t-SNE and UMAP calls are in this replay. Both timing boundaries start
with full host float32 input and end with the result on the host. KNN
and initialization are included. Input reads, layout export and
independent quality scoring are outside the timing. The separate R and
Python timing scopes stay visible. Two-dimensional t-SNE keeps
perplexity 30, PCA initialization and FFT repulsion, with 250 early
iterations and 750 further iterations. fastEmbedR retains compact
support 30. cuML retains its 90-neighbor support and its original
learning-rate policy. UMAP retains Euclidean rank-30 fuzzy graphs,
spectral initialization and package-defined epochs and minimum distance.
The CUDA fastEmbedR public call fixes the allocated logical device so
the host graph can pass through the package's duplicate-repair stage.
The worker records the returned repair metadata for each fit, including
an eligible scan that changes no rows. The observational hook is inside
the R call clock. If a current public route bypasses repair, the test
fails rather than substituting a different timed workflow.

`inputs.tsv` pins the exact older prepared inputs, full-source paths
and their archived fixed evaluation selections. The October archive hash
and the eleven small manifests were independently checked; the live Ada
stat snapshot confirms the original directories are present at the
expected extents. The later November comparator preparations have different
evaluation selections for some data sets. Keep the original October
payloads read-only and use the CPU seal below rather than staging a copy.

The archived FlowRepository cuML t-SNE result remains in
`historical-flowrepository-invalid-kl.json`. Its full 5,220,347-row
workflow had a median 853.9138335 s and returned fitted KL zero. The
independent fixed-sample KL was 2.2244737, which does not repair the fitted
objective. The fresh run records its own fitted KL and all attempted
repetitions. A completed computation with invalid fitted KL remains a
recorded scientific exclusion even when cleanup and sampled geometry pass.
A hardware or runtime failure stops the scheduler chain. A partial
method-budget run retains its observations and cannot qualify as a
five-repetition timing. The archived cohort did not invoke a one-hour
exception in any displayed cell.

## Checks and permitted execution

The [Ada verification record](cuda-build/ada-verification.md) links the
corrected builder and input verifier to their completed CPU jobs.

1. Re-resolve the official GitHub main commit for gpuinfo, faissR and
   fastEmbedR. Regenerate the source lock and its controls digest if
   any version advances. Create the three source archives with layout
   `source/PACKAGE` and a package digest file. Reuse the existing image
   builder in `cuda-build` with the audited original CUDA image as its
   base, retaining cuML 26.06. On Ada, use `cuda-build/build-s3.sbatch`
   with the absolute controls, source archive bundle and new image
   directory. It builds once, verifies native CUDA/package identities
   with CUDA hidden, checks the comparator version, and writes the CUDA
   image/digest and inventory receipts. Keep that image separate from
   the Ada bundled-Faiss CPU build. If the base cannot compile the
   current native stack, stop at the image build. The documented
   clinical and benchmark results do not qualify a different CUDA image.
2. Have Ada CPU job `freeze-original-inputs.sbatch CONTROLS OUTPUT_JSON`
   verify the historical row-order digest and hash the original
   float32/R/manifest files in place. The CPU audit also confirms the
   canonical R input decodes to exactly the float32 bytes loaded by the
   Python caller. No large file is hashed on the
   login node. The two CPU prerequisites run independently.
3. The project GPU pause and cleanup policy apply. An authorization
   receipt must link the administrator's scoped approval and the
   reviewed job-1632521 context disposition. The latest local November
   records mark the cleanup requirement as unresolved. The historical
   November user confirmation available locally was for resident KNN,
   with no administrator message attached, and is not a new approval
   for this full comparison. Use the documented physical pilot process
   after clearance. Qualify the same one-L40S image, two-core affinity,
   four workflow entry points and release of owned GPU contexts. A
   physical pilot receipt carries `status=verified`,
   `cleanup_verified=true`, `image_sha256`, and a map from each of the
   four method names to `cuda`.
4. Put the compiled `visible-gpus` peer with the staged controls.
   A small `launch-lock.json` in that same directory binds five verified
   `{"path": "...", "sha256": "..."}` objects under
   `cuda_runtime`, `original_inputs`, `administrator_approval`,
   `incident_cleanup`, and `physical_pilot`. The artifact records verify
   status when reviewed and are separate from the source checksums.
   Create a unique result root on project scratch. Review the offline
   commands without calling a scheduler.

   ```sh
   python3 -B cases.py /scratch/firenze/NN/S3/launch-lock.json /scratch/firenze/NN/S3-results
   ```

   Preview output uses symbolic job IDs. A later authorized operator
   assigns actual IDs and schedules each case after the prior case
   returns successfully, without arrays or overlapping GPU workloads.
   The worker also rechecks the prior job's terminal cleanup before
   touching the device. The executable is `run-cell.sbatch` with the
   sealed launch lock, unique result root and case number. Reruns go to
   new result roots. Scientific CPU scoring occurs only after the
   running CUDA context passes cleanup. The script retains data/shape
   and backend receipts, median-input repetition records, device UUID,
   sampled peak device memory, process peak RSS, complete-layout hash
   and sampled quality. Full layouts are read from node-local temporary
   output by the scorer and discarded from that area after the small
   verified evidence is retained. The workflows themselves remain
   resident.

No GPU fit or submission has taken place under this replay.
