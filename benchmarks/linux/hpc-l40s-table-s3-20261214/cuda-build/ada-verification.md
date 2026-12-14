# Ada prerequisite verification for Table S3

Ada job `1758626` built and verified the CUDA image on 14 December 2026.
It completed in 1,586 seconds with exit code `0:0`. Slurm granted four
CPU cores, and each of the two compute steps used two cores. The job
requested and allocated zero GPUs. Both steps completed successfully.
The image has mode `0444`, contains 8,896,212,992 bytes, and has the
compute-verified SHA-256
`1bf1642d8ea230f07cbaa18a531a0bb1fc0cc8cced9ce0145d84e6d789316abe`.

The CPU smoke and runtime checks confirmed the three package commits in
`source-lock.tsv`, cuML 26.6.0, and linkage to cuVS and NCCL. The job
compiled the device inventory probe and sealed its checksum. Physical
L40S qualification remains a separate step under the launch policy.

An earlier CPU build, `1758592`, installed the same packages and failed
while removing its source tree on NFS. The published definition moves
that cleanup to the parent container shell after the package installer
has exited. The build job's original controls manifest has SHA-256
`308761a6fcf88b2e79215b82731959942c12e883d6a8f3d837c3c1e9e51b8565`.

Ada job `1758598` separately verified the original row order and exact
R-to-float32 equivalence on all eleven inputs. Its compact input receipt
has SHA-256
`7cbe3871f1f168dfefefbe881c67e44b72af77ed191b23b193d53b2ca3d1603a`.
The published input verifier explicitly attaches `float`, as the
successful input job did, so the float32 methods are available when it
decodes an archived input.
