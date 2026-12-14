# Figure 4 native runtime recovery

The RTX PRO 6000 runtime targets compute capability 12.0. The later Blackwell overlay reuses the pinned R dependencies from the [original CPU build recipe](h200-spec.json).

| Component | Pinned identity |
|---|---|
| fastEmbedR | `f642d6c0058168ed99407828ad4cd9634967f27a` |
| faissR | `57f5dccfcbb174be611ac115f4c2c463d661df8a` |
| gpuinfo | `a1122acf1cdf59c2fb2e19283353f3231d85bde3` |
| CUDA image | `docker.io/rapidsai/base@sha256:dd61559021e5e843c421c787aefdeaca130c1e815d4a9b2267b61e3705e47707` |
| CPU build input archive, SHA-256 | `ce5d08c24ba489ce113ad963c5dc955b7787191c856957a3acf7fdd4f02812bb` |
| Runtime materializer, SHA-256 | `d178e841325c0996753414d54e8dbde9f9c7dc6c49d782ac51ac9effcadf37a9` |

The first CPU builds completed without durable runtime archives. The first recovery jobs failed during dependency installation because their machine-readable lock files lacked the explicit-file marker. Both logs showed libmamba interpreting a reported environment name as a package specification. The corrected specs reconstruct explicit locks from the same installed package URLs, retain the original cuFFT installation, and require equality with the prior resolved package lists before any R compilation. Local offline mamba dry runs admitted every locked runtime and compiler package.

| Architecture | Corrected CPU build job | Runtime prefix |
|---|---|---|
| RTX PRO 6000 | `6b1bb6367e960a4a6337ea32` | `build-blackwell-ce5d08c24ba4` |

The build publishes gzip-compressed runtime blocks in closed 16 MiB chunks. The workstation reads the published chunks back through the private bucket API, verifies the chunk and archive digests, and returns an acknowledgement that binds the raw archive to its exact job. The final receipt requires both the independently verified copy and a successful terminal CPU job. Each GPU run independently reassembles the exact archive and checks the installed native package checksums. The RTX CPU build spec has a guarded cost ceiling of USD 0.3667.

The publication fixtures exercise correct reassembly and rejection of a changed block, incorrect acknowledgement, and incompatible GPU architecture. The private runner API independently returned the exact build archive and consumer scripts.
