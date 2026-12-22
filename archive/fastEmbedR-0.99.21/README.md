# Historical fastEmbedR examples and development notes

These materials were previously in the [fastEmbedR source tree][source].
The directory name identifies the package snapshot from which the files
were moved. Individual measurements include older versions and protocols.
The [benchmark index](../../benchmarks/README.md) is the source for the
manuscript results. The [worked example][flow18] uses flow18.

## Small CPU examples

The two iris scripts use the installed fastEmbedR package and the data
bundled with R. To check both scripts, install testthat and run this
command from the root of the companion repository.

```sh
Rscript --vanilla archive/fastEmbedR-0.99.21/examples/check-examples.R
```

- [Iris workflow](examples/jss_manuscript.R) covers matrix and shared-graph
  fits, PCA initialization and landmark projection.
- [Short API example](examples/mloss_canonical_api.R) checks that CPU results
  identify the requested backend.

## Historical evidence

- [MNIST results and figures](mnist.md) include the source tables and system
  descriptions. [Earlier MNIST comparisons](BENCHMARK_SUMMARY.md) used a
  different protocol and software versions.
- [Backend experiments](backend-performance-engineering.md) include negative
  results. The [large-data assessment](experimental-massive-assessment.md)
  records experiments with internal interfaces.
- [Benchmark definitions](benchmarks.md) and the
  [recording protocol](reproducibility.md) document the earlier comparisons.
- [Bioconductor review notes](bioconductor.md) describe checks of older
  source versions. They do not establish the current release status.

In these notes, references to local paths and the former
`fastEmbedR-extra` repository identify the historical environment.
Superseded launcher commands and obsolete navigation links have been
removed. The original documents remain accessible in the package snapshot.
The figure files and measurement tables are unchanged.

[source]: https://github.com/tkcaccia/fastEmbedR/tree/eb9e22c154e5b6934d7fde37cd49ad968c89396c
[flow18]: ../../benchmarks/worked-example-flow18/README.md
