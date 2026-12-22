library(testthat)
library(fastEmbedR)

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", grep("^--file=", args, value = TRUE))
stopifnot(length(script) == 1L)
here <- dirname(normalizePath(script, mustWork = TRUE))

test_that("the archived iris workflow runs against fastEmbedR", {
    example_env <- new.env(parent = globalenv())
    path <- file.path(here, "jss_manuscript.R")
    expect_silent(sys.source(path, envir = example_env))
    expect_s3_class(example_env$fit_tsne, "fastEmbedR_embedding")
    expect_s3_class(example_env$fit_umap, "fastEmbedR_embedding")
    expect_s3_class(example_env$knn, "fastEmbedR_knn")
    expect_s3_class(example_env$landmark_fit, "fastEmbedR_embedding")
})

test_that("the short CPU example returns both layouts", {
    example_env <- new.env(parent = globalenv())
    path <- file.path(here, "mloss_canonical_api.R")
    expect_silent(sys.source(path, envir = example_env))
    expect_equal(dim(example_env$layout_tsne), c(150L, 2L))
    expect_equal(dim(example_env$fit_umap$layout), c(150L, 2L))
})
