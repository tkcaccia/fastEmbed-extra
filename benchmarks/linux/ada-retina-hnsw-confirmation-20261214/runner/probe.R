args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
library(fastEmbedR)
pinned <- c("faissR", "fastEmbedR", "gpuinfo")
library_root <- "/opt/fer-ada-latest/library"
stopifnot(identical(unname(vapply(pinned, find.package, character(1L))),
                    file.path(library_root, pinned)))
for (package in pinned) {
    loadNamespace(package)
    dll <- getLoadedDLLs()[[package]][["path"]]
    expected <- file.path(library_root, package, "libs", paste0(package, ".so"))
    stopifnot(identical(dll, expected))
    digest <- sub(" .*", "", system2("sha256sum", dll, stdout = TRUE))
    stopifnot(length(digest) == 1L, grepl("^[0-9a-f]{64}$", digest))
    cat(package, dll, digest, sep = "\t", file = stdout())
    cat("\n")
}
