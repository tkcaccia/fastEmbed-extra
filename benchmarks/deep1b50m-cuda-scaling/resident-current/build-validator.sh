#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1")
test ! -e "$out"
build=$(mktemp -d)
cp "$here"/validate-{library,knn}.cpp "$build/"
cd "$build"
export PKG_CPPFLAGS="$(Rscript --vanilla -e 'Rcpp:::CxxFlags()')"
export PKG_CXXFLAGS=-fopenmp PKG_LIBS=-fopenmp
R CMD SHLIB -o "$out" validate-library.cpp
test -s "$out"
# Keep the worker free of dependencies on the build directory.
Rscript --vanilla - "$here" "$out" <<'RS'
args <- commandArgs(TRUE)
source(file.path(args[1L], "load-validator.R"))
check <- load_validator(args[2L])
n <- 129L
ids <- outer(seq_len(n) - 1L, seq_len(30L), function(a,b) (a+b) %% n + 1L)
d <- float::fl(matrix(rep(seq_len(30L), each = n), n))
stopifnot(check(ids, d, n, 30L, 2L))
ids[n, 30L] <- ids[n, 1L]
stopifnot(inherits(try(check(ids, d, n, 30L, 2L), silent=TRUE),"try-error"))
RS
