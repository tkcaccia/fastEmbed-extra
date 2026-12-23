// Standalone R entry point for the prebuilt benchmark worker.
// No compiler is needed in the GPU job.
#include "validate-knn.cpp"

RcppExport SEXP fer_check_neighbors(SEXP ids, SEXP distances, SEXP n,
                                     SEXP k, SEXP threads) {
    BEGIN_RCPP
    return Rcpp::wrap(validate_resident_knn_cpp(ids, distances,
        Rcpp::as<int>(n), Rcpp::as<int>(k), Rcpp::as<int>(threads)));
    END_RCPP
}
