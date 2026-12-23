#include <R.h>
#include <Rinternals.h>
SEXP audit_batch(SEXP ids, SEXP dist, SEXP rows, SEXP size) {
    int n = asInteger(rows), ref = asInteger(size);
    if (TYPEOF(ids)!=INTSXP || TYPEOF(dist)!=REALSXP ||
        nrows(ids)!=n || nrows(dist)!=n || ncols(ids)!=31 || ncols(dist)!=31)
        error("Unexpected CAGRA output shape");
    const int *x=INTEGER(ids);
    const double *d=REAL(dist);
    unsigned unordered=0;
    for (int r=0;r<n;++r) {
        int seen[31];
        for (int j=0;j<31;++j) {
            int at=j*n+r, id=x[at];
            if (id<1 || id>ref || !R_FINITE(d[at]) || d[at]<0)
                error("Invalid CAGRA result");
            for (int z=0;z<j;++z)
                if (seen[z]==id) error("Repeated CAGRA neighbor");
            seen[j]=id;
            unordered += (j>0 && d[at] < d[at-n]);
        }
    }
    return ScalarInteger((int)unordered);
}
