args <- commandArgs(TRUE)
stopifnot(length(args)==3L, !file.exists(args[3L]))
root <- args[1L]
scratch <- args[2L]
m <- 1536L
q <- readBin(file.path(root,"q.i32"), integer(), m) + 1L
gold <- matrix(readBin(file.path(root,"gold.i32"), integer(), m*30L),
    nrow=m, byrow=TRUE) + 1L
masks <- readBin(file.path(scratch,"masks"), integer(), 1000000L,
    size=1L, signed=FALSE)[q]
stopifnot(!anyDuplicated(q), all(masks>0L), ncol(gold)==30L)
spec <- function(name) {
    path <- file.path(scratch, name)
    rows <- file.size(path) / 384
    stopifnot(rows>0,rows==floor(rows))
    list(path=path, format="f32", nrow=rows, ncol=96L)
}
shard <- function(j) {
    ref <- spec(paste0(j,".ref"))
    ids <- readBin(file.path(scratch,paste0(j,".map")),integer(),ref$nrow)+1L
    keep <- which(bitwAnd(masks,bitwShiftL(1L,j))!=0L)
    object <- faissR:::file_cagra_build_cpp(ref,30L,4096L,8*1024^3,
        4L,384L,TRUE,64L,128L)
    on.exit(faissR:::file_cagra_release_cpp(object$pointer))
    stopifnot(object$backend_used=="cuda_cuvs_cagra_file",
        object$graph_degree==64L,object$intermediate_graph_degree==128L,
        object$nn_descent_niter==20L, object$query_batch_rows==4096L)
    search <- function(name, rows) {
        src <- spec(name)
        stopifnot(src$nrow==length(rows))
        t <- proc.time()[[3L]]
        z <- faissR:::file_cagra_query_cpp(object$pointer,src,1L,length(rows))
        elapsed <- proc.time()[[3L]]-t
        stopifnot(z$index_reused, z$backend_used=="cuda_cuvs_cagra_file_query",
            z$search_width==4L, z$search_queue==384L, !z$exact,
            identical(dim(z$indices),c(length(rows),31L)),
            all(is.finite(z$distances)),all(z$distances>=0),
            all(z$indices>0L & z$indices<=length(ids)))
        mat <- matrix(NA_integer_,m,31L)
        d <- matrix(Inf,m,31L)
        mat[rows,] <- ids[z$indices]
        d[rows,] <- z$distances
        list(ids=mat,d=d,elapsed=elapsed)
    }
    if (j%%2==0L) allrows <- search("queries",seq_len(m))
    routed <- search(paste0(j,".query"),keep)
    if (j%%2==1L) allrows <- search("queries",seq_len(m))
    masked <- allrows
    masked$ids[-keep,] <- NA_integer_
    masked$d[-keep,] <- Inf
    receipt <- object[setdiff(names(object),"pointer")]
    receipt$rank <- j
    receipt$ref <- length(ids)
    receipt$visits <- length(keep)
    receipt$all_s <- allrows$elapsed
    receipt$routed_s <- routed$elapsed
    receipt$changed_ids <- sum(routed$ids[keep,]!=allrows$ids[keep,])
    print(receipt)
    list(allrows=allrows,adaptive=routed,masked=masked,receipt=receipt)
}
score <- function(shards, arm) {
    ids <- do.call(cbind,lapply(shards,function(s) s[[arm]]$ids))
    d <- do.call(cbind,lapply(shards,function(s) s[[arm]]$d))
    found <- t(vapply(seq_len(m),function(i) {
        use <- which(is.finite(d[i,]) & ids[i,]!=q[i])
        sorted <- order(d[i,use],ids[i,use],method="radix")
        best <- unique(ids[i,use[sorted]])[seq_len(30L)]
        stopifnot(!anyNA(best))
        best
    },integer(30L)))
    hits <- vapply(seq_len(m),function(i)
        sum(gold[i,] %in% found[i,]),integer(1))
    split <- c(screen=mean(head(hits,512L))/30,heldout=mean(tail(hits,1024L))/30)
    print(list(arm=arm,recall=split))
    list(recall=split,hits=hits,ids=found,passed=all(split>0.99))
}
shards <- lapply(0:3,shard)
result <- list(all_shards=score(shards,"allrows"),adaptive=score(shards,"adaptive"),
    masked_replay=score(shards,"masked"),receipts=lapply(shards,"[[","receipt"),
    version=as.character(packageVersion("faissR")),queries=q)
saveRDS(result,args[3L])
stopifnot(result$all_shards$passed,result$adaptive$passed)
