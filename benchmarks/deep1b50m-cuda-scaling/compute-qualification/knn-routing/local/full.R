args <- commandArgs(TRUE)
stopifnot(length(args)==4L || (length(args)==5L && args[5L]=="--two"),
    !file.exists(args[4L]))
groups <- if (length(args)==5L) 2L else 4L
degree <- if (groups==2L) 32L else 64L
root <- args[1L]
scratch <- args[2L]
streams <- args[3L]
dyn.load(file.path(streams,"validate.so"))
n <- 1000000L
slots <- integer(n)
m <- 1536L
q <- readBin(file.path(root,"q.i32"), integer(), m) + 1L
gold <- matrix(readBin(file.path(root,"gold.i32"), integer(), m*30L),
    nrow=m, byrow=TRUE) + 1L
slots[q] <- seq_along(q)
full_mask <- readBin(file.path(scratch,"masks"), integer(), 1000000L,
    size=1L, signed=FALSE)
masks <- full_mask[q]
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
        4L,384L,TRUE,degree,2L*degree)
    on.exit(faissR:::file_cagra_release_cpp(object$pointer))
    stopifnot(object$backend_used=="cuda_cuvs_cagra_file",
        object$graph_degree==degree,object$intermediate_graph_degree==2L*degree,
        object$nn_descent_niter==20L, object$query_batch_rows==4096L)
    search <- function(adaptive) {
        filename <- if (adaptive) paste0(j,".queries") else "all.queries"
        path <- file.path(streams,filename)
        nr <- file.size(path)/384
        src <- list(path=path,format="f32",nrow=nr,ncol=96L)
        flag <- bitwShiftL(1L,j)
        selected <- if (adaptive) bitwAnd(full_mask,flag)!=0L else rep(TRUE,n)
        stopifnot(nr==sum(selected))
        pos <- 1L
        mat <- matrix(NA_integer_,m,31L)
        d <- matrix(Inf,m,31L)
        elapsed <- 0
        unordered <- 0
        seen <- logical(m)
        calls <- 0L
        total <- proc.time()[[3L]]
        for (first in seq.int(1L,n,4096L)) {
            batch <- seq.int(first,min(n,first+4095L))
            rows <- batch[selected[batch]]
            count <- length(rows)
            if (count==0L) next
            t <- proc.time()[[3L]]
            z <- faissR:::file_cagra_query_cpp(object$pointer,src,pos,count)
            elapsed <- elapsed + (proc.time()[[3L]]-t)
            stopifnot(z$index_reused,z$search_width==4L,z$search_queue==384L,
                !z$exact,z$backend_used=="cuda_cuvs_cagra_file_query")
            unordered <- unordered + .Call("audit_batch",z$indices,z$distances,
                count,length(ids))
            match <- slots[rows]
            use <- which(match>0L)
            if (length(use)) {
                ix <- match[use]
                stopifnot(!any(seen[ix]))
                seen[ix] <- TRUE
                mat[ix,] <- ids[z$indices[use,,drop=FALSE]]
                d[ix,] <- z$distances[use,,drop=FALSE]
            }
            pos <- pos+count
            calls <- calls+1L
        }
        elapsed_total <- proc.time()[[3L]]-total
        stopifnot(pos==nr+1,identical(seen,selected[q]))
        print(list(shard=j,adaptive=adaptive,rows=nr,search=elapsed,
            validated=elapsed_total,calls=calls,unordered=unordered))
        list(ids=mat,d=d,elapsed=elapsed,rows=nr,calls=calls,
            wall=elapsed_total,unordered=unordered)
    }
    if (j%%2==0L) allrows <- search(FALSE)
    routed <- search(TRUE)
    if (j%%2==1L) allrows <- search(FALSE)
    masked <- allrows
    masked$ids[-keep,] <- NA_integer_
    masked$d[-keep,] <- Inf
    receipt <- object[setdiff(names(object),"pointer")]
    receipt$rank <- j
    receipt$ref <- length(ids)
    receipt$visits <- length(keep)
    receipt$full_work <- lapply(list(allrows=allrows,routed=routed),
        function(s) s[c("rows","calls","elapsed","wall","unordered")])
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
shards <- lapply(seq_len(groups)-1L,shard)
result <- list(all_shards=score(shards,"allrows"),adaptive=score(shards,"adaptive"),
    masked_replay=score(shards,"masked"),receipts=lapply(shards,"[[","receipt"),
    version=as.character(packageVersion("faissR")),queries=q)
saveRDS(result,args[4L])
stopifnot(result$all_shards$passed,result$adaptive$passed)
