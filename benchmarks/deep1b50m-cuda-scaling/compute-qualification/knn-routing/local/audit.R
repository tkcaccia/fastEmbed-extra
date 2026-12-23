# Independent recall check from retained global IDs, without loading faissR.
args <- commandArgs(TRUE)
stopifnot(length(args)==2L)
record <- readRDS(args[1L])
q <- readBin(file.path(args[2L],"q.i32"), integer(), 1536L) + 1L
gold <- matrix(readBin(file.path(args[2L],"gold.i32"), integer(), 1536L*30L),
    nrow=1536L,byrow=TRUE) + 1L
stopifnot(identical(record$queries, q), length(record$receipts)==4L,
    all(gold>=1L & gold<=1000000L), all(gold!=q))
for (arm in c("all_shards","adaptive","masked_replay")) {
    result <- record[[arm]]
    ids <- result$ids
    stopifnot(identical(dim(ids),dim(gold)), all(is.finite(ids)),
        all(ids>=1L & ids<=1000000L), all(ids!=q))
    hits <- vapply(seq_along(q), function(i) {
        stopifnot(!anyDuplicated(ids[i,]), !anyDuplicated(gold[i,]))
        length(intersect(ids[i,],gold[i,]))
    }, integer(1))
    scores <- c(screen=mean(hits[1:512])/30,heldout=mean(hits[513:1536])/30)
    stopifnot(identical(hits,result$hits), identical(scores,result$recall),
        identical(all(scores>0.99),result$passed))
    print(list(arm=arm, screen_hits=sum(head(hits,512L)),
        heldout_hits=sum(tail(hits,1024L)), recall=scores))
}
stat <- function(name) sum(vapply(record$receipts,
    function(r) as.double(r[[name]]),numeric(1)))
stopifnot(stat("ref")==1e6, stat("visits")<=6144)
cat("Same candidate IDs from physical and replayed routing:",
    identical(record$adaptive$ids,record$masked_replay$ids),"\n")
print(c(submitted=stat("visits"), skipped_fraction=1-stat("visits")/6144,
    build_s=stat("build_seconds"),all_queries_s=stat("all_s"),
    routed_queries_s=stat("routed_s"),changed_shard_ids=stat("changed_ids")))
if (!is.null(record$receipts[[1L]]$full_work)) {
    full <- function(route, field) vapply(record$receipts,
        function(r) as.double(r$full_work[[route]][[field]]),numeric(1))
    mask <- readBin(file.path(args[2L],"4-counts.i32"),integer(),8L)
    complete <- full("allrows","rows")
    routed <- full("routed","rows")
    stopifnot(all(complete==1000000L),all(abs(routed-mask[5:8])<=1L),
        all(full("allrows","calls")==245L),all(full("routed","calls")<=245L),
        sum(mask[1:4])==1000000L,vapply(record$receipts,
            function(r) r$ref,numeric(1))==mask[1:4])
    a <- full("allrows","elapsed")
    b <- full("routed","elapsed")
    all_wall <- full("allrows","wall")
    routed_wall <- full("routed","wall")
    stopifnot(all(all_wall+1e-6>=a),all(routed_wall+1e-6>=b))
    print(data.frame(shard=0:3, complete, routed, exhaustive_s=a,
        adaptive_s=b, all_wall, routed_wall))
    print(c(edges_examined_by_validator=31*sum(complete+routed),
        skipped_fraction=1-sum(routed)/sum(complete),
        query_only_speedup=sum(a)/sum(b),
        including_build=(sum(a)+stat("build_seconds"))/
            (sum(b)+stat("build_seconds")),
        unordered= sum(full("allrows","unordered")+full("routed","unordered"))))
}
