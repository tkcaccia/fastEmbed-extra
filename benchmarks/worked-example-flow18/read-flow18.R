# Read the checksum-pinned flow18 FCS in bounded, consecutive blocks.
read_flow18_example <- function(directory = tempdir()) {
    fcs <- download_verified_figshare("17865887", "flow18_annotated.fcs",
        104005051, "ce53f2d3759ced37595b21c9130396a5", directory)
    dictionary <- download_verified_figshare("22522529",
        "class_description_flow.csv", 336,
        "4e4ae60b6bd89eb68c6eaef666c09c0e", directory)

    classes <- utils::read.csv(dictionary, fileEncoding = "UTF-8-BOM",
        check.names = FALSE)
    stopifnot(identical(names(classes), c("flow18 subset", "class")),
        identical(sort(classes$class), 1:16))

    total <- 1000021L
    rows <- as.integer(seq.int(1L, total, length.out = 8000L))
    # Physical FCS positions in the order of the published opt-SNE CSV.
    markers <- c(2:5, 7L, 10L, 13:14, 16L, 23:24)
    class_column <- 26L
    x <- matrix(NA_real_, nrow = length(rows), ncol = length(markers))
    label_id <- rep(NA_integer_, length(rows))

    input <- file(fcs, "rb")
    on.exit(close(input), add = TRUE)
    # This verified file stores 26 big-endian float32 fields per event
    # and its DATA segment begins at byte offset 2867.
    seek(input, 2867L, origin = "start")
    block_rows <- 8192L
    for (start in seq.int(1L, total, by = block_rows)) {
        size <- min(block_rows, total - start + 1L)
        vals <- readBin(input, "numeric", n = size * 26L, size = 4L,
            endian = "big")
        stopifnot(length(vals) == size * 26L)
        block <- matrix(vals, nrow = 26L, ncol = size)
        selected <- which(rows >= start & rows < start + size)
        columns <- rows[selected] - start + 1L
        x[selected, ] <- t(block[markers, columns, drop = FALSE])
        labels <- block[class_column, columns]
        stopifnot(all(labels %in% classes$class))
        label_id[selected] <- as.integer(labels)
    }
    stopifnot(all(is.finite(x)), identical(sort(unique(label_id)), 1:16))

    classes <- classes[order(classes$class), c("class", "flow18 subset")]
    names(classes) <- c("class", "label")
    list(features = x, label_id = label_id, classes = classes)
}
