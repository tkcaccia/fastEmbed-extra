# Download one of the two processed opt-SNE marker tables from Figshare.
download_optsne_data <- function(dataset = c("flow18", "mass41"),
                                 directory = tempdir()) {
    dataset <- match.arg(dataset)
    file <- switch(dataset,
        flow18 = list(id = "17865890", bytes = 100182061,
            md5 = "6d8e90a70b813d9ba2b5e86de3572b27"),
        mass41 = list(id = "17865896", bytes = 125049619,
            md5 = "d05f21f5b49f9fab17a61ead37042f50"))
    name <- paste0(dataset, "_for_optsne.csv")
    download_verified_figshare(file$id, name, file$bytes, file$md5, directory)
}

download_verified_figshare <- function(id, name, bytes, md5, directory) {
    if (!dir.exists(directory) && !dir.create(directory, recursive = TRUE)) {
        stop("Cannot create the dataset download directory.", call. = FALSE)
    }
    directory <- normalizePath(directory, mustWork = TRUE)
    output <- file.path(directory, name)
    valid <- function(path) {
        !dir.exists(path) && isTRUE(file.size(path) == bytes) &&
            identical(unname(tools::md5sum(path)), md5)
    }
    if (file.exists(output)) {
        if (!valid(output)) {
            stop("The cached dataset failed verification. Use a new directory.",
                call. = FALSE)
        }
        return(output)
    }

    partial <- tempfile(pattern = paste0(name, "-"), tmpdir = directory)
    on.exit(unlink(partial), add = TRUE)
    old <- options(timeout = max(600, getOption("timeout")))
    on.exit(options(old), add = TRUE)
    url <- paste0("https://ndownloader.figshare.com/files/", id)
    status <- utils::download.file(url, partial, mode = "wb", quiet = TRUE)
    if (status != 0L || !valid(partial)) {
        stop("The Figshare download failed its size or checksum check.",
            call. = FALSE)
    }
    if (!file.rename(partial, output)) {
        stop("Cannot save the verified dataset.", call. = FALSE)
    }
    output
}
