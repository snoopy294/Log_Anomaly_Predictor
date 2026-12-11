#!/usr/bin/env Rscript

# -----------------------------------------------------------------------------
# Event schema clean-v1 (see preprocessing.py, the single definition).
#
# This is an optional R port of cicids_to_clean.py and must produce the same
# events: entity_id = Destination IP (the service whose behaviour is
# modelled), dst_id = Source IP (its peer). Source-keyed entities are useless
# for CICIDS because DoS/DDoS/PortScan sources have almost no benign history.
# tests/test_cicids_to_clean.py checks the two converters agree.
# -----------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(optparse)
  library(readr)
  library(dplyr)
  library(stringr)
  library(lubridate)
})

event_type_from_proto_dport <- function(proto, dport) {
  proto_s <- toupper(str_trim(as.character(proto)))
  
  base <- if (proto_s %in% c("6", "TCP")) {
    "TCP"
  } else if (proto_s %in% c("17", "UDP")) {
    "UDP"
  } else {
    return("P0_WELL_KNOWN")  # force exactly your 7 types
  }
  
  p <- suppressWarnings(as.integer(dport))
  if (is.na(p)) return(paste0(base, "_REGISTERED"))
  
  if (p >= 0 && p <= 1023) {
    paste0(base, "_WELL_KNOWN")
  } else if (p <= 49151) {
    paste0(base, "_REGISTERED")
  } else {
    paste0(base, "_EPHEMERAL")
  }
}


parse_timestamp_utc <- function(x) {
  # CICIDS looks like "4/7/2017 8:54" or "04/07/2017 08:54:00" (day first:
  # 4 July 2017). Month-first orders would misread it, so they are not tried.
  t <- suppressWarnings(parse_date_time(
    x,
    orders = c("dmy HMS", "dmy HM", "Ymd HMS", "Ymd HM"),
    tz = "UTC"
  ))
  t <- force_tz(as.POSIXct(t), tzone = "UTC")
  # CICIDS2017 writes a 12-hour clock with no AM/PM marker, and the capture
  # runs roughly 08:00-17:00, so 1:00-7:59 are afternoon times.
  afternoon <- !is.na(t) & hour(t) >= 1 & hour(t) <= 7
  t[afternoon] <- t[afternoon] + hours(12)
  t
}

option_list <- list(
  make_option(c("-i", "--in_csv"), type = "character", help = "Input CICIDS/ISCX CSV (e.g., Tuesday-WorkingHours...)"),
  make_option(c("-o", "--out_csv"), type = "character", help = "Output CSV in model schema"),
  make_option(c("--verbose"), action = "store_true", default = FALSE, help = "Print some diagnostics")
)

opt <- parse_args(OptionParser(option_list = option_list))

if (is.null(opt$in_csv) || is.null(opt$out_csv)) {
  cat("ERROR: You must pass --in_csv and --out_csv\n", file = stderr())
  quit(status = 2)
}

# Read CSV (CICIDS files can be big; readr is faster)
df <- read_csv(opt$in_csv, show_col_types = FALSE, progress = FALSE)

# Trim column names (your file has leading spaces like ' Source IP')
names(df) <- str_trim(names(df))

required <- c("Timestamp", "Source IP", "Destination IP", "Destination Port", "Protocol")
missing <- setdiff(required, names(df))
if (length(missing) > 0) {
  cat("ERROR: Missing required columns after trimming names:\n", paste(missing, collapse = ", "), "\n", file = stderr())
  quit(status = 2)
}

# Trim key string cols
df <- df %>%
  mutate(
    `Source IP` = str_trim(as.character(`Source IP`)),
    `Destination IP` = str_trim(as.character(`Destination IP`)),
    Label = if ("Label" %in% names(df)) str_trim(as.character(Label)) else ""
  )

# Compute bytes using best available approximation
bytes <- NULL
if (all(c("Total Length of Fwd Packets", "Total Length of Bwd Packets") %in% names(df))) {
  bytes <- suppressWarnings(as.numeric(df$`Total Length of Fwd Packets`)) +
    suppressWarnings(as.numeric(df$`Total Length of Bwd Packets`))
} else if (all(c("Subflow Fwd Bytes", "Subflow Bwd Bytes") %in% names(df))) {
  bytes <- suppressWarnings(as.numeric(df$`Subflow Fwd Bytes`)) +
    suppressWarnings(as.numeric(df$`Subflow Bwd Bytes`))
} else {
  bytes <- rep(0, nrow(df))
}
bytes[is.na(bytes)] <- 0

out <- tibble(
  timestamp = parse_timestamp_utc(df$Timestamp),
  # Schema clean-v1: the entity is the destination host, its peer the source.
  entity_id = as.character(df$`Destination IP`),
  event_type = mapply(event_type_from_proto_dport, df$Protocol, df$`Destination Port`),
  dst_id = as.character(df$`Source IP`),
  bytes = as.numeric(bytes),
  Label = if ("Label" %in% names(df)) as.character(df$Label) else ""
) %>%
  filter(!is.na(timestamp), !is.na(entity_id), !is.na(event_type))

# Write as ISO-8601 UTC for your Python parser
out <- out %>% mutate(timestamp = format(timestamp, "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"))

write_csv(out, opt$out_csv)

if (opt$verbose) {
  cat("Wrote:", opt$out_csv, "\n")
  cat("Rows:", nrow(out), "Cols:", ncol(out), "\n")
  cat("Unique entities:", n_distinct(out$entity_id), "\n")
  cat("Event types preview:\n")
  print(head(sort(unique(out$event_type)), 10))
  cat("Label counts (top):\n")
  print(head(sort(table(out$Label), decreasing = TRUE), 10))
}
