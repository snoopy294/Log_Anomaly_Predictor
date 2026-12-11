# R Integration Example
# ---------------------
# Streams events from R to the running detector API (python backend.py), one
# POST per event to /api/events/ingest. Events must follow event schema
# clean-v1 (GET /api/schema returns it, plus the event types the loaded
# bundle knows):
#   entity_id  the host being modelled (CICIDS: Destination IP)
#   event_type protocol + port class, e.g. TCP_WELL_KNOWN
#   dst_id     the peer (CICIDS: Source IP)
#   bytes      number >= 0
#   timestamp  ISO-8601, UTC if no offset
# Convert raw CICIDS CSVs first with cicids_into_clean.R or cicids_to_clean.py.

# Requirements:
# install.packages(c("httr", "jsonlite", "readr"))

library(httr)
library(jsonlite)
library(readr)

API_URL <- "http://localhost:5000/api"

ingest_events <- function(events) {
  schema <- content(GET(paste0(API_URL, "/schema")))
  if (!isTRUE(schema$model_loaded)) stop("the server has no detector bundle loaded")
  message("Bundle expects schema ", schema$bundle_event_schema,
          "; warm-up needs ", schema$seq_len, " prior events per entity")

  results <- vector("list", nrow(events))
  for (i in seq_len(nrow(events))) {
    row <- as.list(events[i, ])
    row$bytes <- as.numeric(row$bytes)
    response <- POST(paste0(API_URL, "/events/ingest"),
                     body = toJSON(row, auto_unbox = TRUE), content_type_json())
    body <- content(response)
    if (status_code(response) != 200) {
      stop("event ", i, " rejected (", status_code(response), "): ", body$error)
    }
    results[[i]] <- body
    if (!is.null(body$alert_id)) {
      message("ALERT ", body$alert_id, " for ", body$entity_id, ": score ",
              round(body$anomaly_score$score, 3), " >= ", round(body$anomaly_score$threshold, 3))
    }
  }
  invisible(results)
}

# Example: replay the synthetic sample (already in schema clean-v1).
events <- read_csv("data/train_data.csv", show_col_types = FALSE, n_max = 200)
events$timestamp <- format(events$timestamp, "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
ingest_events(events[, c("timestamp", "entity_id", "event_type", "dst_id", "bytes")])
