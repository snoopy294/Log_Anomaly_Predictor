**Superseded on Dec 15, 2026 by `EVALUATION_PROTOCOL.md`.** The criterion below cannot discriminate: attacks are 29% of test rows, so top-1% recall is capped at 3.18% for any score. Kept as the record of what the first exploratory run used.

For the exploratory seed 42 comparison, rank eligible July 5–7 flows by descending
score, breaking ties by stable input order. Review the first floor(0.01 × N) flows
before cooldown. Retain the Transformer if it improves attack recall by at least
one absolute percentage point over behavior alone. Otherwise prefer behavior
for the next evaluation. Deployment thresholds use the July 4 benign 99th
percentile. No release is promoted from these previously examined labels.
