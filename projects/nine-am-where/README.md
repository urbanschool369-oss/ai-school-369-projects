# 9 AM where

Author: Shekar Kaki

Layer by Layer, Edition 8 lab (AI School 369).

20 planted booking requests, all for 9:00 AM on 2026-12-22, each with a known intended IANA time zone. Three policies are scored: assume the agent's zone, infer from the saved profile zone, and an instant contract (wall time plus IANA zone, stored as UTC).

Run it:

```bash
python3 main.py
```

Deterministic, standard library only, no language model. The requests are planted, so the numbers are mechanism numbers, not a benchmark.
