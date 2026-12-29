# Retry without double charge

Author: Shekar Kaki

Layer by Layer, Edition 9 lab (AI School 369).

20 planted payment orders. For 8 of them the first charge succeeds on the server but the response is lost, so the agent sees a timeout and retries. Three policies face the same orders: naive retry, an idempotency key reused on every retry, and the key plus a payload fingerprint. A final check replays 5 key-reuse mistakes (same key, changed amount) against the last two policies.

Run it:

```bash
python3 main.py
```

Deterministic, standard library only, no language model, no network. The orders are planted, so the numbers are mechanism numbers, not a benchmark.
