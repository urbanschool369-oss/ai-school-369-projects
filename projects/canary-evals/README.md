# canary-evals: 20 questions that guard your pipeline

Author: Shekar Kaki

**The idea in simple words.** A canary eval is a small set of
questions you run after every reindex, chunking change, prompt
change, or deploy. Each question is tied to a fact that should change
the answer when the underlying document or policy changes. If the old
answer comes back, the pipeline is not healthy, even if the endpoint
responds and the demo still looks fine.

This project runs 20 canaries against four index states:

- **Healthy current index:** every document is current.
- **Stale index:** six changed facts were never reindexed.
- **Partial reindex:** three facts stayed stale and two documents
  went missing.
- **Chunking regression:** chunks were cut so short that several
  answers were separated from their labels.

It also runs a 3-question smoke test. The smoke test passes in every
state. That is the point.

## Run it

```bash
python3 main.py
```

No install, no API key, and no language model. Retrieval is
deterministic word overlap, written out in the code. Answering means
returning the top retrieved chunk with its document id, so each pass
and fail can be checked by reading the chunk.

## The 20 canaries

- **Freshness, 6 questions:** refund window, support hours, deploy
  region, retry limit, retention period, and approval threshold.
  Each has a current answer and a forbidden old answer.
- **Retrieval, 5 questions:** password reset expiry, invoice terms,
  incident channel, backup schedule, and upload limit.
- **Grounding, 4 questions:** API limit, maintenance window,
  encryption standard, and failover target. These must return both
  the value and the source document id.
- **Policy, 5 questions:** production deletion, PII export, refund
  approval, secret logging, and vendor access expiry.

## What to notice in the output

Real output of `python3 main.py`, captured in `output.txt`:

```text
RESULTS
  index state              canaries  smoke  failed canaries
  healthy current index    20/20    3/3    none
  stale index              14/20    3/3    F1, F2, F3, F4, F5, F6
  partial reindex          15/20    3/3    F1, F2, F3, R4, P5
  chunking regression      15/20    3/3    F1, F2, F4, F5, P2

FAILURES BY CATEGORY
  healthy current index    freshness 6/6, retrieval 5/5, grounding 4/4, policy 5/5
  stale index              freshness 0/6, retrieval 5/5, grounding 4/4, policy 5/5
  partial reindex          freshness 3/6, retrieval 4/5, grounding 4/4, policy 4/5
  chunking regression      freshness 2/6, retrieval 5/5, grounding 4/4, policy 4/5
```

- **Freshness failures are exact.** In the stale state, all six
  changed facts returned the old answer. A general quality score
  might move a little. A canary names the broken fact.
- **Partial failures hide inside a mostly working system.** The
  partial reindex still passed 15 of 20. Without named canaries, the
  three stale facts and two missing documents look like random bad
  answers.
- **Chunking can break answers without breaking retrieval.** In the
  chunking regression, retrieval still passed 5 of 5, but four
  freshness answers and one policy answer were cut off from the
  chunk text.
- **Smoke tests are not evals.** The smoke test passed 3 of 3 in
  every state, including the broken ones. It proved the endpoint
  responded. It did not prove the answers were current.

## How to use canaries in production

1. Pick questions whose answers must change when a known document,
   policy, or tool contract changes.
2. Store the expected answer and the forbidden old answer.
3. Run the suite after every reindex, chunking change, embedding
   change, prompt change, and deploy.
4. Alert on any failure. A canary failure is not a score dip. It is
   a named broken promise.
5. Keep the suite small enough to run constantly, and keep a larger
   holdout eval set for quality. Do not tune the pipeline only to
   pass the canaries.

## What this demo is and is not

- It **is** a mechanism demo with planted document changes and
  deterministic retrieval. The counts show what the harness catches
  in each simulated index state.
- It **is not** a production benchmark. Twenty hand-written
  questions do not measure answer quality across a real corpus, and
  word-overlap retrieval is not a production retriever. The value is
  the tripwire design: expected answer, forbidden old answer, source
  check, and a failure list you can act on.

## Files

- `main.py`: the 20 canaries, four index states, smoke test, and
  pass or fail report
- `README.md`: this file
- `requirements.txt`: no third-party dependencies
- `output.txt`: a real run, captured so you can see the expected
  result

## Try this

1. Change one current fact in `main.py` without changing its
   expected answer. The healthy index should fail that canary.
2. Remove one document from the healthy index. Watch the failure
   move from freshness to retrieval or policy.
3. Change the chunk truncation from 8 words to 5 words. More answers
   should disappear even when the right document is retrieved.

## Newsletter

Explained in simple words in Layer by Layer, Edition 5:
"Canary evals: 20 questions that guard your pipeline."
