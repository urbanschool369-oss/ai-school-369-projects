# agent-memory-lab: context is what your agent is looking at. Memory is what it can find again

**The idea in simple words.** An agent's context window is short-term
memory: it holds what is in front of the agent right now and forgets
the rest. Agent memory is what survives the window. The agent stores
past turns, and when a question comes up it retrieves the relevant
ones instead of asking again. This project runs one 27-turn
conversation through three agents, so you can watch what memory
actually buys:

- **A. NO MEMORY.** Sees only the current turn. Re-asks everything.
- **B. RETRIEVAL MEMORY.** Stores every past turn, retrieves the top 3
  by similarity when a question arrives. No sense of time.
- **C. RETRIEVAL + RECENCY.** Same retrieval, but the score is nudged
  toward recent turns, so a correction can beat the fact it replaced.

The conversation plants 8 facts in 19 setup turns, then asks 8
questions that need them. One fact is corrected mid-conversation: the
deploy region is first given as us-west-2, then corrected to
us-east-1. That is the trap that separates a memory from a memory
that knows what changed.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

The install pulls `sentence-transformers` and a CPU torch build, then
the first run downloads the embeddings model
(`all-MiniLM-L6-v2`, about 80 MB). After that the run is offline. No
API key is needed anywhere. If you skip the install, the program still
runs: it falls back to a labelled TF-IDF retriever (see "What the
embedder is") and tells you so at the top of its output. There is no
language model called anywhere: "answering" is mechanical and
checkable. The agent answers correctly when the top retrieved memory
entry contains the fact's value string, so the numbers are the
retrieval's numbers, not a model's mood.

## What to notice in the output

Real output of `python main.py` with MiniLM embeddings installed,
captured in `output.txt`:

```
agent-memory-lab: the same conversation, three agents.
Conversation: 27 turns (19 setup, 8 questions).
Memory window: top 3 retrieved turns per question; re-ask below similarity 0.15.
Embedder: REAL MiniLM embeddings (all-MiniLM-L6-v2).

RESULTS (8 questions, each needs one planted fact)
  agent                    correct  wrong re-asked recall@3
  A. NO MEMORY                   0      0        8 0/8
  B. RETRIEVAL MEMORY            4      4        0 8/8
  C. RETRIEVAL + RECENCY         5      3        0 7/8

MEMORY COST (19 setup turns stored by B and C)
  B. RETRIEVAL MEMORY: 19 entries, 187 words stored, avg retrieval 67.9 ms per question.
  C. RETRIEVAL + RECENCY: 19 entries, 187 words stored, avg retrieval 65.1 ms per question.
  A. NO MEMORY: 0 entries, 0 words stored, nothing to retrieve.

THE STALE-MEMORY TRAP (question: which region are we deploying to?)
  B. RETRIEVAL MEMORY: wrong (top score 0.68)
    top memory: user: Deploy to us-west-2 for now, the west region has capacity.
  C. RETRIEVAL + RECENCY: wrong (top score 0.80)
    top memory: agent: Channel #incidents-deploy, noted. Ready when you are.
  The conversation first said us-west-2, then corrected it to us-east-1.
  Neither retrieval agent got this one right. Agent B answered from the stale turn. Agent C's recency nudge did not fix it: it pushed a recent generic turn above both region turns instead. A flat recency nudge is not a versioning system.
```

- **No memory is a re-ask tax.** Agent A re-asked all 8 questions.
  It was never wrong, because it never answered. That is the trade
  users feel first: not errors, but repetition.
- **Retrieval finds the past, not the answer.** Agent B had the right
  turn in its top 3 for all 8 questions (recall@3 8/8), but its top 1
  was right only 4 times. The misses are instructive: the top
  retrieved turn is often the turn that *asks* about the fact, not
  the turn that *states* it. Questions match questions. On the
  rollback-window question B retrieved "What is the rollback window
  if it goes wrong?", which contains no number. On the on-call
  question it retrieved "Who is on call during the deploy?", which
  contains no name.
- **Recency helps a little and hurts a little.** Agent C went from 4
  to 5 correct: the recency nudge fixed the rollback-window question
  by lifting the answer turn above the question turn. But its
  recall@3 fell from 8/8 to 7/8, one question's right turn dropped
  out of the top 3, and the region question still came back wrong:
  the nudge lifted a recent generic closing turn (score 0.80) above
  both region turns. A flat recency nudge is a blunt tool. It is not
  versioning, and this run shows it.
- **The memory is cheap at this size.** 19 entries, 187 words, about
  65 to 68 milliseconds of retrieval per question on CPU. The cost
  that matters at production scale is not the milliseconds, it is the
  stale-answer rate: how often the agent answers confidently from a
  fact that has been superseded.

## What the embedder is

The run above used **real MiniLM embeddings**
`all-MiniLM-L6-v2` via sentence-transformers 6.3.0. Memory entries
are embedded once, each question is embedded on arrival, and
retrieval is cosine similarity over the top 3.

If `sentence-transformers` is not installed, the program falls back
to a **TF-IDF retriever** and says so at the top of its output.
TF-IDF is plain word overlap, written out in the code so you can see
it. It is not embeddings, and its numbers are not comparable with
the MiniLM run. For reference, the same conversation under the
fallback scored B 2/8 correct and C 4/8 correct, with recall@3 7/8
and 8/8. Word overlap is a worse memory than embeddings, which is
itself a finding: a memory is only as good as its retrieval. Force
the fallback with `EMBEDDER=tfidf python main.py`.

## What this demo is and is not

- It **is** a mechanism demo on one hand-written 27-turn
  conversation: it shows what retrieval memory buys, what it costs,
  and where a flat recency nudge fails.
- It **is not** a production benchmark. Eight questions are not an
  eval set, MiniLM is not a production retriever, and no language
  model is involved at all. The numbers prove the mechanism, not a
  production quality gain. Measure a real system with the same eval
  set before and after, count stale answers as well as correct ones,
  and report a holdout number separately from the tuning number.
  The recency weight here (0.5) was fixed before the run and used
  unchanged for all 8 questions, so the numbers are the run as
  designed, not the best of several tries.

## Files

- `main.py`: the conversation, the three agents, both embedder paths,
  and the before/after printout, commented in plain language
- `README.md`: this file
- `requirements.txt`: sentence-transformers (the real embeddings);
  without it the program falls back to the labelled TF-IDF retriever
- `output.txt`: a real run with MiniLM embeddings, captured so you
  can see the expected result

## Try this

1. In `main.py`, set `RECENCY_WEIGHT` to 0 and run again. Agent C
   becomes agent B. Then set it to 1.0 and run again: agent C stays
   at 5 correct, but its recall@3 falls from 7/8 to 5/8. The nudge
   gets strong enough to push right answers out of the top 3
   entirely.
2. Change the correction turn ("Correction: region is us-east-1
   now.") to a full restatement ("Correction on the deploy region:
   we are deploying to us-east-1 now, not us-west-2.") and run
   again. With recency on, the correction now wins (0.86) and agent
   C gets the region right. With recency off, the stale turn still
   wins (0.68). That is the point: whether a correction wins depends
   on how it is phrased and how it is ranked, not on whether it is
   true.
3. Run with `EMBEDDER=tfidf python main.py` to force the fallback
   even when sentence-transformers is installed, and compare the two
   rankings. Word overlap retrieves the turn that asks the question;
   embeddings do it less often, but still do it.

## Newsletter

Explained in simple words in Layer by Layer, Edition 4:
"Agent memory you can actually inspect."
