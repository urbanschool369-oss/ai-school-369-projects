# Done vs started

Author: Shekar Kaki

Layer by Layer, Edition 7 lab (AI School 369). Companion to the
edition "Your agent said 'done.' It meant 'started.'"

24 planted tasks with known ground truth: 8 synchronous tasks that
complete immediately, 6 async jobs that finish later (4 complete,
2 fail), 5 batch writes that land partially, and 5 tasks that fail
after starting. Three status-reporting policies are scored against
the same ground truth:

- **A. Report done on start** - say "done" when the work is kicked off
- **B. Report done on verify** - wait, read back, then report the truth
- **C. Three-state status** - report started, then verified / partial /
  failed as each outcome is known

## Run it

```bash
python3 main.py
```

Standard library only. No language model, no network, deterministic.

## What it shows

- Policy A reports 12 of 24 tasks done that never completed: 7 outright
  failures and 5 partial writes, all reported as success.
- Policy B never lies, but blocks for 68 ticks total across the 24
  tasks, with a longest single wait of 8 ticks.
- Policy C never lies and never blocks, at the cost of 48 status
  messages instead of 24, and it depends on completion signals
  arriving: lose 3 signals and 3 tasks sit at "started" until a
  reconciliation sweep checks them.

## Honest limits

The task list and outcomes are planted, so these are mechanism
numbers, not a production benchmark. Policy C wins by construction
in the same way a seatbelt wins a crash test with a planted wall:
the point is the shape of the tradeoff, not the score. Your real
numbers depend on your mix of sync, async, and partial-write work,
and on whether your completion signals actually arrive.

## Break it on purpose

- Change an async job's outcome to "failed" and watch policy A's
  false-done count climb while B and C stay honest.
- Set `lost_signals` higher in `policy_c_three_state` and watch
  three-state status decay into a list of eternal "started" tasks.
  That is why the edition pairs it with a reconciliation sweep.
