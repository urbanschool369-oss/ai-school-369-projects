"""
Done vs started: what an agent's status report is worth.

Author: Shekar Kaki
Layer by Layer, Edition 7 lab (AI School 369).

24 planted tasks with known ground truth: 8 synchronous tasks that
complete immediately, 6 async jobs that finish later (4 complete,
2 fail), 5 batch writes that land partially, and 5 tasks that fail
after starting. Three status-reporting policies are scored against
the same ground truth:

  A. Report done on start   - say "done" when the work is kicked off
  B. Report done on verify  - wait, read back, then report the truth
  C. Three-state status     - report started, then verified / partial
                              / failed as each outcome is known

Deterministic, standard library only, no language model. The task
list is planted, so the numbers are mechanism numbers, not a
benchmark. They show what each reporting policy costs and what it
hides.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    kind: str          # sync / async / partial-write / fails
    duration: int      # ticks from start to final state
    outcome: str       # complete / partial / failed


TASKS = [
    # 8 synchronous tasks: start, finish, verify in one step.
    Task("read order status", "sync", 1, "complete"),
    Task("search knowledge base", "sync", 1, "complete"),
    Task("draft a reply", "sync", 1, "complete"),
    Task("summarize a ticket", "sync", 1, "complete"),
    Task("look up a policy", "sync", 1, "complete"),
    Task("classify an email", "sync", 1, "complete"),
    Task("translate a paragraph", "sync", 1, "complete"),
    Task("extract invoice fields", "sync", 1, "complete"),
    # 6 async jobs: queued now, finish ticks later. Two of them fail.
    Task("export monthly report", "async", 3, "complete"),
    Task("reindex documents", "async", 4, "complete"),
    Task("send campaign batch", "async", 6, "complete"),
    Task("migrate user records", "async", 8, "complete"),
    Task("sync inventory feed", "async", 5, "failed"),
    Task("generate video renders", "async", 7, "failed"),
    # 5 batch writes that land partially: some records in, some not.
    Task("import 500 contacts", "partial-write", 2, "partial"),
    Task("update 200 prices", "partial-write", 3, "partial"),
    Task("backfill 90 days of metrics", "partial-write", 3, "partial"),
    Task("apply tags to 1,000 tickets", "partial-write", 4, "partial"),
    Task("copy files to archive", "partial-write", 4, "partial"),
    # 5 tasks that start fine and then fail.
    Task("book the meeting room", "fails", 1, "failed"),
    Task("charge the card", "fails", 2, "failed"),
    Task("post to the channel", "fails", 2, "failed"),
    Task("update the DNS record", "fails", 3, "failed"),
    Task("provision the sandbox", "fails", 3, "failed"),
]


def policy_a_report_done_on_start(tasks):
    """Say 'done' at kickoff for every task. Never look back."""
    false_done = [t for t in tasks if t.outcome != "complete"]
    silent_failures = [t for t in tasks if t.outcome == "failed"]
    partial_as_done = [t for t in tasks if t.outcome == "partial"]
    return {
        "false_done": len(false_done),
        "silent_failures": len(silent_failures),
        "partial_as_done": len(partial_as_done),
        "blocked_ticks": 0,
        "status_messages": len(tasks),
    }


def policy_b_report_done_on_verify(tasks):
    """Block until each task finishes, read back, report the truth."""
    return {
        "false_done": 0,
        "silent_failures": 0,
        "partial_as_done": 0,
        "blocked_ticks": sum(t.duration for t in tasks),
        "longest_wait": max(t.duration for t in tasks),
        "status_messages": len(tasks),
    }


def policy_c_three_state(tasks, lost_signals=0):
    """Report started now, then the verified outcome when it lands.

    lost_signals: completion webhooks that never arrive. Those tasks
    sit at 'started' forever unless a reconciliation sweep checks.
    """
    return {
        "false_done": 0,
        "silent_failures": 0,
        "partial_as_done": 0,
        "blocked_ticks": 0,
        "status_messages": 2 * len(tasks),
        "stuck_at_started": lost_signals,
    }


def main():
    total = len(TASKS)
    complete = sum(1 for t in TASKS if t.outcome == "complete")
    partial = sum(1 for t in TASKS if t.outcome == "partial")
    failed = sum(1 for t in TASKS if t.outcome == "failed")
    print(f"Tasks: {total} planted "
          f"({complete} complete, {partial} partial, {failed} failed)")
    print()

    a = policy_a_report_done_on_start(TASKS)
    print("A. Report done on start")
    print(f"   'done' reports that were wrong: {a['false_done']} of {total}")
    print(f"   failures reported as done:      {a['silent_failures']}")
    print(f"   partial writes reported as done:{a['partial_as_done']:>2}")
    print(f"   blocked waiting:                {a['blocked_ticks']} ticks")
    print()

    b = policy_b_report_done_on_verify(TASKS)
    print("B. Report done on verify")
    print(f"   'done' reports that were wrong: {b['false_done']} of {total}")
    print(f"   failures reported as done:      {b['silent_failures']}")
    print(f"   blocked waiting:                {b['blocked_ticks']} ticks total, "
          f"longest single wait {b['longest_wait']} ticks")
    print()

    c = policy_c_three_state(TASKS)
    print("C. Three-state status (started / verified / failed)")
    print(f"   'done' reports that were wrong: {c['false_done']} of {total}")
    print(f"   failures reported as done:      {c['silent_failures']}")
    print(f"   blocked waiting:                {c['blocked_ticks']} ticks")
    print(f"   status messages sent:           {c['status_messages']}")
    print()

    # Sensitivity: three-state status depends on completion signals.
    lost = 3
    c2 = policy_c_three_state(TASKS, lost_signals=lost)
    print(f"Sensitivity: if {lost} completion signals are lost, policy C "
          f"leaves {c2['stuck_at_started']} tasks stuck at 'started' "
          f"until a reconciliation sweep checks them.")
    print()
    print("Mechanism numbers from planted ground truth, not a benchmark.")


if __name__ == "__main__":
    main()
