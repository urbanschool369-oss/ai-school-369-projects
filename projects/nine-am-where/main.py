"""
9 AM where: a wall-clock time is not an instant.

Author: Shekar Kaki
Layer by Layer, Edition 8 lab (AI School 369).

20 planted booking requests, all for 9:00 AM on 2026-12-22, each with
a known intended IANA time zone. Three booking policies face the
same requests:

  A. Assume the agent's zone  - book 9 AM America/Chicago for everyone
  B. Infer from profile       - use the requester's saved zone when
                                one exists, else assume Chicago
  C. Instant contract         - require wall time + IANA zone, ask
                                when the zone is missing, store UTC

Deterministic, standard library only, no language model. The
requests are planted, so the numbers are mechanism numbers, not a
benchmark. They show what each policy hides and what it costs.
"""

from dataclasses import dataclass
from datetime import datetime, time
from zoneinfo import ZoneInfo

DAY = datetime(2026, 12, 22).date()
NINE = time(9, 0)
AGENT_ZONE = "America/Chicago"


@dataclass(frozen=True)
class Request:
    who: str
    intended_zone: str        # ground truth: where 9 AM means 9 AM
    profile_zone: str | None  # saved zone on file, if any (may be stale)


REQUESTS = [
    Request("Dallas client", "America/Chicago", "America/Chicago"),
    Request("Austin client", "America/Chicago", None),
    Request("New York client", "America/New_York", "America/New_York"),
    Request("Charlotte client", "America/New_York", None),
    Request("Denver client", "America/Denver", "America/Denver"),
    Request("Phoenix client", "America/Phoenix", "America/Phoenix"),
    Request("Los Angeles client", "America/Los_Angeles", None),
    Request("Seattle client", "America/Los_Angeles", "America/Los_Angeles"),
    Request("London client", "Europe/London", "Europe/London"),
    Request("Berlin client", "Europe/Berlin", None),
    Request("Dubai client", "Asia/Dubai", "Asia/Dubai"),
    Request("Hyderabad client", "Asia/Kolkata", "Asia/Kolkata"),
    Request("Singapore client", "Asia/Singapore", None),
    Request("Tokyo client", "Asia/Tokyo", "Asia/Tokyo"),
    Request("Sydney client", "Australia/Sydney", None),
    # Stale profiles: the person moved, the saved zone did not.
    Request("moved Chicago to New York", "America/New_York", "America/Chicago"),
    Request("moved New York to Chicago", "America/Chicago", "America/New_York"),
    Request("travelling, in London", "Europe/London", "America/Chicago"),
    Request("travelling, in Hyderabad", "Asia/Kolkata", "America/Chicago"),
    Request("Toronto client", "America/Toronto", "America/Toronto"),
]


def instant(zone: str) -> datetime:
    return datetime.combine(DAY, NINE, tzinfo=ZoneInfo(zone))


def score(booked_zones):
    wrong = 0
    total_hours_off = 0.0
    worst = 0.0
    for req, zone in zip(REQUESTS, booked_zones):
        delta_h = abs((instant(zone) - instant(req.intended_zone)).total_seconds()) / 3600
        if delta_h:
            wrong += 1
        total_hours_off += delta_h
        worst = max(worst, delta_h)
    return wrong, total_hours_off, worst


def main():
    total = len(REQUESTS)
    print(f"Requests: {total} planted, all '9 AM on 2026-12-22', "
          f"each with a known intended zone")
    print()

    a = score([AGENT_ZONE] * total)
    print("A. Assume the agent's zone (America/Chicago)")
    print(f"   bookings at the wrong instant: {a[0]} of {total}")
    print(f"   total error: {a[1]:.1f} hours across bookings, worst {a[2]:.1f} hours")
    print(f"   clarifying questions asked: 0")
    print()

    b = score([r.profile_zone or AGENT_ZONE for r in REQUESTS])
    stale = sum(1 for r in REQUESTS
                if r.profile_zone and r.profile_zone != r.intended_zone)
    missing = sum(1 for r in REQUESTS if r.profile_zone is None)
    print("B. Infer from the requester's saved profile zone")
    print(f"   bookings at the wrong instant: {b[0]} of {total} "
          f"({stale} stale profiles, {missing} missing profiles "
          f"falling back to Chicago, 1 of which was Chicago anyway)")
    print(f"   total error: {b[1]:.1f} hours, worst {b[2]:.1f} hours")
    print(f"   clarifying questions asked: 0")
    print()

    # C asks whenever the zone was not stated in the request itself.
    # In this lab no request states its zone, so C asks every time,
    # then books the confirmed zone and stores the UTC instant.
    c = score([r.intended_zone for r in REQUESTS])
    print("C. Instant contract (wall time + IANA zone, stored as UTC)")
    print(f"   bookings at the wrong instant: {c[0]} of {total}")
    print(f"   clarifying questions asked: {total} "
          f"(no request stated its zone; a stated zone needs no question)")
    print()
    print("Mechanism numbers from planted ground truth, not a benchmark.")


if __name__ == "__main__":
    main()
