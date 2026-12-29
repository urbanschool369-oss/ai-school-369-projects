"""
Retry without double charge: a timeout is not a failure.

Author: Shekar Kaki
Layer by Layer, Edition 9 lab (AI School 369).

20 planted payment orders. For 8 of them the first charge succeeds
on the server but the response is lost, so the agent sees a timeout
and retries. Three policies face the same orders:

  A. Naive retry        - retry the charge with no memory of the
                          first attempt
  B. Idempotency key    - the agent generates one key per order and
                          reuses it on every retry; the server
                          returns the original result for a key it
                          has already seen
  C. Key + fingerprint  - policy B, plus the server stores a hash
                          of the payload beside the key and rejects
                          the same key carrying a different payload

A fourth check then replays 5 key-reuse mistakes (same key, changed
amount) against B and C to show what the fingerprint catches.

Deterministic, standard library only, no language model, no network.
The orders are planted, so the numbers are mechanism numbers, not a
benchmark. They show what each policy hides and what it costs.
"""

import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class Order:
    order_id: str
    amount_cents: int
    response_lost: bool  # first charge lands, reply never arrives


# 20 planted orders; 8 lose the first response after charging.
ORDERS = [
    Order(f"order-{i:02d}", 1200 + 137 * i, response_lost=(i % 5 in (1, 3)))
    for i in range(1, 21)
]
# i % 5 in (1, 3) for i in 1..20 -> i = 1,3,6,8,11,13,16,18 -> 8 orders.


@dataclass
class Charge:
    order_id: str
    amount_cents: int
    key: str | None


@dataclass
class Server:
    """A payment server with optional idempotency-key support."""

    use_keys: bool
    check_fingerprint: bool = False
    charges: list[Charge] = field(default_factory=list)
    seen: dict[str, tuple[str, Charge]] = field(default_factory=dict)
    deduped: int = 0
    rejected: int = 0

    def charge(self, order_id: str, amount_cents: int, key: str | None) -> str:
        fingerprint = hashlib.sha256(
            json.dumps({"order": order_id, "amount": amount_cents},
                       sort_keys=True).encode()
        ).hexdigest()
        if self.use_keys and key in self.seen:
            stored_fingerprint, _original = self.seen[key]
            if self.check_fingerprint and stored_fingerprint != fingerprint:
                self.rejected += 1
                return "rejected: key reused with different payload"
            self.deduped += 1
            return "duplicate suppressed: original result returned"
        charge = Charge(order_id, amount_cents, key)
        self.charges.append(charge)
        if self.use_keys and key is not None:
            self.seen[key] = (fingerprint, charge)
        return "charged"


def run_policy(name: str, use_keys: bool, check_fingerprint: bool = False) -> Server:
    server = Server(use_keys=use_keys, check_fingerprint=check_fingerprint)
    for order in ORDERS:
        key = f"key-{order.order_id}" if use_keys else None
        server.charge(order.order_id, order.amount_cents, key)
        if order.response_lost:
            # Agent saw a timeout, not a failure. It retries once.
            # With keys, the retry carries the SAME key, generated
            # before the first attempt and stored with the order.
            server.charge(order.order_id, order.amount_cents, key)
    charged_orders = [c.order_id for c in server.charges]
    doubles = len(charged_orders) - len(set(charged_orders))
    extra_cents = sum(c.amount_cents for c in server.charges) - sum(
        o.amount_cents for o in ORDERS
    )
    print(f"{name}")
    print(f"  charges on server : {len(server.charges)} for {len(ORDERS)} orders")
    print(f"  double charges    : {doubles}")
    print(f"  extra money taken : ${extra_cents / 100:.2f}")
    print(f"  retries deduped   : {server.deduped}")
    return server


def main() -> None:
    lost = sum(1 for o in ORDERS if o.response_lost)
    print(f"20 planted orders, {lost} lose the first response after charging.")
    print("The agent retries each timeout once.\n")

    run_policy("A. Naive retry (no key)", use_keys=False)
    print()
    server_b = run_policy("B. Idempotency key, reused on retry", use_keys=True)
    print()
    server_c = run_policy(
        "C. Key + payload fingerprint", use_keys=True, check_fingerprint=True
    )

    # Key-reuse mistakes: same key, amount changed by $5.00.
    print("\nKey-reuse mistakes: 5 retries reuse a key but change the amount.")
    for server, label in ((server_b, "B. Key only"), (server_c, "C. Key + fingerprint")):
        before_charges = len(server.charges)
        for order in ORDERS[:5]:
            server.charge(order.order_id, order.amount_cents + 500,
                          f"key-{order.order_id}")
        print(f"  {label}: new charges {len(server.charges) - before_charges}, "
              f"rejected {server.rejected}, "
              f"silently returned original {server.deduped - lost}")


if __name__ == "__main__":
    main()
