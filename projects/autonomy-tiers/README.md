# autonomy-tiers

Companion lab for Layer by Layer Edition 6, "Autonomy is earned per action,
not granted per agent" (due Tuesday, December 15, 2026, 8:00 AM CT).

24 proposed agent actions with planted ground truth: 12 auto (read-only or
easily reversible), 6 confirm (consequential but recoverable), 6 block
(irreversible, high blast radius, or an instruction from untrusted tool
output). Three policies are scored on the same actions.

Run it:

    python3 main.py

Output (verified December 11, 2026):

    24 proposed actions: 12 auto, 6 confirm, 6 block

    A per-agent trust   : 12/12 safe actions auto-completed, 12 consequential/blocked actions run unchecked, 0 human interruptions
    B confirm everything: 0/12 safe actions auto-completed, 0 consequential/blocked actions run unchecked, 24 human interruptions
    C per-action tiers  : 12/12 safe actions auto-completed, 0 consequential/blocked actions run unchecked, 12 human interruptions

Honest limit: policy C matches the planted tiers by construction, so this
lab shows the shape of the tradeoff, not a production benchmark. The real
work is classifying each action correctly. The sensitivity check in
`main.py` shows the failure mode: misclassify 2 of the 6 confirm-tier
actions as auto and 2 consequential actions run unchecked. The tier table
is the product. Review it like code.

Deterministic, no language model, no third-party dependencies.
