# Delegation probe v2: evaluation protocol, fixed before any FD-Bench run of the new probe

Written 2026-11-18 01:20 EST, before probe_v2.py was run on the full data and before any FD-Bench run with it.

- Training and every choice (layer, C, checks K, training configs, threshold) use DelegationSet only: dev for selection
  (5 folds grouped by item id), test for the in-domain report. Criterion: recall at an item-level false-fire rate <= 5%,
  ties by AUC. The final pickle is refitted on dev + test with the threshold from grouped out-of-fold scores (<= 5%).
- Checks: the reply's first unit, then each following unit up to K, only while no earlier unit has opened a tool call.
- FD-Bench v3 is test only, run once per config with the frozen pickle, never used to change anything:
  1. split2: the frontend holds add_to_cart, modify_autopay, search_apartments, search_flights, search_products;
  2. delegate-only: the frontend holds spawn_thinking only.
  Both live, full duplex, vLLM connector, Matthew's settings (--matt --rows-until request-end), --live probe.
  The old probe (probe_L27.pkl) is scored at the same checks (--probe-log) for a paired comparison.
- Reported per config: AUC, recall and false fires at the frozen threshold against the frontend's own decision, and
  against the rule (delegate iff a needed tool is not the frontend's), with bootstrap CIs; time saved against the name
  trigger. Old probe: its own threshold 0.75, first check only (as deployed) and all checks.
