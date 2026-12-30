# Suite game partitions, version 1

Use `tools.suite_games.freeze(rows, namespace, protected)` before creating labels. The caller first reserves entire source games according to the experiment plan, including all related trajectories. A source must use stable IDs across exports. Renaming a game to move it to a different split violates this contract.

## Records and grouping

Each unlabelled turn has a source, game, trajectory and group (nonempty strings), integer turn index, actor (0 or 1), two dice, board and evaluation context. The group ties together related games or derived examples. Game, trajectory and group IDs each stay within a single partition per source. Repeated rolls of the same turn use different dice. Assign every alternative, mirrored sample, cube context, foil and augmentation to its parent turn before computing any target. The experiment records a seed namespace and fixed assignments. This validator never draws a fresh split.

The 26 signed integers are the opponent's bar, points 1 through 24 and the actor's bar. Both bars are nonnegative. Positive checkers move toward point 1. `away` lists the actor and opponent distances to victory, with two zeros for money. The remaining fields are `cube`, `owner` (centered, player or opponent), `jacoby` and `crawford`. Context stays separate from board identity.

Reverse the points and negate them, swapping the bars. Choose the lexicographically smaller **signed** vector before encoding each integer in one byte using two's complement. The lowercase hex of those 26 bytes is the existing suite key. Use the same key for each legal successor, sorted and deduplicated. A forced pass has a single successor equal to the root. No move pruning is permitted.

## Exclusions, ordering and verification

Freeze test, validation and train in that order. Record every raw root and legal successor, even for discarded turns. Reject a choice in full if any identity occurs in the historical exclusion catalogue or an earlier partition, including shared openings. Count these as `historical` first and `earlier_split` second. Keep unrelated choices in their assigned games. Preserve all raw keys separately for the next experiment.

For every SHA-256 use ASCII JSON with sorted object keys, no whitespace, escaped non-ASCII and no floating-point fields. Within each partition sort the source rows by their digest before adding root, successors and status. Hash the resulting array. Hash sorted distinct historical IDs and raw IDs separately. Bind the entire manifest to an external digest in the immutable run plan. Use `development_rows` only for retained train or validation choices. No test labels, targets or per-position grades belong in this interchange file.

[Public synthetic fixture](synthetic-games-v1.json) has canonical SHA-256 `3b943bd5f8a59d487e1f815848564a29ff172ea918ba11928cff15824e964fdd`. The pretty-printed file SHA-256 is `0dfe94b19bfa95c0cb25b3e464fe5740329a12ed3cb07d217bee84cd7003500d`. NeonGammon independently reconstructs its IDs and legal choices. Neither digest establishes historical coverage. Older self-play without archived raw games is unverified. Keep all [protected collections](README.md#data-catalogue) and spent search benchmarks out of subsequent training and selection.

Run `.venv/bin/python -m pytest tests/test_suite_games.py tests/test_suite_splits.py` from the checkout root. The fixture contains no private or held-out games.
