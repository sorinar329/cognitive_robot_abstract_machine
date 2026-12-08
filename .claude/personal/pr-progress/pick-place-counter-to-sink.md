Branch `pick-place-counter-to-sink`: experiment branch off `hsr-robocasa-integration` (fork PR #39); no PR of its own.

Plan
- PickPlaceCounterToSink experiment for the HSR in the 75% kitchen; merge back into integration once it works.
- Integration = fork main + draft PRs #46, #47, #48; overview doc https://claude.ai/artifact/E5ZM5QFFGA8QmQSr4wXDJV (update on every merge).

Done
- Integration merged #46 and #48 on top of main + #47, pushed as 7af511ffea; tests of all three pass there (except fast_simplification, not installed).
- This branch fast-forwarded to 7af511ffea; experiment file still uncommitted; #39 description links the overview.

Next
- Sync fork main with cram2 main (7210140f7b), merge into integration.
- RoboCasa success check (core loader branch), state-copy speedup, 50% z_range, RViz mesh; decide #1155.
