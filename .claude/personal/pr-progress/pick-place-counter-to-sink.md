Branch `pick-place-counter-to-sink`: draft PR #49 into `hsr-robocasa-integration` (fork PR #39).

Plan
- PickPlaceCounterToSink for the HSR, judged by RoboCasa's own check; move to the 50% kitchen once the core branches land.

Done
- Fork main synced to cram2 main 7210140f7b; integration abd889b0d7; #49 head e664dcb635 (diff = task file only).
- Core branch mujoco-stepped-simulation-reads-back-once (worktree, uncommitted): read back once per step_simulation; 2 tests; MuJoCo/coraplex tests pass; seed 1 67 s -> 38 s.
- Core branch robocasa-placement-heights-lowered-with-kitchen (worktree, uncommitted): LoweredPlacementHeights + placement_height_factor in loader, drawer walls scaled in layout; 5 tests; seed 1 succeeds at 50% (43 s).

Next
- On approval: commit + push both core branches, draft PRs into fork main, merge into integration.
- Runner (#47): pass placement_height_factor=floor_standing_height_factor; maybe default 0.5.
- Seed 2 (and seed 2 at 50%): object wider than HSR gripper opening across the planned grasp.
