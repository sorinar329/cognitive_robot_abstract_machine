Branch `pick-place-counter-to-sink`: draft PR #49 into `hsr-robocasa-integration` (fork PR #39).

Plan
- PickPlaceCounterToSink for the HSR in the 75% kitchen, judged by RoboCasa's own check. 50% kitchen set aside by the user (patch in scratchpad robocasa-placement-heights-lowered-with-kitchen.patch).

Done
- Fork main synced to cram2 main 7210140f7b; integration abd889b0d7; #49 head e664dcb635 (diff = task file only).
- Core branch mujoco-stepped-simulation-reads-back-once (worktree, uncommitted): read back once per step_simulation; 2 tests; MuJoCo/coraplex tests pass; seed 1 67 s -> 38 s.

Next
- On approval: commit + push the read-back core branch, draft PR into fork main, merge into integration.
- Seed 2 (and seed 2 at 50%): object wider than HSR gripper opening across the planned grasp.
