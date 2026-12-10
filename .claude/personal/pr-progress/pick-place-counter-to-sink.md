Branch `pick-place-counter-to-sink`: draft PR #49 into `hsr-robocasa-integration` (fork PR #39).

Plan
- PickPlaceCounterToSink for the HSR in the 75% kitchen, judged by RoboCasa's own check. 50% kitchen set aside by the user (patch in scratchpad robocasa-placement-heights-lowered-with-kitchen.patch).

Done
- Fork main synced to cram2 main 7210140f7b; integration abd889b0d7; #49 head e664dcb635 (diff = task file only).
- Read-back change is draft PR #50 into fork main (56f4f3c468): copy state into world once per step_simulation; seed 1 67 s -> 38 s with #46.

Next
- On approval: merge #50 into hsr-robocasa-integration and push.
- Seed 2 (and seed 2 at 50%): object wider than HSR gripper opening across the planned grasp.
