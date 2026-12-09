Branch `pick-place-counter-to-sink`: draft PR #49 into `hsr-robocasa-integration` (fork PR #39).

Plan
- PickPlaceCounterToSink for the HSR in the 75% kitchen, judged by RoboCasa's own `_check_success()` (runner in #47).

Done
- #49 head 35f6f5717f: task + main printing RoboCasa's verdict; branch has integration 286342065e merged in; PR diff is only the task file.
- #47 head 44d3c19dc7: runner keeps the environment, RoboCasaSuccessCondition, is_successful, 3 tests; description updated.
- Integration pushed at 286342065e (main + #46 + #47 + #48); overview doc updated.
- Core branch robocasa-fixture-interiors dropped; patch in scratchpad robocasa-fixture-interiors.patch.

Next
- Sync fork main with cram2 main (7210140f7b), merge into integration.
- State-copy speedup, 50% z_range, RViz uneven mesh (seed 0); decide cram2#1155.
