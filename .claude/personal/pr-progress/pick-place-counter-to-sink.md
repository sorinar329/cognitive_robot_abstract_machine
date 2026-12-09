Branch `pick-place-counter-to-sink`: draft PR #49 into `hsr-robocasa-integration` (fork PR #39).

Plan
- PickPlaceCounterToSink for the HSR in the 75% kitchen, judged by RoboCasa's own `_check_success()`.
- The runner keeps RoboCasa's environment; `RoboCasaSuccessCondition` copies joints, object poses and the hand position into it.

Done
- Task committed and pushed (588f398939), PR #49 opened as draft.
- RoboCasa-checker version written, uncommitted for review: success_condition.py, robocasa_task.py (environment field, is_successful), main, 3 tests; 7 tests pass; seeds 1 and 2 succeed (69 s, 78 s).
- Own checker (exceptions.py, success_conditions.py, its test) removed; copies in scratchpad own_success_check/.

Next
- User reviews; then commit the check (runner part belongs to #47's branch) and push.
- Decide fate of core branch robocasa-fixture-interiors (not needed by RoboCasa's check).
