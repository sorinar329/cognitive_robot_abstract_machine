PR: https://github.com/sorinar329/cognitive_robot_abstract_machine/pull/68 (HSR PickPlaceSinkToCounter, draft into hsr-robocasa-integration)

Plan
- Move the pick-and-place steps of PickPlaceCounterToSink into a shared base class
- PickPlaceSinkToCounter on it: take the food from the sink, set it into the container on the counter
- Tests first; seeds 0, 1, 2 headless through run_task; record in task_attempts.json

Done
- Machine set up (venv hsr-robocasa-env, worktree in the scratchpad), task claimed

Next
- Probe the scene (sink basin, container) and write the tests
