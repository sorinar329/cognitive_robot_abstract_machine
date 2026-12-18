PR: https://github.com/sorinar329/cognitive_robot_abstract_machine/pull/73 (HSR PickPlaceCounterToStove, draft into hsr-robocasa-integration; builds on #68)

Plan
- PickPlaceCounterToStove on HSRPickPlaceIntoContainerTask: food from the plate on the counter into the pan on the stove
- The pan's geometry lies on a child body: measure the container's whole branch
- Tests first; seeds 0, 1, 2 through run_task; record in task_attempts.json

Done
- Claimed; #68 merged into the branch

Next
- Tests, then the task
