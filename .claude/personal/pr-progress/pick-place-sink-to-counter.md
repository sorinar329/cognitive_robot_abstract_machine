PR: https://github.com/sorinar329/cognitive_robot_abstract_machine/pull/68 (HSR PickPlaceSinkToCounter, draft into hsr-robocasa-integration)

Plan
- Shared base HSRPickPlaceTask (pick_place_task.py) + HSRPickPlaceIntoContainerTask; PickPlaceCounterToSink moved onto it
- PickPlaceSinkToCounter: food from the sink onto the container on the counter
- Seeds 0, 1, 2 headless through run_task; record in task_attempts.json; rerun one CounterToSink seed

Done
- Machine set up; task claimed; ORM clash split out as PR #71
- Base classes, task, 5 tests written (pass); pick-up lifts the object above the counter (lift_clearance)

Next
- First seeds: 1, 2 stuck driving with the food still in the basin (fixed by the lift), 0 stuck in the pick; trying a top-down grasp
- Known baseline: CounterToSink fails all seeds on integration here (seed 0: RViz marker crash on an unevenly scaled mesh, core bug; 1, 2: place stalls)
