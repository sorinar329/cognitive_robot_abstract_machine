PR: https://github.com/sorinar329/cognitive_robot_abstract_machine/pull/68 (HSR PickPlaceSinkToCounter, draft into hsr-robocasa-integration)

Plan
- Shared base HSRPickPlaceTask / HSRPickPlaceIntoContainerTask (pick_place_task.py); PickPlaceSinkToCounter on it

Done
- Seeds 0, 1, 2 SUCCEEDED at 037789ea63; recorded claude_accepted; PR description current
- Depends on core #72 (servo set point within joint limits), merged into the branch; ORM clash fixed separately in #71

Next
- Waiting for the user to merge #72 and #71 into hsr-robocasa-integration, then #68
- PickPlaceCounterToSink still fails seeds 1, 2 (and 0 crashes on the RViz mesh bug); not addressed here
