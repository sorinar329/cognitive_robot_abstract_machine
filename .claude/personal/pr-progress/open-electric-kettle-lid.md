## Plan
- HSR OpenElectricKettleLid: one closed fingertip presses the lid's button on the handle; the kitchen's kettle swings the lid open as RoboCasa's ElectricKettle.update_state does.
- New FixtureMechanism (fixture_mechanisms.py), moved by ObservedMujocoSim after each step; HSRRoboCasaTask.fixture_mechanisms_in builds one per RoboCasa ElectricKettle.

## Done
- Uncommitted on local branch open-electric-kettle-lid (stacked on close-electric-kettle-lid, #69): mechanism, task, ElectricKettlePart moved to fixture_mechanisms.py, leading_extent moved to HSRPressingTask (param box), README step, task_attempts claude_accepted.
- Seeds 0-2 succeed (20-22 s); CloseElectricKettleLid 0-2 and TurnOnElectricKettle 0-1 still succeed with the lid hold.
- 92 HSR + catalogue tests pass; lint clean.

## Next
- User reviews in PyCharm; on approval commit, push, draft PR into hsr-robocasa-integration (label enhancement).
