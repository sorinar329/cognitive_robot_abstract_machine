Branch `open-drawer`: draft PR #51 into `hsr-robocasa-integration` (plan hsr-robocasa-experiments, item open-drawer).

Plan
- Core fix is draft PR #52 (robocasa-drawer-rooted-at-its-sliding-box); its changes also sit uncommitted in this checkout so the user can run the demo.
- open-drawer (uncommitted): runner 0.9 default, faced_fixture/base_clearance, starting_pose; success condition via RoboCasaJointPositions; open_drawer.py.

Done
- OpenDrawer grasps the handle's bar (the shape standing out furthest), not the bounding-box middle that fell between bar and drawer front.
- OpenDrawer stands 0.4 m back (base_clearance), so the base no longer backs up along the fridge and drags the freezer door open.
- Seeds 0, 1, 2 succeed by RoboCasa's check (37-42 s headless); only the target drawer moves. HSR experiment tests 7 pass; krrood check clean.

Next
- User checks in PyCharm. Then: OpenDrawer tests, task_attempts.json status, commit and push (ask), merge #52 into integration (ask).
