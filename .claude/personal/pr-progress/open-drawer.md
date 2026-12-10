Branch `open-drawer`: draft PR #51 into `hsr-robocasa-integration` (plan hsr-robocasa-experiments, item open-drawer).

Plan
- Kitchen at 90 % (runner default 0.75 -> 0.9; belongs on #47's branch once committed).
- OpenDrawer task: stand in front of RoboCasa's drawer, OpenAction on its Drawer annotation's handle, RoboCasa's check (>= 95 % open).
- Tests: standing pose in front of the drawer; handle found; full run seed 0..2 headless.
- Set OpenDrawer's HSR status in task_attempts.json.

Done
- Bootstrap 241e76bb06 pushed, PR #51 opened. Roadmap rule now 90 %; issue #38 comment posted.

Next
- Implement uncommitted in the main checkout for the user's PyCharm review.
