Branch `open-drawer`: draft PR #51 into `hsr-robocasa-integration` (plan hsr-robocasa-experiments, item open-drawer).

Plan
- Core branch robocasa-drawer-rooted-at-its-sliding-box (worktree, uncommitted): Drawer rooted at sliding box; joints closed at upper limit reversed; RoboCasaJointPositions. Draft PR into fork main, merge into integration.
- open-drawer (main checkout, uncommitted): runner 0.9 default, faced_fixture/base_clearance, starting_pose; success condition via RoboCasaJointPositions; open_drawer.py.
- Make OpenAction finish under physics; then tests, runs for seeds 0-2, task_attempts.json status.

Done
- Bootstrap 241e76bb06, PR #51. Roadmap rule 90 %. Core tests green (semantics 24, loader 15). HSR experiment tests 7 pass. Seed 0 opens the drawer 97 % but OpenAction fails at release (vertical pinch) or hold-handle orientation (side pinch).

Next
- Ask the user how to proceed with OpenAction's physical failure, and for permission to commit and push the core branch and open its PR.
- Run with: PYTHONPATH=<scratchpad>/open_drawer/sdt_preview (integration sdt + core patch).
