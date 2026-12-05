Plan
- Open upstream as cram2#1155 (draft, opened on the user's request; fork #45 closed). Pushes need the user's go-ahead; review replies, resolving threads and labels are the user's.

Done
- HSRBArmPlane in semantic_digital_twin/robots: JointState result, HSRBArmReach, HSRBToolFrameHeightUnreachableError; 10 tests, rolled-hand case red without the wrist roll.
- Synced with cram2 main 71ceb0afbc (65c22c0195; docstring conflict in robots/exceptions.py). Checked against earlier review points: reworked to spatial types and keyword arguments (317456b569); poses relative to an HSR's root in any world. test_robots 301 passed (DAiSy/ur_robot_driver errors local only); krrood check clean.

Next
- Upstream review of cram2#1155 (label to add: new-feature). The experiments' base-placement search uses it on the integration branch.
