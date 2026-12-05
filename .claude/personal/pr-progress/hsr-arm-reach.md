Plan
- Keep #45 a draft into the fork's main until the user reviews it; the user opens the cram2 PR.

Done
- HSRBArmPlane in semantic_digital_twin/robots: JointState result, HSRBArmReach, HSRBToolFrameHeightUnreachableError; 10 tests, rolled-hand case red without the wrist roll.
- Synced with cram2 main 71ceb0afbc (65c22c0195; docstring conflict in robots/exceptions.py). Checked against earlier review points: reworked to spatial types and keyword arguments (317456b569); poses relative to an HSR's root in any world. test_robots 301 passed (DAiSy/ur_robot_driver errors local only); krrood check clean.

Next
- The user's review. The experiments' base-placement search uses it on the integration branch.
