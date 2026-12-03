Plan
- Keep #44 a draft into the fork's main until the user reviews it; the user opens the cram2 PR.

Done
- Lift straight up from the tool frame (commit after bootstrap); new test red before the fix.
- Agreed with the user: the expansion test checks the motions up to the grasp; the two-arm cup test places the far cup 0.2 m aside (0.3 m beyond Tiago with the full lift).
- Merged main (38e92ca714) as 238dfa1342, after 49fc286ade as 17b9d9c07c: renamed spatial types, keyword grasp_pose. 427 passed / 14 skipped incl. Garmi; actions+plan 314 passed; krrood check clean.

Next
- The user's review. 298edfed (position_threshold) goes on the integration branch with the first experiment.
