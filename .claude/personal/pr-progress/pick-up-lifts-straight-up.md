Plan
- Open upstream as cram2#1133 (opened by the user, head 238dfa1342). Pushes to the branch now need the user's go-ahead; review replies are the user's.
- Review round 1 on cram2#1133 (LucaKro changes requested, Tigul approved): both ask for spatial types instead of .to_np(). Fixed as e3cde508a5, pushed on the user's go-ahead; the user replies to and resolves the threads.
- CI on e3cde508a5 failed against cram2 main 8f915a057d: #1084 made World.transform and get_semantic_annotations_by_type keyword-only. Merged main as f3ed84d1b3, keyword fix c56a4bba02; local: actions+plan 314/5, designator 378/14, real_stretch process boundary 2 passed, bullet demo runs. Pushed on the user's go-ahead.
- CI on c56a4bba02: test_perception test_detection_corrects_a_grasp_planned_before_it failed (lift goal measured from the hand, 0.55 m). With the user's OK, the test leaves the lift out (14931a9250), pushed; the user tells LucaKro. Full test/coraplex_test locally: 1166 passed, 35 skipped, 3 local-only errors (iai_kitchen URDF missing).

Done
- Lift straight up from the tool frame (commit after bootstrap); new test red before the fix.
- Agreed with the user: the expansion test checks the motions up to the grasp; the two-arm cup test places the far cup 0.2 m aside (0.3 m beyond Tiago with the full lift).
- Merged main (38e92ca714) as 238dfa1342, after 49fc286ade as 17b9d9c07c: renamed spatial types, keyword grasp_pose. 427 passed / 14 skipped incl. Garmi; actions+plan 314 passed; krrood check clean.

Next
- Upstream review of cram2#1133 (label to add: bug-fix). 298edfed (position_threshold) goes on the integration branch with the first experiment.
