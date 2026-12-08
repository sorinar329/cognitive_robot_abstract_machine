## Plan
- Draft PR #46 into the fork's main: in MuJoCo, fixtures (colliding bodies no free connection, servo or robot carries) no longer collide with each other.
- Merge it into hsr-robocasa-integration so the HSR RoboCasa experiments run about 30% faster, and drop it there once main has it.

## Done
- Change and four tests committed (1781d5cc36); today's main merged in (65cf813cb2); pushed; draft PR #46 opened.
- Every MuJoCo test file passes at 65cf813cb2, except two tests that need dependencies this machine lacks (fast_simplification, pr2_controllers_msgs).
- RoboCasa PickPlaceCounterToSink, seed 1: about 70 s instead of about 100 s, still succeeding.

## Next
- The user reviews PR #46; the fork has no new-feature label (api-break may also apply).
- Merge PR #46's branch into hsr-robocasa-integration once the user agrees.
