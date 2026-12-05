Plan
- Open upstream as cram2#1133 (opened by the user). Pushes need the user's go-ahead; review replies, resolving threads and labels are the user's.

Done
- Lift goal in the tool frame, straight up from where the hand closed; synced with cram2 main 8f915a057d (keyword-only World methods).
- Tests changed with the user's OK: expansion test, two-arm cup test, perception test (lift left out).
- Review round 2 (LucaKro): point + vector instead of taking the vector apart, as 427700f569 (local). His root-frame variant lifts toward the old milk after a detection; his object-frame variant turns the hand 17 deg. Full coraplex_test 1166 passed / 35 skipped (3 local-only URDF errors).

Next
- 427700f569 stays local: the user answered LucaKro and waits for his reply. Description: Tests section names the perception test. 298edfed (position_threshold) goes on the integration branch.
