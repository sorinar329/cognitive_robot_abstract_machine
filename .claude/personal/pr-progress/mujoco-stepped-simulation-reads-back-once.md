## Plan
- Copy a stepped MuJoCo simulation's state into the world once per step_simulation call instead of once per physics step; propose to cram2 main as api-break.

## Done
- Synced with main 589bddb1ef (merge 0edbc6bfbc), pushed; description rewritten without RoboCasa context.
- Measured on main's demos, A/B on multi_sim.py only: coraplex_hsr_mujoco_demo 43-50 s -> 20-22 s; Tracy montessori MuJoCo demo 154-165 s -> 66-69 s.
- test_multi_sim passes (one needs fast_simplification, not installed); 18 stepped-simulation test modules: 160 passed, 50 skipped, one ROS timing flake that passes alone.

## Next
- User discusses the api-break with semantic_digital_twin code owners (ichumuh, tomsch420, LucaKro) and opens it on cram2.
