Plan
- Port HSRBArmPlane from old commit 38afab6b into semantic_digital_twin/robots (the plan puts it in core, not experiments), in line with AGENTS.md: names, a custom exception for an unreachable height, the goals and their reach as one dataclass.
- Tests first: joint positions reach a pose, the reached distance is listed, a goal is reached only from where it lies at a listed distance, an unreachable height raises.

Done
- Branch and draft PR #45 into the fork's main.

Next
- Implement, run test_robots, krrood check; update the PR body.
