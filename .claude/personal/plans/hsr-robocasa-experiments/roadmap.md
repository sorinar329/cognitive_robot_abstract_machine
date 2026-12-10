# HSR RoboCasa experiments

- The experiments land on one fork branch, hsr-robocasa-integration (PR 39): the fork's main plus the draft pull requests they need. It never goes upstream.
- Each task gets its own branch from hsr-robocasa-integration and a draft pull request into it, merged once it works, the user has watched it and reviewed its code.
- A change to core code (krrood, semantic_digital_twin, coraplex, giskardpy) is its own branch and draft pull request into the fork's main, merged into hsr-robocasa-integration until main has it.
- Keep hsr-robocasa-integration current by merging, never by rewriting history, and update the overview doc on every merge.
- Never open a pull request on cram2: the user opens the cram2 pull requests themselves.
- Every run is judged by RoboCasa's own success check, and every task's status per robot is kept in task_attempts.json.
- The HSR works in the kitchen with floor-standing fixtures lowered to 90 %, the lowest height at which RoboCasa still finds a top drawer (0.7-0.9 m); upper-cabinet tasks are out of its reach for now.
- Nothing is committed or pushed without the user's permission; changes wait uncommitted for review in PyCharm.
- Every pull request follows AGENTS.md and carries its own tests.
