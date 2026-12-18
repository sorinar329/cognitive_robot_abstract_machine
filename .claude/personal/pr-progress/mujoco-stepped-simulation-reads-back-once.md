## Plan
- Copy a stepped MuJoCo simulation's state into the world once per step_simulation call instead of once per physics step (cram2 #1271, api-break).

## Done
- Synced with main, measured on main's demos: HSR milk demo 43-50 s -> 20-22 s; Tracy montessori 154-165 s -> 66-69 s.
- Tom's review ("magic number?" on sync_rate_hz = 0.0): bb46a6417d adds classproperty MujocoSynchronizer.disabled_sync_rate_hz; test uses semantic_digital_twin.testing.StateChangeCounter. Merged with the user's update-branch merge, pushed 0f52bdc0b1; replied in Tom's thread (not resolved).
- Naren's comments were withdrawn; nothing changed for them.

## Next
- Tom re-reviews; api-break label still unset on #1271.
