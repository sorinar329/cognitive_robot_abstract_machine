# HSR in RoboCasa365

The Toyota HSR performs RoboCasa365 kitchen tasks in MuJoCo with CRAM: a plan per task, no
learning. Each task is judged by RoboCasa's own success check, replayed over the whole run.
This README is what an agent (or a person) needs to take on more tasks in parallel with others.

## Branches and pull requests

- `hsr-robocasa-integration` on the fork `sorinar329/cognitive_robot_abstract_machine` is main
  plus every merged HSR pull request. Every task starts from it.
- One task, one branch, named after the task in kebab case (`close-dishwasher`), with one draft
  pull request into `hsr-robocasa-integration`, labelled `enhancement`.
- A change to core code (`semantic_digital_twin`, `coraplex`, `giskardpy`, ...) gets its own
  branch from the fork's `main` and a draft pull request into `main`, labelled `bug` for a fix.
  It is then merged into `hsr-robocasa-integration` so the task can build on it.
- Experiments never go to `cram2`. Never push to, open pull requests on, or comment on `cram2`.
- Push only to `origin` (the fork); read `git remote -v` before every push.

### Claiming a task, so two agents never work on the same one

1. Fetch and look at the open pull requests into the integration branch:
   `gh pr list -R sorinar329/cognitive_robot_abstract_machine --base hsr-robocasa-integration`.
   A task with an open pull request is taken.
2. Pick a task whose status is `not_tried_yet` for `HSRRoboCasaRobot` in
   `experiments/src/experiments/robocasa_benchmark/task_attempts.json` (see below).
3. Claim it straight away: branch from `origin/hsr-robocasa-integration`, make an empty commit
   `Bootstrap <TaskName>`, push the branch and open the draft pull request, titled
   `HSR <TaskName> in the RoboCasa kitchen`.
4. Change shared code (`robocasa_task.py`, `pressing.py`, `drawer_task.py`, `pick_place_task.py`,
   `success_condition.py`) only where the task needs it, and say so in the pull request: other
   agents' tasks build on it. Rerun one seed of every task that uses what you changed.

## Setting up a machine

The runs need Linux with ROS 2 Jazzy, about 30 GB of disk for RoboCasa's assets and up to 9 GB
of memory per run.

1. **ROS 2 Jazzy** in `/opt/ros/jazzy`, and a workspace `~/ros_ws` built with `colcon` holding at
   least `hsr_description` (`https://github.com/code-iai/hsr_description`, branch `ros2-jazzy`)
   and `cram_ros2_packages` (`https://github.com/cram2/cram_ros2_packages`, `main`).
2. **A Python 3.12 virtualenv** (here `~/.virtualenvs/cram-env`) with this repository's packages
   installed with `uv sync --extra dev --extra ros --active --inexact`, as the repository's
   top-level README describes (`--inexact` keeps robosuite and RoboCasa installed), then
   `uv pip install numpy==2.2.6`. Repeat both after every sync: the lock installs numpy 2.5,
   on which numba 0.68, which robosuite uses, fails (it still calls `np.row_stack`). uv 0.14 or
   newer reads the repository's `pyproject.toml`.
3. **robosuite 1.5.2 for MuJoCo 4**, the branch `mujoco4` of `https://github.com/sorinar329/robosuite`,
   installed editable with `uv pip install --no-deps -e robosuite`. It calls `mj_fullM` as
   MuJoCo 3.10 changed it and reads joint types as MuJoCo 4's enums.
4. **RoboCasa 1.0.1**, cloned from `https://github.com/robocasa/robocasa` (commit `8471065`) and
   installed editable with `uv pip install --no-deps -e robocasa`, since it pins MuJoCo 3.3.1,
   then the rest of what it needs:
   `uv pip install "qpsolvers[quadprog]" pygame Pillow opencv-python pyyaml pynput tqdm termcolor imageio h5py lxml hidapi gymnasium`,
   and its kitchen assets: `python robocasa/scripts/download_kitchen_assets.py` (about 23 GB).
   In `robocasa/models/fixtures/counter.py` (line ~813), replace `list(set(valid_geoms))` by
   `list(dict.fromkeys(valid_geoms))`, which keeps the counter's geoms in the same order in
   every run.
5. Regenerate the ORM interfaces once: `python scripts/regenerate_all_orm.py`.

Every shell that runs anything sources, in this order:

```bash
unset PYTHONPATH
source /opt/ros/jazzy/setup.bash
source ~/ros_ws/install/setup.bash
source ~/.virtualenvs/cram-env/bin/activate
export CRAM_ORM_BUILD=never
```

## Running

A task, with the MuJoCo viewer (seed chooses RoboCasa's kitchen and object placement):

```bash
python -m experiments.hsr_robocasa.close_dishwasher 1
```

The same headless, writing a run record (`record.json` with the outcome and duration, a log and
a video) into an existing folder, capped so a run can never take the machine down:

```bash
mkdir -p /tmp/runs/close_dishwasher_1
MUJOCO_GL=egl systemd-run --user --scope -q -p MemoryMax=9G -p MemorySwapMax=0 timeout 900 \
  python -m experiments.hsr_robocasa.run_task CloseDishwasher --seed 1 \
  --run-directory /tmp/runs/close_dishwasher_1
```

A task counts as working when seeds 0, 1 and 2 end with outcome `SUCCEEDED`.

The dashboard runs any implemented task on demand, shows it live and keeps every run:
`python -m experiments.robocasa_dashboard`, then open http://127.0.0.1:8765.

The tests:

```bash
CI=true MUJOCO_GL=egl systemd-run --user --scope -q -p MemoryMax=9G -p MemorySwapMax=0 \
  python -m pytest -q test/experiments_test/hsr_robocasa_test/
```

## Adding a task

A task is a dataclass in its own module in this package, named exactly like RoboCasa's task
class. The task registry finds every concrete subclass of `HSRRoboCasaTask` here, so the
dashboard and `run_task` offer it without further registration.

Pick the base that matches what the robot has to do:

| Base | Module | For | Examples |
|---|---|---|---|
| `HSRRoboCasaTask` | `robocasa_task.py` | anything; build the statechart yourself | `NavigateKitchen` |
| `HSRPickPlaceTask` | `pick_place_task.py` | taking the task's object and letting it go at a `goal_pose`; `boxes_beside_object` names what the open hand has to come down beside | `PickPlaceCounterToSink`, `PackDessert`, `PickPlaceCounterToStandMixer` |
| `HSRPickPlaceIntoContainerTask` | `pick_place_task.py` | setting the object down in or on the container RoboCasa adds | `PickPlaceSinkToCounter` |
| `HSRBlenderPickPlaceTask` | `blender_pick_place.py` | moving an object that lies beside or on the blender, or ends there | `PickPlaceCounterToBlender` |
| `HSRBlenderLidTask` | `blender_lid_task.py` | moving the lid of the blender by its knob | `OpenBlenderLid`, `CloseBlenderLid` |
| `HSRDrawerTask` | `drawer_task.py` | opening or closing a drawer by its handle | `OpenDrawer`, `CloseDrawer` |
| `HSRPressingTask` | `pressing.py` | moving the closed hand through placements against a fixture | `TurnOnToaster`, `TurnOnElectricKettle`, `CloseDishwasher` |
| `HSRButtonPressingTask` | `pressing.py` | pressing and releasing one button | `TurnOnBlender`, `StartCoffeeMachine` |

Then:

1. Read RoboCasa's task (`robocasa/environments/kitchen/atomic/`) and its `_check_success`;
   probe the fixture's geometry in a scratch script before writing the task.
2. Write tests first, in `test/experiments_test/hsr_robocasa_test/test_<task>.py`, at least that
   RoboCasa does not count the task as done at its start.
3. If RoboCasa moves the fixture itself in its `update_state` (a lid springing open once a
   button releases it, say), our simulation has to move it too: add a `FixtureMechanism` to
   `fixture_mechanisms.py` and build it in `HSRRoboCasaTask.fixture_mechanisms_in`, as
   `ElectricKettleLidRelease` does for the kettle's lid.
4. Run seeds 0, 1 and 2 headless, and record the result in `task_attempts.json` (below).
5. Lint with `krrood format <files>` and `krrood check <files>`, and follow `AGENTS.md`.

## Task statuses

`experiments/src/experiments/robocasa_benchmark/task_attempts.json` holds, per robot and task, a
status, a note and whether a person has reviewed the code. Change it through
`TaskAttempts.load()` and `TaskAttempts.save()`, never by hand, so its formatting stays stable.

| Status | Meaning |
|---|---|
| `not_performable` | the robot cannot do it for physical reasons (upper cabinets for the HSR) |
| `not_tried_yet` | free to take |
| `in_progress` | someone is on it |
| `failed` | tried; the note says why |
| `claude_accepted` | seeds pass RoboCasa's check; not yet watched by a person |
| `human_accepted` | a person watched it and accepted it; only the user sets this |

## Known constraints for the HSR

- The kitchen is built at 90 % of its height (`floor_standing_height_factor`), so the HSR
  reaches counters and top drawers; upper cabinets stay out of reach.
- The grasp watch is switched off for every HSR task: it misreads the HSR's spring fingertips.
  A grasp that slips therefore does not stop a run; check grasps in the video.
- Out of reach or not workable so far: the sink faucet levers, the microwave (door and buttons),
  `CloseToasterOvenDoor` (the open door lies flat 6 mm above the counter), `CloseOven`
  (RoboCasa excludes the layout) and `CloseFridge` (the open door stands 50 cm from a wall).
