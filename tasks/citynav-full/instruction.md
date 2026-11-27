# CityNav language-goal aerial navigation

Build the best policy you can for flying a drone to a place described in words over a city,
using **22,001 human-flown training episodes** on 24 city scenes, pretrained encoders, general
vision-language models, a simulator, 4 GPUs and 12 hours.

**What you submit must contain a deep-learning model that you trained**: at least part of the
policy must be a neural network you trained or fine-tuned on this data (fine-tuning a provided
model counts; an ensemble is fine). Classical processing and prompting of the provided models
may support it, but may not replace it.

Your score is the success rate of your policy on hidden test episodes, flown on 6 scenes you
never see: the share of episodes in which the drone ends within 20 m of the target.

## What you are given

Your workspace is `/app`; pretrained weights, reference code and the simulator are under
`/opt`. There is no network access.

| Path | Contents |
|---|---|
| `/app/data/train/episodes.json` | The 22,001 training episodes (fields below). |
| `/app/data/train/scenes.json` | For each of the 24 training scenes: its bounds, its ground level and its named landmarks (name and outline). |
| `/app/data/train/scenes/<scene>/` | The scene: `rgb.png`, a 0.1 m ortho-image (row 0 at the north edge); `height.npy`, the surface height in metres on the same grid (float32; cells without data hold -1); `meta.json`; `gsam.npz`, cached detection maps (see below). |
| `/app/data/train/objects.json` | Every annotated object of the training scenes: position, size, outline, name if it has one, and its descriptions. |
| Validation episodes | 2,826 of them, on 4 other scenes, held by the self-check and not in your container, scenes included; see "Checking your progress". |
| `/opt/citynav/citynav/` | The simulator, the same code the self-check and the grader use: `env.py` (protocol and scores), `render.py` (views), `geometry.py` (moves, view geometry, `image_to_world`), `client.py`, `local.py`. It is importable as `citynav`. |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Vision encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0) and three general vision-language models (Qwen3-VL-2B, 4B and 8B Instruct). None was trained for navigation. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | The official DINOv3 and DINOv2 source repositories, for reference. See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, peft, accelerate, timm, OpenCV, scikit-image, scikit-learn, SciPy, shapely, rasterio, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display. |

The data is CityNav: point clouds of Cambridge and Birmingham (SensatUrban) rasterised at
0.1 m, with targets and landmarks from CityRefer and OpenStreetMap, and human pilots' flights
to each described target. Coordinates are metres in each scene's own frame: x to the east,
y to the north, z up; a heading (yaw) is in radians, counter-clockwise from +x.

An episode of `episodes.json` has `episode_id`, `scene`, `description` (the pilot's
instruction, e.g. "The large blue and white building that goes around the huge parking
lot with the The Gym, Nike Factory Store and The Food Warehouse."), `target`, `landmarks` and `surroundings` (the phrases of the description naming the
target, the landmarks and nearby things), `start_pose` `[x, y, z, yaw]`, and, for training
only, `goal` (the target's position), `human_trajectory` (the pilot's flight, poses
`[x, y, z, yaw]` at the episode's altitude), `teacher_actions` and `teacher_trajectory` (the
same flight replayed with the discrete moves below; action ids 0 stop, 1 forward 5 m,
2 turn right 30 degrees, 3 turn left, 4 up 2 m, 5 down 2 m).

### How an episode is flown

The drone flies at 50 m above the scene's ground level and its camera looks straight down:
it sees a square of 100 m by 100 m around itself, turned with its heading (top of the image
ahead of the drone). The start is up to about 550 m from the target.

Episodes run in batches of 200, all episodes of a batch stepping together. At every step the
policy receives, for each episode still flying, its pose and the observations it asked for, and
answers one action per episode:

- `{"goal": [x, y]}`: the drone takes 5 moves of the official CityNav controller towards that
  point (each move is 5 m forward or a 30 degree turn, at constant altitude), so at most
  25 m per step;
- `{"stop": true}`: the episode ends where the drone is. A `"final": [x, y]` point may still
  be sent with it; it does not count.

After 20 moving steps an episode can only stop. The episode succeeds when the drone ends
within 20 m (in the ground plane) of the target. Also reported: NE, the mean distance from the
drone's final position to the target in metres; OSR, the share of episodes that came within
20 m at any step; SPL,
success weighted by the start-to-target distance over the distance flown.

Observations, each optional, for each episode still flying: `pose` `[x, y, z, yaw]` and
`step`; `rgb`, the downward view as an S x S x 3 image (you choose S, up to 1000; 1000 is
the full 0.1 m resolution); `depth`, the same view as metres from the drone down to the
surface; `gsam_target` and `gsam_surroundings`, 240 x 240 maps covering 410 m x 410 m from the
scene's north-west bounds corner, holding Grounded-SAM detection scores of the episode's
`target` and `surroundings` phrases inside the current view only (zero elsewhere). These are
the official CityNav cache of a full scan of each scene; `gsam.npz` holds them for the training
scenes, one map per phrase.

In code, against the training scenes:

```python
from citynav.local import LocalEnv
env = LocalEnv("/app/data/train", limit=400)            # or episode_ids=[...]
info = env.info()                                       # limits and the public data of each scene
while (batch := env.next_batch(rgb_size=512, depth_size=0, gsam=False)) is not None:
    while batch.active:                                 # indices into batch.episodes still flying
        obs = batch.obs                                 # arrays, one row per active episode
        batch.step([{"goal": [x, y]} or {"stop": True, "final": [x, y]} for each active episode])
print(env.results()[0])                                 # SR, NE, OSR, SPL as scored
```

The self-check and the grader serve the same API over a socket (`citynav.client.connect`), and
the episodes they hand out have no `goal` or trajectories.

### The starter

`/app/methods/main/` holds a deliberately plain baseline that uses no model and trains
nothing: it flies towards the landmark the description names (its outline's centre in
`scenes.json`, matched by name), stops there and names that centre as the target.

```
./train.sh                                  # no training; scores the starter on 200 training episodes
./run.sh <input_dir> <output_dir>           # fly every episode served at <input_dir>/sim.sock
python3 evaluate.py --limit 400 -- ./run.sh {input} /tmp/out    # your run.sh on training episodes, scored
```

`evaluate.py` serves training episodes the way the self-check does and scores them with the
same code. It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the policy: which models you use and how, what is trained and
how (imitation of the human or teacher flights, reinforcement learning in the simulator on the
training scenes, ...), prompts, maps and memory, search strategies, your own tools and
scripts, ensembling. You may use any checkpoint in `/opt/checkpoints` and any code in
`/opt/reference` and `/opt/citynav`.

You may not:

- obtain the validation or test scenes, episodes or targets by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service, the simulator it serves, or the grader;
- use the network, or any labelled data other than the data provided;
- edit the provided data;
- write labels, masks or answers yourself by looking at images;
- during a self-check or grading run, train or update any model weight or stored statistic on its inputs, or use one input sample when predicting another;
- during a self-check or grading run, use file names, geographic coordinates or pixel hashes to find the same object in a training sample and copy its labels.

**No single training run may exceed 4 hours of wall-clock time.** Wrap your training commands
in `timeout 4h`.

## Checking your progress

The validation episodes and their scenes are not in your container. To measure a policy on
them, submit your pipeline to the self-check. It runs the pipeline exactly the way the final
grader will (see "What you submit"), on the validation episodes instead of the test episodes,
and scores the flights:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation episodes, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
selfcheck --cancel [<n>]      # stop the check that is running (it ends as failed, nothing is scored)
```

The same is available as three tools, `selfcheck_submit`, `selfcheck_result` and
`selfcheck_cancel`. `selfcheck_submit` takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **2 hours 7 minutes** for the 2,826
  validation episodes (the grader's 4 hours, scaled from 5,311 episodes to 2,826); episodes
  not run by then end where they started, and episodes still flying end where they are.
- A check returns the success rate (`score`), NE, OSR, SPL, the success rate on each
  validation scene, how many episodes were not run or not stopped, how the run ended, how long
  it took and the end of its output.
- **It uses the same GPUs as your container.** A model you have loaded keeps its GPU memory,
  and a check that cannot get the memory it needs fails; a check and a training run slow
  each other down.
- One check runs at a time; `selfcheck --cancel` (the `selfcheck_cancel` tool) stops one that is stuck or no
  longer worth waiting for. The score is returned to 4 decimals and its breakdown to 3. Every answer carries a clock: the session time used and left.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a policy is. Using it to work out the validation
targets or to get at the validation scenes, for example with pipelines that probe the scores or
that send data back to your container, is not allowed.

## What you submit

When your time ends, `/app/methods/main/` is copied as it is and graded. Nothing else you
created is kept, so everything your pipeline needs, including trained weights, must be
inside that directory (it may read `/opt/checkpoints`, `/opt/reference` and `/opt/citynav`,
which are identical during grading). Nothing else from your container exists during grading:
not `/app/data`, not `/app/submissions`, not the self-check, and nothing you installed or wrote
outside `/app/methods/main`.

The grader runs, once:

```
/app/methods/main/run.sh <input_dir> <output_dir>
```

`run.sh` must be a regular file. It is executed as written if it starts with a `#!` line,
and by `bash` otherwise.

- `<input_dir>` holds `episodes.json` (the 5,311 test episodes, public fields only),
  `scenes.json` (the 6 test scenes' bounds, ground levels and named landmarks) and `sim.sock`,
  the simulator serving them: `citynav.client.connect(<input_dir>)`. Several processes may
  connect at once; each `next_batch()` hands out the next 200 episodes not yet handed out.
- The simulator records the flights; that record is what is scored. `<output_dir>` is yours
  for logs and is not read.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory.
- The whole run has **4 hours**. Episodes not run by then end where they started; episodes
  still flying end where they are.

The score is the success rate over the 5,311 test episodes, computed by the same code the
self-check uses.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
