# RSI4EO tasks

The 16 task packages of the main table, one per setting: ten Earth-observation tasks, six of
them in both a few-label and a full-label setting. Each package is a
[Harbor](https://github.com/harbor-framework/harbor) task. It holds the agent's harness (data,
pretrained models, a starter method, the verifier, the rules) and the grader that scores the
submitted model once on the hidden test set.

The packages hold code and sample lists only. `build.py` in each package downloads the data and
pretrained weights from their official sources and lays them out.

## Tasks

| Package | Task | Type | Input | Metric | Labelled training samples | Agent time | Data (licence) | Access steps |
|---|---|---|---|---|---|---|---|---|
| [`oem-few`](oem-few) | OpenEarthMap land cover, 8 classes | Image interpretation (semantic segmentation) | RGB GeoTIFF, 0.2-0.5 m | mIoU | 6 tiles (+ 4,194 unlabelled) | 12 h | [OpenEarthMap](https://open-earth-map.org/) (labels under the licence of each source image, otherwise CC BY-NC-SA 4.0); [xBD](https://xview2.org/dataset) images (CC BY-NC-SA 4.0) | xBD registration; DINOv3 |
| [`oem-full`](oem-full) | same | Image interpretation (semantic segmentation) | same | mIoU | 2,700 tiles (+ 1,500 unlabelled) | 12 h | same | xBD registration; DINOv3 |
| [`bright-few`](bright-few) | BRIGHT building damage, 4 classes | Image interpretation (change segmentation) | pre-event optical + post-event SAR pair, 1024 x 1024 | mIoU | 14 pairs (+ 2,904 unlabelled) | 12 h | [BRIGHT](https://huggingface.co/datasets/Kullervo/BRIGHT) (CC BY 4.0 / CC BY-SA 4.0; optical images under their providers' terms) | DINOv3 |
| [`bright-full`](bright-full) | same | Image interpretation (change segmentation) | same | mIoU | 2,918 pairs | 12 h | same | DINOv3 |
| [`hrsid-few`](hrsid-few) | HRSID ships | Image interpretation (instance segmentation) | SAR chip, 800 x 800 | COCO mask AP | 36 images (+ 3,054 unlabelled) | 12 h | [HRSID](https://github.com/chaozhong2010/HRSID) (no data licence stated) | DINOv3 |
| [`hrsid-full`](hrsid-full) | same | Image interpretation (instance segmentation) | same | COCO mask AP | 3,090 images | 12 h | same | DINOv3 |
| [`pastis-few`](pastis-few) | PASTIS crop type, 19 classes | Image interpretation (time-series segmentation) | Sentinel-2 series, 10 bands, 128 x 128 at 10 m | mIoU | 20 series (+ 1,435 unlabelled) | 12 h | [PASTIS-HD](https://huggingface.co/datasets/IGNF/PASTIS-HD) (Etalab 2.0) | DINOv3 |
| [`pastis-full`](pastis-full) | same | Image interpretation (time-series segmentation) | same | mIoU | 1,455 series | 12 h | same | DINOv3 |
| [`ocanopy-few`](ocanopy-few) | Open-Canopy canopy height | Quantitative retrieval (pixel regression) | SPOT 6-7 RGB + NIR, 1.5 m | 1 - MAE / 8 m | 1,000 tiles (+ 65,339 unlabelled) | 12 h | [Open-Canopy](https://huggingface.co/datasets/AI4Forest/Open-Canopy) (Etalab 2.0) | DINOv3 |
| [`ocanopy-full`](ocanopy-full) | same | Quantitative retrieval (pixel regression) | same | 1 - MAE / 8 m | 66,339 tiles | 12 h | same | DINOv3 |
| [`lrsgro-few`](lrsgro-few) | LRS-GRO, training-free | Vision-language (visual question answering) | large RGB image + question | accuracy | 114 answered questions (+ 2,542 unanswered) | 12 h | [LRS-GRO](https://huggingface.co/datasets/HappyBug/LRS-GRO) (no licence stated) | none |
| [`lrsgro-full`](lrsgro-full) | same | Vision-language (visual question answering) | same | accuracy | 2,656 answered questions | 12 h | same | none |
| [`whustereo-full`](whustereo-full) | WHU-Stereo, Gaofen-7 | Photogrammetry (stereo disparity) | left + right panchromatic image, 1024 x 1024 | 1 - D1 (3 px) | 1,220 pairs (+ 233 without ground truth) | 12 h | [WHU-Stereo](https://github.com/Sheng029/WHU-Stereo) (no licence stated) | DINOv3 |
| [`sevir-full`](sevir-full) | SEVIR radar VIL | Spatiotemporal forecasting (precipitation nowcasting) | 13 frames, 384 x 384 at 1 km | CSI-M | 11,906 events (35,718 samples) | 12 h | [SEVIR](https://registry.opendata.aws/sevir/) (no restrictions) | none |
| [`lasers-full`](lasers-full) | LaSeRS | Vision-language (reasoning segmentation) | image + text query | gIoU | 23,939 queries | 12 h | [LaSeRS](https://huggingface.co/datasets/earth-insights/LaSeRS) (Apache-2.0) | DINOv3 |
| [`citynav-full`](citynav-full) | CityNav | Vision-language (language-goal aerial navigation) | description + simulator views | success rate (within 20 m) | 22,001 episodes | 12 h | [CityNav](https://github.com/water-cookie/citynav) (CC BY 4.0); [SensatUrban](https://github.com/QingyongHu/SensatUrban) point clouds | SensatUrban request form; DINOv3 |

All 16 run with 4 GPUs, 32 CPUs and 512 GB of memory; the submitted model gets up to 4 hours of
inference on the test set (8 hours for LRS-GRO). No single training run may exceed 4 hours
(LRS-GRO is training-free). Every score is in [0, 1], higher is better. Each package's
`README.md` gives the full setting: the validation and test sizes, what the agent is given, and
the score of the reference solution. Please check each dataset's terms of use before building.

## Package layout

| File | What it does |
|---|---|
| `task.toml` | Harbor configuration: resources (4 GPUs, 32 CPUs), the 12-hour agent limit, no network in the agent phase, the verifier's address |
| `instruction.md` | the task as the agent reads it: the task, the data, the rules, what to submit |
| `environment/Dockerfile`, `requirements.txt` | the agent's container |
| `environment/methods/main/` | the starter method (for example EfficientNet-B0 + FPN), which the agent may change or replace; the grader takes whatever is in `/app/methods/main` at the end |
| `environment/tools/selfcheck`, `environment/evaluator/` | the verifier: a service that runs the agent's pipeline on validation data the agent never sees and returns only the scores, using the same metric code as the grader |
| `tests/` | the grader: runs the submitted `/app/methods/main/run.sh` once on the hidden test set and scores it |
| `solution/solve.sh` | the reference solution: trains the starter as shipped and calls the verifier once |
| `splits/*.txt` | sample lists: labelled training samples, unlabelled pool, verifier set, test set, each mapped to its official source |
| `build.py` | downloads the data and pretrained weights from their official sources, checks them against pinned hashes and puts them where the images expect them |
| `check_common.py` | checks that the files the agent side, the verifier and the grader must share (metric code, requirements, the common part of the Dockerfiles) are identical |
| `README.md` | the setting, how to build and run, the licences |

## Build

```bash
cd tasks/<package>
export HF_TOKEN=<your Hugging Face read token>     # for DINOv3, see below
python3 build.py --raw <raw data dir> --out ../build/<package>
```

Each package's `README.md` gives its exact commands, the disk space it needs and what
`--download` can fetch by itself. Most packages write the built task to `tasks/build/<package>`;
BRIGHT and HRSID are built in place, in the package folder itself.

Steps only you can do:

- **DINOv3 weights** (13 packages): request access to
  [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
  on Hugging Face and create a read token. The other encoders, the vision-language models and
  the reference code are public and downloaded at pinned versions.
- **xBD** (`oem-few`, `oem-full`): 1,162 OpenEarthMap tiles take their RGB from xBD, which is
  distributed after registration at [xview2.org](https://xview2.org/dataset), as OpenEarthMap
  itself does. Download the pre-disaster images there and put them under `<raw data dir>` as the
  package's `README.md` describes.
- **SensatUrban** (`citynav-full`): the point clouds are shared through the
  [request form](https://github.com/QingyongHu/SensatUrban) of their authors.
- **Downloads by hand** (`hrsid-*`, `whustereo-full`): these datasets are shared through the
  Google Drive links in their official repositories. `build.py --download` tries the HRSID link,
  but Google Drive may refuse scripted downloads; otherwise download the archive yourself into
  `<raw data dir>`.

## Run

Install [Harbor](https://github.com/harbor-framework/harbor) (`uv tool install harbor` or
`pip install harbor`). The tasks need Harbor 0.24 or later; the commands below follow the
options of Harbor 0.27. The tasks need Docker on Linux with the NVIDIA Container
Toolkit, 4 GPUs and a driver supporting CUDA 13.0. Building the images needs network access.
Run the commands from the package folder; for BRIGHT and HRSID, which are built in place, use `-p .`.

```bash
# the reference solution (solution/solve.sh)
harbor run -p ../build/<package> -a oracle

# Codex
export OPENAI_API_KEY=<your key>
harbor run -p ../build/<package> -a codex -m openai/<model> \
  --allow-agent-host api.openai.com --ak disable_web_search=true

# Claude Code
export ANTHROPIC_API_KEY=<your key>
harbor run -p ../build/<package> -a claude-code -m anthropic/<model> \
  --allow-agent-host api.anthropic.com --ak disable_web_search=true
```

Any agent Harbor supports can be used the same way (`harbor run --help`, and the list in
[Harbor's agent docs](https://github.com/harbor-framework/harbor/blob/main/docs-mintlify/agents/pre-integrated-agents.mdx)).
API keys are read from the environment. The agent phase has no network (`network_mode =
"no-network"` in `task.toml`); `--allow-agent-host` lets the model API through, during the agent
phase only. With Docker this needs the nftables kernel features of Harbor's egress control (see
[network policies](https://github.com/harbor-framework/harbor/blob/main/docs-mintlify/tasks/network-policies.mdx)).
`disable_web_search=true` turns off the agent's built-in web search, which would run outside the
container.

Results go to `jobs/<start time>/<trial>/` (`-o` sets another directory):

| File | Content |
|---|---|
| `verifier/reward.json` | the final score on the hidden test set (Harbor calls the grading phase "verifier") |
| `verifier/metrics.json` | per-class or per-subset scores, inference time, how the inference run ended |
| `artifacts/methods/main/` | the submitted pipeline: code and weights |
| `artifacts/selfcheck/submissions.jsonl` | every call to the verifier with its time and scores |

The test labels are for the grader only. They are built into `tests/` and the grader's image;
do not mount or copy them anywhere the agent can read, or the score no longer measures what the
agent built.

## Make your own task

[`template/`](template) is a package with the task-specific parts left blank. To turn your own
dataset into a task, prepare:

1. **a split**: the labelled training samples, an optional unlabelled pool, a verifier set and a
   hidden test set, written as sample lists in `splits/`;
2. **the task statement** in `instruction.md`: what to predict, the data format, the output
   format; the general rules (no network, time limits, the verifier, the submission directory)
   are already there;
3. **a starter method** in `environment/methods/main/` with a `run.sh` that writes predictions;
4. **the metric** in `common/task_metric.py`, shared by the verifier and the grader;
5. **`build.py`**, which lays out your data.

Then run `check_common.py`, build, and run the reference solution once to check that the
verifier and the grader give the score you expect. `template/README.md` walks through the steps.
