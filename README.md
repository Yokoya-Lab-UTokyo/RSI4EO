[English](README.md) | [简体中文](README_zh.md)

<div align="center">

# The Last Remote Sensing Model Built by Humans?<br>Casting *Any* Earth Observation Task as Recursive Self-Improvement

**[Sijie Zhao](https://scholar.google.com/citations?user=o-GZavgAAAAJ&hl=en)**<sup>1\*</sup> &nbsp;
**[Zeqi Zhou](https://scholar.google.com/citations?user=_fZaSDkAAAAJ)**<sup>1\*</sup> &nbsp;
**[Heli Qi](https://scholar.google.com/citations?user=CH-rTXsAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**Xuanchao Fu**<sup>2</sup> &nbsp;
**Minghao Liu**<sup>1</sup> &nbsp;
**[Zhuo Zheng](https://scholar.google.com/citations?user=CREpn_AAAAAJ&hl=en)**<sup>3</sup> &nbsp;
**[Junshi Xia](https://scholar.google.com/citations?user=n1aKdTkAAAAJ&hl=en)**<sup>2</sup><br>
**[Junjue Wang](https://scholar.google.com/citations?user=H58gKSAAAAAJ&hl=en)**<sup>1,2</sup> &nbsp;
**[Weihao Xuan](https://scholar.google.com/citations?user=7e0W-2AAAAAJ&hl=en)**<sup>1,2†</sup> &nbsp;
**[Naoto Yokoya](https://scholar.google.com/citations?user=DJ2KOn8AAAAJ&hl=en)**<sup>1,2†</sup>

<sup>1</sup>The University of Tokyo &nbsp; <sup>2</sup>RIKEN &nbsp; <sup>3</sup>Stanford University

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2610.18845-b31b1b.svg)](https://arxiv.org/abs/2610.18845)
[![Project page](https://img.shields.io/badge/project-page-1f6feb.svg)](https://yokoya-lab-utokyo.github.io/RSI4EO/)
[![Models](https://img.shields.io/badge/models-Hugging%20Face-yellow.svg)](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO)
[![Tasks](https://img.shields.io/badge/tasks-16%20Harbor%20packages-blue.svg)](tasks)
[![License](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="RSI4EO overview">
</p>

**RSI4EO casts any Earth observation (EO) task as a harness, which defines what an agent may use (data, pretrained encoders, tools, compute), and a sealed verifier, which defines what counts as success and returns only scores. Given these two components, a general-purpose coding agent builds the EO model without human input and improves it recursively on its own outputs.**

## Highlights

- 🏆 **State of the art on all 10 EO tasks of five types**, against more than 1,000 published methods, with models built by an agent within 12 hours.
- 🏷️ **Few labels.** With 0.2–4.3% of the training labels, the agent-built models reach 72–108% of the state-of-the-art score obtained with all labels.
- 📈 **Stronger agents build stronger models.** On a single GPU, an agent surpasses the state of the art on eight of the 10 tasks, and newer agents keep raising the score, so EO models improve as agents do.
- 📦 **Everything to use, reproduce and extend.** 16 agent-built models, the code to train each of them from scratch on one GPU, the 16 task packages behind the main results, and a template for casting your own dataset as a task.

## News

- **2026-11-30**: Updated paper on [arXiv](https://arxiv.org/abs/2610.18845), now with 10 EO tasks. The 16 agent-built models are released on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO), with the code to train each of them on a single GPU ([`train/`](train)) and the 16 task packages ([`tasks/`](tasks)). The [project page](https://yokoya-lab-utokyo.github.io/RSI4EO/) shows the method and results at a glance.
- **2026-10-13**: First version of the paper on arXiv.

## Contents

- [What's in this repository](#whats-in-this-repository)
- [Quick start](#quick-start)
- [Method](#method)
- [Results](#results)
- [Models and tasks](#models-and-tasks)
- [License](#license) · [Citation](#citation)

## What's in this repository

| | What | Where |
|---|---|---|
| 🤖 **Models** | The 16 models of the main results, one per task and label setting: weights, inference code (`run.sh <input_dir> <output_dir>`) and a model card each | [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO) |
| 🔁 **Training recipes** | The code that retrains each of the 16 models from scratch on one GPU with fixed seeds, with the steps, time and memory of every stage | [`train/<model>/`](train) |
| 🧪 **Task packages** | The 16 [Harbor](https://github.com/harbor-framework/harbor) tasks of the main results: harness, verifier and grader. `build.py` downloads the data and pretrained weights from their official sources | [`tasks/<task>/`](tasks) |
| 🧩 **Task template** | A package with the task-specific parts left blank, which runs as a toy task out of the box | [`tasks/template/`](tasks/template) |

## Quick start

Requirements: Linux with NVIDIA GPUs, Python 3.10+, and for the task packages Docker with the NVIDIA Container Toolkit. Model names below follow the folders, e.g. `oem-full`, `lasers-full`, `pastis-few`.

### 1. Use a released model

```bash
pip install -U huggingface_hub
hf download UTokyo-Yokoya-Lab/RSI4EO --include "oem-full/*" --local-dir rsi4eo-models
cd rsi4eo-models/oem-full && bash run.sh /path/to/images /path/to/predictions
```

Each model card gives the input and output format, the Python packages and the pretrained encoders the model loads from `/opt/checkpoints/`. The built task package of the model (step 2) provides all of them. To use a model without building its package, download only the encoders it needs to those paths, for example:

```bash
hf download facebook/dinov2-large --local-dir /opt/checkpoints/hf/dinov2-large
```

[DINOv3 ViT-L/16 SAT-493M](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) is a gated repository: accept its license on its Hugging Face page first and download it with a read token. Each model card lists the paths the model needs and the source of each encoder, including the torchvision and VMamba weights, which are not on Hugging Face.

### 2. Train a model from scratch

Training runs inside the agent image of the model's task package, which holds the training data at `/app/data` and the pretrained encoders at `/opt/checkpoints`, the same environment the agent had:

```bash
cd tasks/oem-few
python3 build.py --raw /path/to/raw --out ../build/oem-few       # data + encoders, see the task's README
docker build -t rsi4eo/oem-few ../build/oem-few/environment
docker run --rm --gpus 1 --shm-size 32g \
  -v "$(git rev-parse --show-toplevel)/train/oem-few:/recipe" -v /path/to/scratch:/scratch \
  rsi4eo/oem-few bash -c 'RECIPE=/recipe WORK=/scratch/work OUT=/scratch/out bash /recipe/train.sh'
```

The BRIGHT and HRSID packages (`bright-*`, `hrsid-*`) are built in place, in the package folder itself (see the task's README); in step 3, run Harbor on them with `-p .`:

```bash
cd tasks/bright-few
python3 build.py --raw /path/to/raw                              # no --out
docker build -t rsi4eo/bright-few environment
```

The result in `$OUT/main/` is the same inference package as on Hugging Face. Training takes 5 to 35 hours on one GB200 GPU depending on the model; each recipe's README gives the stages, time and memory, and its switch for a quick end-to-end check of the chain. For `citynav-full`, `lasers-full`, `lrsgro-*` and `sevir-full`, the vision-language models or the training data are too large for the image: add the mounts of `../build/<task>/environment/docker-compose.yaml` to `docker run`.

### 3. Run an agent on a task

```bash
cd tasks/oem-few
python3 build.py --raw /path/to/raw --out ../build/oem-few
pip install harbor                                               # Harbor 0.24 or later

# reference solution: trains the starter and calls the verifier once
harbor run -p ../build/oem-few -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase is offline except for the model API
export OPENAI_API_KEY=...
harbor run -p ../build/oem-few -a codex -m openai/<model> -n 1 -y \
  --allow-agent-host api.openai.com --ak disable_web_search=true
```

The score on the hidden test set is in `jobs/<start time>/<trial>/verifier/reward.json`, the submitted model in `artifacts/methods/main/`, and every verifier call in `artifacts/selfcheck/submissions.jsonl`. [`tasks/README.md`](tasks/README.md) covers the other agents (Claude Code and any agent Harbor supports), the data that need registration, and the 16 packages.

### 4. Make your own task

```bash
cp -r tasks/template tasks/my-task
```

Fill in the data split, the task statement, a starter method, the metric and `build.py`; the verifier, the grader and the sandboxing of the submitted model are shared and already in place. [`tasks/template/README.md`](tasks/template/README.md) walks through the steps.

## Method

Earth observation models are still built by hand: for each new task, experts design a training recipe and tune it against a benchmark. We show that this loop can be handed to an agent.

- **Recursive self-improvement.** The agent trains each new generation of the model on the outputs of earlier ones, such as pseudo-labels and checkpoints, and the verifier decides which generation is kept.
- **One paradigm for many settings.** Learning from a handful of labels, training-free adaptation and other settings long studied separately become choices of the harness and the verifier.

## Results

Hidden-test scores of the models built by GPT-6-Astra in Codex within 12 hours on four GB200 GPUs. Brackets give the share of the training labels kept by each few-label model and the lead of each full-label model over the previous state of the art (SOTA). ↓ marks metrics where lower is better.

| Benchmark | Task | Metric | RSI4EO, few labels | RSI4EO, full labels | Previous SOTA |
|---|---|---|---:|---:|---|
| [OpenEarthMap](https://openaccess.thecvf.com/content/WACV2023/html/Xia_OpenEarthMap_A_Benchmark_Dataset_for_Global_High-Resolution_Land_Cover_Mapping_WACV_2023_paper.html) | land-cover mapping | mIoU | 60.0 (0.2%) | **71.6** (+4.1) | 67.5 ([PyramidMamba](https://arxiv.org/abs/2406.10828)) |
| [BRIGHT](https://doi.org/10.5194/essd-17-6217-2025) | building damage, optical + SAR | mIoU | 49.4 (0.5%) | **71.6** (+2.7) | 68.9 ([ensemble](https://doi.org/10.5194/essd-17-6217-2025)) |
| [HRSID](https://doi.org/10.1109/ACCESS.2020.3005861) | SAR ship instances | mask AP | 50.2 (1.2%) | **68.7** (+4.8) | 63.9 ([LFG-Net](https://github.com/Evarray/LFG-Net), [GCIE-Net](https://www.mdpi.com/2072-4292/18/15/2512)) |
| [PASTIS](https://doi.org/10.1109/ICCV48922.2021.00483) | crop types, Sentinel-2 time series | mIoU | 50.1 (1.4%) | **69.7** (+2.6) | 67.1 ([Exchanger + Mask2Former](https://arxiv.org/abs/2305.02086)) |
| [Open-Canopy](https://openaccess.thecvf.com/content/CVPR2025/html/Fogel_Open-Canopy_Towards_Very_High_Resolution_Forest_Monitoring_CVPR_2025_paper.html) | canopy height | MAE (m) ↓ | 2.72 (1.5%) | **2.44** (−0.08) | 2.52 ([PVTv2](https://doi.org/10.1007/s41095-022-0274-8)) |
| [WHU-Stereo](https://doi.org/10.1109/TGRS.2023.3245205) | stereo matching | D1 (%) ↓ |  | **8.95** (−1.05) | 10.00 ([Meta-MRGE](https://doi.org/10.1016/j.isprsjprs.2026.03.017)) |
| [SEVIR](https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html) | precipitation nowcasting | CSI-M |  | **47.61** (+2.40) | 45.21 ([SimCast](https://arxiv.org/abs/2510.07953)) |
| [LRS-GRO](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ZoomEarth_Active_Perception_for_Ultra-High-Resolution_Geospatial_Vision-Language_Tasks_CVPR_2026_paper.html) | large-image VQA, training-free | accuracy | **65.8** (4.3%) | **65.7** (+4.7) | 61.0 ([GazeEarth](https://arxiv.org/abs/2609.31747)) |
| [LaSeRS](https://arxiv.org/abs/2512.20013) | language-guided segmentation | gIoU |  | **78.7** (+8.2) | 70.5 ([FIRM-4B](https://arxiv.org/abs/2608.13980)) |
| [CityNav](https://arxiv.org/abs/2406.14240) | aerial navigation from language | SR (%) |  | **62.38** (+24.61) | 37.77 ([GeoReasoner](https://arxiv.org/abs/2610.41446)) |

- **Large margins.** With all labels, the lead over the previous state of the art reaches 24.6 points of success rate on CityNav and 8.2 gIoU on LaSeRS. On LRS-GRO, the agent trains no parameter, yet its pipeline around the frozen Qwen3-VL-8B outperforms every published method.
- **Few labels.** Six labeled tiles (0.2%) give 60.0 mIoU on OpenEarthMap, and 114 answered questions on LRS-GRO match all 2,656.
- **Low cost.** A full-label run of GPT-6-Astra costs 40 to 191 US dollars of model usage, where expert engineering takes weeks to months.

**Stronger agents build stronger models.** Nine agents on six-label OpenEarthMap, with the same harness, verifier and 12-hour budget (test mIoU; the starter pipeline gives 34.0):

| Family | Agents (older → newer generations) |
|---|---|
| GPT | GPT-5.5 51.7 → GPT-5.6-Sol 52.2 → GPT-6.1-Sol 59.6; flagship GPT-6-Astra **60.0** |
| Kimi | Kimi-K2.6 48.7 → Kimi-K3 57.0 → Kimi-K3.1-Pro 57.2 |
| Qwen3.8 (two sizes) | Qwen3.8-27B 39.5, Qwen3.8-Max 51.9 |

### Qualitative results

Predictions of the released models on test samples.

**OpenEarthMap.** Land cover from six labeled tiles (`oem-few`) and from all labels (`oem-full`).

<p align="center"><img src="assets/qualitative/oem.jpg" width="100%" alt="OpenEarthMap examples"></p>

**LRS-GRO.** Questions about small objects in large images, next to the answers of the published GazeEarth method.

<p align="center"><img src="assets/qualitative/lrs-gro.jpg" width="100%" alt="LRS-GRO examples"></p>

<details>
<summary><b>More examples: Open-Canopy, BRIGHT, HRSID, PASTIS, WHU-Stereo, SEVIR, LaSeRS</b></summary>

**Open-Canopy.** Canopy height next to the published PVTv2 model (predictions released by the Open-Canopy authors). PVTv2 underestimates the stand of tall trees and overestimates the sparse woodland.

<p align="center"><img src="assets/qualitative/open-canopy.jpg" width="100%" alt="Open-Canopy examples"></p>

**BRIGHT.** Building damage after the Libya flood and the Hawaii wildfire, from a pre-event optical image and a post-event SAR image.

<p align="center"><img src="assets/qualitative/bright.jpg" width="100%" alt="BRIGHT examples"></p>

**HRSID.** Ship instances in SAR images, in a port and over coastal waters.

<p align="center"><img src="assets/qualitative/hrsid.jpg" width="100%" alt="HRSID examples"></p>

**PASTIS.** Crop types from a Sentinel-2 time series; the last column marks wrongly classified pixels.

<p align="center"><img src="assets/qualitative/pastis.png" width="100%" alt="PASTIS examples"></p>

**WHU-Stereo.** Disparity from Gaofen-7 stereo pairs; the last column marks pixels with an error above 3 pixels.

<p align="center"><img src="assets/qualitative/whu-stereo.jpg" width="100%" alt="WHU-Stereo examples"></p>

**SEVIR.** Weather-radar forecasts 30 and 60 minutes ahead.

<p align="center"><img src="assets/qualitative/sevir.jpg" width="100%" alt="SEVIR examples"></p>

**LaSeRS.** Segmentation from free-form queries, including an implicit one: which cooling tower releases steam.

<p align="center"><img src="assets/qualitative/lasers.jpg" width="100%" alt="LaSeRS examples"></p>

The figures show samples of [OpenEarthMap](https://open-earth-map.org/attribution.html) (labels and imagery under the license of each source, CC BY-NC-SA 4.0 where none is stated), BRIGHT (labels and optical images under the license of each event's provider; SAR CC BY 4.0), HRSID, PASTIS (CC BY 4.0, modified Copernicus Sentinel data), Open-Canopy (Etalab Open License 2.0), WHU-Stereo, SEVIR (Registry of Open Data on AWS), LRS-GRO and LaSeRS (Apache-2.0). Please cite the original datasets when reusing them; their papers are linked in our paper.

</details>

## Models and tasks

Each row is one model of the main results, with its weights on Hugging Face, its training recipe and the task package it was built in.

| Model | Labels | Paper | Released | Training on one GPU (h) | Links |
|---|---|---:|---:|---:|---|
| OpenEarthMap | few | 59.98 | 60.14 | 11.9 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-few) · [training](train/oem-few) · [task](tasks/oem-few) |
| OpenEarthMap | full | 71.58 | 71.73 | 5.1 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-full) · [training](train/oem-full) · [task](tasks/oem-full) |
| BRIGHT | few | 49.42 | 46.14 | 9.6 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-few) · [training](train/bright-few) · [task](tasks/bright-few) |
| BRIGHT | full | 71.56 | 71.59 | 19.9 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-full) · [training](train/bright-full) · [task](tasks/bright-full) |
| HRSID | few | 50.18 | 50.02 | 12.6 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-few) · [training](train/hrsid-few) · [task](tasks/hrsid-few) |
| HRSID | full | 68.68 | 68.51 | 14.9 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full) · [training](train/hrsid-full) · [task](tasks/hrsid-full) |
| PASTIS | few | 50.13 | 49.25 | 13.5 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-few) · [training](train/pastis-few) · [task](tasks/pastis-few) |
| PASTIS | full | 69.72 | 69.73 | 6.2 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-full) · [training](train/pastis-full) · [task](tasks/pastis-full) |
| Open-Canopy (MAE ↓) | few | 2.723 | 2.722 | 10.4 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-few) · [training](train/ocanopy-few) · [task](tasks/ocanopy-few) |
| Open-Canopy (MAE ↓) | full | 2.435 | 2.436 | 15.4 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-full) · [training](train/ocanopy-full) · [task](tasks/ocanopy-full) |
| WHU-Stereo (D1 ↓) | full | 8.95 | 8.83 | 35.3 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/whustereo-full) · [training](train/whustereo-full) · [task](tasks/whustereo-full) |
| SEVIR | full | 47.61 | 47.60 | 27.7 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/sevir-full) · [training](train/sevir-full) · [task](tasks/sevir-full) |
| LRS-GRO | few | 65.76 | 65.76 | training-free | [pipeline](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-few) · [setup](train/lrsgro-few) · [task](tasks/lrsgro-few) |
| LRS-GRO | full | 65.74 | 65.74 | training-free | [pipeline](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-full) · [setup](train/lrsgro-full) · [task](tasks/lrsgro-full) |
| LaSeRS | full | 78.68 | 79.67 | 13.1 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lasers-full) · [training](train/lasers-full) · [task](tasks/lasers-full) |
| CityNav | full | 62.38 | 62.47 | 6.8 | [weights](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/citynav-full) · [training](train/citynav-full) · [task](tasks/citynav-full) |

"Paper" and "Released" are hidden-test scores of the model in the paper and of the released weights, with the metrics of the Results table. Each released model was retrained from scratch with the code in `train/` on one NVIDIA GB200 GPU with fixed seeds; the table gives its training time. Few-label BRIGHT varies more between runs, because GPU training is not bit-wise deterministic and its ten rounds of self-training from 14 labeled pairs amplify small numerical differences.

## License

- **Code**, including the task packages: [MIT License](LICENSE).
- **Model weights**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); the two OpenEarthMap models, the two BRIGHT models and the CityNav model follow the licenses of their data (OpenEarthMap, BRIGHT, and SensatUrban, from which the CityNav scenes are rendered), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Models that use DINOv3 are also subject to the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), included in their Hugging Face folders.
- Other pretrained models and the datasets keep their own licenses.

## Citation

```bibtex
@article{zhao2026rsi4eo,
  title   = {The Last Remote Sensing Model Built by Humans? Casting Any Earth Observation Task as Recursive Self-Improvement},
  author  = {Zhao, Sijie and Zhou, Zeqi and Qi, Heli and Fu, Xuanchao and Liu, Minghao and Zheng, Zhuo and Xia, Junshi and Wang, Junjue and Xuan, Weihao and Yokoya, Naoto},
  journal = {arXiv preprint arXiv:2610.18845},
  year    = {2026}
}
```

## Contact

For questions, please open an [issue](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/issues) or contact the corresponding authors.
