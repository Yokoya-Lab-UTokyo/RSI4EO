[English](README.md) | [简体中文](README_zh.md)

<div align="center">

# The Last Remote Sensing Model Built by Humans?<br>Casting *Any* Earth Observation Task as Recursive Self-Improvement

**[Sijie Zhao](https://scholar.google.com/citations?user=o-GZavgAAAAJ&hl=en)**<sup>1,2\*</sup> &nbsp;
**[Zeqi Zhou](https://scholar.google.com/citations?user=_fZaSDkAAAAJ)**<sup>1,2\*</sup> &nbsp;
**[Heli Qi](https://scholar.google.com/citations?user=CH-rTXsAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**[Xuanchao Fu](https://scholar.google.com/citations?user=D0IIjfUAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**[Zhuo Zheng](https://scholar.google.com/citations?user=CREpn_AAAAAJ&hl=en)**<sup>3</sup> &nbsp;
**[Junshi Xia](https://scholar.google.com/citations?user=n1aKdTkAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**[Junjue Wang](https://scholar.google.com/citations?user=H58gKSAAAAAJ&hl=en)**<sup>1,2</sup><br>
**[Weihao Xuan](https://scholar.google.com/citations?user=7e0W-2AAAAJ&hl=en)**<sup>1,2†</sup> &nbsp;
**[Naoto Yokoya](https://scholar.google.com/citations?user=DJ2KOn8AAAAJ&hl=en)**<sup>1,2†</sup>

<sup>1</sup>The University of Tokyo &nbsp; <sup>2</sup>RIKEN &nbsp; <sup>3</sup>Stanford University

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2610.18845-b31b1b.svg)](https://arxiv.org/abs/2610.18845)
![Status](https://img.shields.io/badge/status-ongoing-orange.svg)
[![Models](https://img.shields.io/badge/models-Hugging%20Face-yellow.svg)](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO)
[![Code](https://img.shields.io/badge/training%20code-available-brightgreen.svg)](train)
[![License](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)

</div>

> [!NOTE]
> **The 16 models of the paper are released, with the code that trains each of them from scratch on a single GPU (the two LRS-GRO pipelines need no training).** See [Models](#models).
> This is an ongoing project: we are scaling up the experiments to more EO tasks and agents and will update the paper with the results.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="RSI4EO overview">
</p>

<p align="center"><em>
RSI4EO casts any EO task as a harness and a verifier. The harness defines what the agent may use and the verifier defines what counts as success. (a) A general-purpose coding agent writes and trains the EO model and receives only the scores of the sealed verifier. (b) Each generation of the model is built from the outputs of the previous one, and the verifier decides which generation is kept. The resulting models surpass the state of the art on all 10 tasks.
</em></p>

## News

- **2026-11-26**: Released the 16 models of the main results on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO), with their inference code and the code to train each of them from scratch ([`train/`](train)); the two LRS-GRO pipelines need no training.
- **2026-10-13**: The first version of the paper is on [arXiv](https://arxiv.org/abs/2610.18845).

## Highlights

Earth observation (EO) models are still built by hand: for each new task, experts design a training recipe and tune it against a benchmark. We show that this loop can be handed to an agent.

- **A paradigm for building EO models.** Any verifiable task becomes a **harness**, which defines what the agent may use, and a **verifier**, which defines what counts as success. The many verification sources of EO (labeled benchmarks, independent sensors, physical models, repeated observation of the same place) become objectives that agents optimize directly, and learning settings become choices of these two components.
- **An open EO task suite.** We release the tasks of the paper as harness and verifier pairs that any agent can run in offline [Harbor](https://github.com/harbor-framework/harbor) containers. They cover optical, SAR, optical–SAR and multispectral time-series imagery as well as natural-language questions, with pixel-level, instance-level, continuous and textual outputs, and include a training-free task.
- **Evidence across tasks, labels and agents.** Agent-built models surpass the state of the art on all 10 tasks, on LRS-GRO without training any parameter and already from 114 answered questions. On OpenEarthMap, two agents with different working styles both surpass it, one of them from 11% of the labels. With the task fixed, stronger agents build stronger models, so EO models improve as agents do.

## How it works

**Task = harness + verifier.** An EO task is a pair *T = (H, V)*.

- The **harness** *H* gives the agent what an EO researcher would start from: labeled training data, an unlabeled pool where the task provides one, pretrained encoders without decoders or task heads (DINOv3 ViT-L/16 pretrained on satellite imagery, DINOv2 ViT-L/14, ResNet-18 to ResNet-101, EfficientNet-B0), the Python deep-learning and geospatial stack together with QGIS, SAGA and GDAL, and a deliberately plain starter pipeline (EfficientNet-B0 + FPN). Each task adds the standard tools of its field, such as detection libraries for HRSID and the Swin and VMamba backbones for BRIGHT. The question-answering task instead provides only the vision-language model Qwen3-VL-8B. The agent has four GB200 GPUs and 12 hours in an offline container, and no single training run may exceed 4 hours.
- The **verifier** *V* is sealed. It runs in a separate container that holds the validation data, executes a submitted pipeline exactly as the final grader will, and returns only scores: the task metric with its breakdown by class, object size, height range or question type, and the inference time. The agent never sees validation images or labels, and may query the verifier as often as it likes.
- When the agent stops or the budget ends, its final pipeline is evaluated once on a hidden test set. The submission must contain networks that the agent trained, except on the training-free task, where no parameter may be updated.

**Recursive improvement.** Each model the agent trains from the outputs of earlier models is a generation. Its outputs, such as pseudo-labels and class probabilities on the unlabeled pool, checkpoints and out-of-fold predictions, become the training material for the next generation, and the verifier decides which generation is kept. The agent designs this recursion itself; the task instruction permits such methods but prescribes none. Across the runs, the mechanisms work at the level of the data (teacher–student training on pseudo-labels), the parameters (starting from or averaging earlier checkpoints) and the predictions (models trained on the agent's own predictions).

**Learning settings as choices of harness and verifier.** Learning from few labels restricts the labeled data in the harness, training-free adaptation removes trainable parameters from it, a label-budget search asks for the smallest training set that passes a target score, and domain adaptation places the verifier on a target domain. The agent, the verifier interface and the final evaluation stay the same.

## Tasks

Ten EO tasks of five types that differ in sensor, output and source of ground truth. Every benchmark yields a full-label task, and six of them also a few-label task. Benchmark names link to their original papers.

| Benchmark | Task | Input | Classes | Metric | Train | Verifier | Test | Few-label task |
|---|---|---|---:|---|---:|---:|---:|---|
| [OpenEarthMap](https://openaccess.thecvf.com/content/WACV2023/html/Xia_OpenEarthMap_A_Benchmark_Dataset_for_Global_High-Resolution_Land_Cover_Mapping_WACV_2023_paper.html) | land-cover mapping | RGB, 0.25–0.5 m | 8 | mIoU | 2,700 | 300 | 500 | 6 tiles, one per continent (0.2%) |
| [BRIGHT](https://doi.org/10.5194/essd-17-6217-2025) | building damage | optical + SAR pairs | 4 | mIoU | 2,918 | 450 | 878 | 14 pairs, one per event (0.5%) |
| [HRSID](https://doi.org/10.1109/ACCESS.2020.3005861) | ship instances | SAR, 0.5–3 m | 1 | mask AP | 3,090 | 552 | 1,962 | 36 images from 36 scenes (1.2%) |
| [PASTIS](https://doi.org/10.1109/ICCV48922.2021.00483) | crop-type mapping | Sentinel-2 time series | 19 | mIoU | 1,455 | 482 | 496 | 20 series, five per tile (1.4%) |
| [Open-Canopy](https://openaccess.thecvf.com/content/CVPR2025/html/Fogel_Open-Canopy_Towards_Very_High_Resolution_Forest_Monitoring_CVPR_2025_paper.html) | canopy height | SPOT 6–7 RGB + NIR, 1.5 m | – | MAE (m) | 66,339 | 7,369 | 13,675 | 1,000 tiles, spread over France (1.5%) |
| [WHU-Stereo](https://doi.org/10.1109/TGRS.2023.3245205) | stereo matching | Gaofen-7 panchromatic stereo pairs | – | D1 (%) | 1,220 | 122 | 415 | – |
| [SEVIR](https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html) | precipitation nowcasting | weather-radar VIL, past 65 min | – | CSI-M | 35,718 | 9,060 | 12,159 | – |
| [LRS-GRO](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ZoomEarth_Active_Perception_for_Ultra-High-Resolution_Geospatial_Vision-Language_Tasks_CVPR_2026_paper.html) | large-image VQA, training-free | RGB, up to 27,328 px, + question | – | accuracy | 2,656 | 855 | 9,734 | 114 answers, six per question type (4.3%) |
| [LaSeRS](https://arxiv.org/abs/2512.20013) | language-guided segmentation | RGB + free-form query | 122 | gIoU | 23,939 | 1,600 | 1,158 | – |
| [CityNav](https://arxiv.org/abs/2406.14240) | aerial navigation from language | orthophoto, DSM, landmarks + text | – | SR (%) | 22,002 | 2,826 | 5,311 | – |

BRIGHT and PASTIS count the background as a class. LRS-GRO, LaSeRS and CityNav count questions, queries and episodes. LRS-GRO forbids any training, so its labels serve only as examples and for local validation. Open-Canopy and WHU-Stereo are scored against airborne LiDAR, SEVIR against the radar frames observed afterwards, and CityNav by flying each policy in closed loop over held-out city blocks. On OpenEarthMap, two further label-budget tasks hold the first 300 or 600 tiles ranked without labels by k-center on frozen DINOv3 features.

## Models

The 16 models of the main results, one for each task and label setting, are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO) with their inference code, and the code that trains each of them from scratch on a single GPU is in [`train/`](train); for the two training-free LRS-GRO pipelines it only assembles the pipeline. Each folder has its own README with the inputs, the steps, the time and memory on one GPU, and the command to run.

| Task | Labels | Metric | Paper | Released model | Difference | Training on one GPU (GPU·h) | Weights and inference code | Training code |
|---|---|---|---:|---:|---:|---:|---|---|
| OpenEarthMap | few | mIoU | 59.98 | 60.14 | +0.16 | 11.9 | [oem-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-few) | [`train/oem-few`](train/oem-few) |
| OpenEarthMap | full | mIoU | 71.58 | 71.73 | +0.15 | 5.1 | [oem-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-full) | [`train/oem-full`](train/oem-full) |
| BRIGHT | few | mIoU | 49.42 | 46.14 | −3.28 | 9.6 | [bright-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-few) | [`train/bright-few`](train/bright-few) |
| BRIGHT | full | mIoU | 71.56 | 71.59 | +0.03 | 19.9 | [bright-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-full) | [`train/bright-full`](train/bright-full) |
| HRSID | few | mask AP | 50.18 | 50.02 | −0.16 | 12.6 | [hrsid-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-few) | [`train/hrsid-few`](train/hrsid-few) |
| HRSID | full | mask AP | 68.68 | 68.51 | −0.17 | 14.9 | [hrsid-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full) | [`train/hrsid-full`](train/hrsid-full) |
| PASTIS | few | mIoU | 50.13 | 49.25 | −0.88 | 13.5 | [pastis-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-few) | [`train/pastis-few`](train/pastis-few) |
| PASTIS | full | mIoU | 69.72 | 69.73 | +0.01 | 6.2 | [pastis-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-full) | [`train/pastis-full`](train/pastis-full) |
| Open-Canopy | few | MAE (m) ↓ | 2.723 | 2.722 | −0.001 | 10.4 | [ocanopy-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-few) | [`train/ocanopy-few`](train/ocanopy-few) |
| Open-Canopy | full | MAE (m) ↓ | 2.435 | 2.436 | +0.001 | 15.4 | [ocanopy-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-full) | [`train/ocanopy-full`](train/ocanopy-full) |
| WHU-Stereo | full | D1 (%) ↓ | 8.95 | 8.83 | −0.12 | 35.3 | [whustereo-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/whustereo-full) | [`train/whustereo-full`](train/whustereo-full) |
| SEVIR | full | CSI-M | 47.61 | 47.60 | −0.01 | 27.7 | [sevir-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/sevir-full) | [`train/sevir-full`](train/sevir-full) |
| LRS-GRO (training-free) | few | accuracy | 65.76 | 65.76 | 0.00 | – | [lrsgro-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-few) | [`train/lrsgro-few`](train/lrsgro-few) |
| LRS-GRO (training-free) | full | accuracy | 65.74 | 65.74 | 0.00 | – | [lrsgro-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-full) | [`train/lrsgro-full`](train/lrsgro-full) |
| LaSeRS | full | gIoU | 78.68 | 79.67 | +0.99 | 13.1 | [lasers-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lasers-full) | [`train/lasers-full`](train/lasers-full) |
| CityNav | full | SR (%) | 62.38 | 62.47 | +0.09 | 6.8 | [citynav-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/citynav-full) | [`train/citynav-full`](train/citynav-full) |

"Paper" is the hidden-test score of the model reported in the paper, "Released model" that of the released weights, and "Difference" the released score minus the paper score, in the units of the metric. "Training on one GPU" is the total training time of the released model on one NVIDIA GB200 GPU, as reported in the README of its training folder; the LRS-GRO pipelines train no parameter.

## Reproducibility

Every released model except the two training-free LRS-GRO pipelines was trained again from scratch with the code in `train/`, on a single GPU and with fixed random seeds, and all 16 were scored on the hidden test set by the grader of their task. The released weights are the weights of this run, not those of the run in the paper. 15 of the 16 released models are within 1 point of the paper, and the two LRS-GRO pipelines, which use the frozen Qwen3-VL-8B, give the paper's score exactly. The exception is few-label BRIGHT: GPU training is not bit-wise deterministic, and its ten rounds of self-training from 14 labelled pairs amplify small numerical differences, mainly in how buildings are split into the three damage levels.

## Results

### One agent across 10 tasks

Hidden-test scores of the models built by Codex with GPT-6-Astra within 12 hours on four GB200 GPUs, against the starter pipeline of the harness and the best published result under each benchmark's standard protocol. Lower is better for the MAE of Open-Canopy and the D1 of WHU-Stereo. "–" marks a score that is not available.

| Benchmark | Metric | Few labels<br>Starter | Few labels<br>RSI4EO | Full labels<br>Starter | Full labels<br>RSI4EO | Previous SOTA |
|---|---|---:|---:|---:|---:|---|
| OpenEarthMap | mIoU | 34.0 | **60.0** | – | **71.6** | 67.5 (PyramidMamba) |
| BRIGHT | mIoU | 37.3 | **49.4** | 61.8 | **71.6** | 68.9 (ensemble) |
| HRSID | mask AP | 36.8 | **50.2** | – | **68.7** | 63.9 (LFG-Net, GCIE-Net) |
| PASTIS | mIoU | 14.0 | **50.1** | 53.0 | **69.7** | 67.1 (Exchanger + Mask2Former) |
| Open-Canopy | MAE (m) ↓ | – | **2.72** | 4.03 | **2.44** | 2.52 (PVTv2) |
| WHU-Stereo | D1 (%) ↓ | | | 25.61 | **8.95** | 10.00 (Meta-MRGE) |
| SEVIR | CSI-M | | | 38.52 | **47.61** | 45.21 (SimCast) |
| LRS-GRO (training-free) | accuracy | 58.1 | **65.8** | 58.1 | **65.7** | 61.0 (GazeEarth) |
| LaSeRS | gIoU | | | 56.0 | **78.7** | 70.5 (FIRM-4B) |
| CityNav | SR (%) | | | 22.54 | **62.38** | 37.77 (GeoReasoner) |

With full labels, the margin over the previous state of the art is 24.6 points of success rate on CityNav, 8.2 gIoU on LaSeRS, 4.8 mask AP on HRSID, 4.7 points of accuracy on LRS-GRO, 4.1 mIoU on OpenEarthMap, 2.7 mIoU on BRIGHT, 2.6 mIoU on PASTIS, 2.4 points of CSI-M on SEVIR, 1.05 points of D1 on WHU-Stereo and 0.08 m of MAE on Open-Canopy. Empty cells are tasks without a few-label version. On LRS-GRO, the agent trains no parameter, yet its pipeline around the frozen Qwen3-VL-8B outperforms every published method, including models trained for large-image question answering. Each full-label run costs 40 to 191 US dollars of model usage and at most 48 GPU hours, where expert engineering takes weeks to months.

OpenEarthMap reports 8-class mIoU on the official validation split, which serves as the test split because its test labels are withheld. The full comparison with published methods is in the paper.

### Strong models from few labels

<p align="center">
  <img src="assets/labels.png" width="100%" alt="Few-label results on six benchmarks and the OpenEarthMap label budget">
</p>

<p align="center"><em>
(a) The share of the training labels that the few-label task of each benchmark keeps (grey) and its score as a share of the full-label score (blue). (b) Hidden-test mIoU on OpenEarthMap as the harness holds 6, 300, 600 or all 2,700 labeled tiles.
</em></p>

On LRS-GRO, the pipeline built from 114 answered questions matches the one built from all 2,656 answers and surpasses every published method. On OpenEarthMap, six labeled tiles (0.2%) yield 60.0 mIoU, above a UNet trained on the full training set (57.8). On Open-Canopy, 1,000 labeled tiles (1.5%) reach a lower error than Scale-MAE, DeepLabv3 and a CLIP-pretrained ViT-B trained on all 66,339 tiles. With 300 tiles (11%) and no unlabeled pool, Claude-Opus-5.5 already surpasses all 11 published methods on OpenEarthMap, each trained on 2,500 to 3,000 labeled tiles; from 600 tiles (22%), both agents do. Most of the value of the training labels lies in the first few hundred tiles.

| Labeled tiles | Share | Unlabeled tiles | GPT-6-Astra | Claude-Opus-5.5 |
|---:|---:|---:|---:|---:|
| 6 | 0.2% | 4,194 | **60.0** | 56.7 |
| 300 | 11% | 0 | 64.3 | **67.8** |
| 600 | 22% | 0 | **69.4** | 68.6 |
| 2,700 | 100% | 1,500 | **71.6** | 70.8 |
| *Previous SOTA, all labels* | | | 67.5 | 67.5 |

### Stronger agents build stronger models

Five agents on six-label OpenEarthMap, each given the same harness, verifier and 12-hour budget. The verifier column gives the best verifier score of each run.

| Agent | Interface | Verifier | Test mIoU |
|---|---|---:|---:|
| Starter pipeline | – | – | 34.0 |
| Qwen3.8-27B | Claude Code | 40.8 | 39.5 |
| Qwen3.8-Max | Claude Code | 53.3 | 51.9 |
| Kimi-K3 | Claude Code | 57.3 | 55.5 |
| Claude-Opus-5.5 | Claude Code | 58.1 | 56.7 |
| GPT-6-Astra | Codex | 61.9 | **60.0** |

Every agent raises the starter, by up to 26.0 mIoU. The four strongest arrive independently at the same recipe: a pretrained ViT-L encoder with a decoder of their own, self-training on the unlabeled pool and multi-scale test-time augmentation. Since only the agent changes, the EO model improves directly with the agent that builds it, and every advance in agents turns into better EO models without new human engineering.

The two strongest agents work in different styles. With six tiles, GPT-6-Astra submits 342 pipelines to the verifier along a deep self-training lineage, whereas Claude-Opus-5.5 submits 43 in fewer and larger steps. GPT-6-Astra leads with six tiles and Claude-Opus-5.5 with 300 tiles, and from 600 tiles upward, their scores lie within one point of each other.

## Qualitative results

Predictions of the released models on test samples. Each figure shows the full-label model of its benchmark (`<name>-full`), and OpenEarthMap also shows the six-label model (`oem-few`). The examples show good predictions on typical scenes: among the test samples (a random subset of them for HRSID, LaSeRS and LRS-GRO) on which our model ranks in the top quarter by its per-sample score, ten were drawn at random and two that differ in scene were kept. On Open-Canopy and LRS-GRO, the examples are samples on which our model does better than the compared method, so these two figures do not show the average difference; the [results tables](#results) do.

**OpenEarthMap.** Land cover of a dense informal settlement in Dar es Salaam and of a suburb of Shanghai with greenhouse fields, predicted by the model trained on six labeled tiles (`oem-few`) and by the full-label model (`oem-full`); with six tiles the greenhouses are partly taken for buildings, and the full-label model separates them.

<p align="center">
  <img src="assets/qualitative/oem.jpg" width="100%" alt="OpenEarthMap examples">
</p>

**BRIGHT.** Damage levels of buildings after the Libya flood and the Hawaii wildfire, predicted from a pre-event optical image and a post-event SAR image.

<p align="center">
  <img src="assets/qualitative/bright.jpg" width="100%" alt="BRIGHT examples">
</p>

**HRSID.** Ship instances in SAR images: large ships moored along a quay among strong returns from the port, and nine small ships scattered over coastal waters.

<p align="center">
  <img src="assets/qualitative/hrsid.jpg" width="100%" alt="HRSID examples">
</p>

**PASTIS.** Crop types mapped from a Sentinel-2 time series, for large regular parcels with many crops and for irregular parcels of meadow, sorghum and rapeseed; the last column marks the wrongly classified pixels.

<p align="center">
  <img src="assets/qualitative/pastis.png" width="100%" alt="PASTIS examples">
</p>

**Open-Canopy.** Canopy height of a dense forest with a stand of tall trees and of a sparse woodland, next to the predictions of the published PVTv2 model as released by the Open-Canopy authors; PVTv2 underestimates the tall stand and overestimates the sparse woodland.

<p align="center">
  <img src="assets/qualitative/open-canopy.jpg" width="100%" alt="Open-Canopy examples">
</p>

**WHU-Stereo.** Disparity from Gaofen-7 stereo pairs over a village with woods and paddy fields in Yingde and a village beside a highway in Kunming; the last column marks pixels whose error exceeds 3 pixels.

<p align="center">
  <img src="assets/qualitative/whu-stereo.jpg" width="100%" alt="WHU-Stereo examples">
</p>

**SEVIR.** Weather-radar VIL forecast 30 and 60 minutes ahead, for a rain band with an isolated convective cell and for an irregular storm system.

<p align="center">
  <img src="assets/qualitative/sevir.jpg" width="100%" alt="SEVIR examples">
</p>

**LRS-GRO.** Two questions about small objects in large images, on the color of a cooling tower and on whether an aircraft is taxiing, next to the answers of the published GazeEarth method taken from its officially released per-question predictions.

<p align="center">
  <img src="assets/qualitative/lrs-gro.jpg" width="100%" alt="LRS-GRO examples">
</p>

**LaSeRS.** Segmentation from free-form queries: an implicit query that asks which of two cooling towers releases steam, and a query that asks for both a cargo ship and the storage tanks of a port.

<p align="center">
  <img src="assets/qualitative/lasers.jpg" width="100%" alt="LaSeRS examples">
</p>

**Datasets and image licenses.** The figures show samples of the following datasets. Please cite the original papers when reusing them.

- OpenEarthMap ([Xia et al., WACV 2023](https://openaccess.thecvf.com/content/WACV2023/html/Xia_OpenEarthMap_A_Benchmark_Dataset_for_Global_High-Resolution_Land_Cover_Mapping_WACV_2023_paper.html)): labels under CC BY-NC-SA 4.0; the imagery licenses differ by region and are listed at [open-earth-map.org/attribution](https://open-earth-map.org/attribution.html). The figure uses only regions whose imagery license is stated there.
- BRIGHT ([Chen et al., ESSD 2025](https://doi.org/10.5194/essd-17-6217-2025)): CC BY 4.0 (Zenodo release); the optical imagery is from Maxar.
- HRSID ([Wei et al., IEEE Access 2020](https://doi.org/10.1109/ACCESS.2020.3005861)): no license stated.
- PASTIS ([Garnot and Landrieu, ICCV 2021](https://doi.org/10.1109/ICCV48922.2021.00483)): CC BY 4.0; contains modified Copernicus Sentinel data.
- Open-Canopy ([Fogel et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Fogel_Open-Canopy_Towards_Very_High_Resolution_Forest_Monitoring_CVPR_2025_paper.html)): Etalab Open License 2.0; the PVTv2 predictions are those released by the Open-Canopy authors.
- WHU-Stereo ([Li et al., IEEE TGRS 2023](https://doi.org/10.1109/TGRS.2023.3245205)): no license stated.
- SEVIR ([Veillette et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html)): Registry of Open Data on AWS, no restrictions on use.
- LRS-GRO ([Liu et al., CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ZoomEarth_Active_Perception_for_Ultra-High-Resolution_Geospatial_Vision-Language_Tasks_CVPR_2026_paper.html)): no license stated; the GazeEarth answers come from the per-question predictions released with GazeEarth ([Zhang et al., 2026](https://arxiv.org/abs/2609.31747)).
- LaSeRS ([Xin et al., CVPR 2026](https://arxiv.org/abs/2512.20013)): Apache-2.0; its images come from several source datasets.

## Analysis

**The agent builds the recursion itself.** With six labeled OpenEarthMap tiles, GPT-6-Astra chooses an encoder with the verifier, pseudo-labels the 4,194 unlabeled tiles with its best model, and runs eight generations of self-training, each taught by the best pipeline the verifier has seen. The verifier score rises in every generation, from 56.7 to 61.9 mIoU, well above the 53.0 of the best model trained on the six tiles alone. In the later generations, controller scripts written by the agent select the teacher from the verifier log and launch the next generation on their own, so the recursion extends from the model to the procedure that improves it. The few-label runs on BRIGHT, HRSID and Open-Canopy arrive at similar teacher–student loops, and no instruction asks for them.

<p align="center">
  <img src="assets/lineage.png" width="100%" alt="Lineage of the six-label OpenEarthMap run">
</p>

**Most of the gain arrives early.** Across 14 runs of GPT-6-Astra on the six benchmarks, half of the final verifier gain is reached after a median of 0.8 hours and 90% after 4.3 hours. The early steps are the choices experts otherwise make by hand: picking a pretrained encoder with the verifier, matching training to the labels, debugging, and adding task-specific structure. On Open-Canopy, for example, the agent finds that the default image reader treats the near-infrared band as an alpha channel, and infers that the direction of shadows carries height information, so it trains without rotations and flips.

**The verifier score carries over.** Across the five agents on six-label OpenEarthMap, the verifier ranks the models exactly as the hidden test does. The hidden-test score lies within 2.0 points of the verifier score in every run on OpenEarthMap and LRS-GRO, within 0.2 points on full-label PASTIS and within 0.07 m on Open-Canopy, and on HRSID it is even higher.

<p align="center">
  <img src="assets/runs.png" width="100%" alt="Progress within a run and verifier against hidden-test scores">
</p>

<p align="center"><em>
(a) Share of the final verifier gain reached over time in the 14 runs of GPT-6-Astra. (b) Hidden-test score against best verifier score; the grey band marks a difference of at most 2 points.
</em></p>

## License

- **Code** in this repository and in the Hugging Face folders: [MIT License](LICENSE).
- **Model weights** on Hugging Face: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The two OpenEarthMap models (`oem-few`, `oem-full`) follow the license of the OpenEarthMap data and are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The two LRS-GRO folders hold code and configuration only.
- **DINOv3.** Eleven models use DINOv3 ViT-L/16 SAT-493M at inference (`bright-few`, `bright-full`, `citynav-full`, `hrsid-few`, `hrsid-full`, `lasers-full`, `ocanopy-few`, `ocanopy-full`, `oem-full`, `pastis-full`, `whustereo-full`); their use is also subject to the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), and each of their folders includes a copy.
- Other pretrained models (DINOv2, Qwen3-VL, SAM 2.1, ResNet and others) and the datasets keep their own licenses. Obtain the datasets from their original sources.
- **Figures** in `assets/qualitative/` show samples of the benchmark datasets; the imagery keeps the dataset licenses listed under [Qualitative results](#qualitative-results).

## Citation

If you find this work useful, please cite:

```bibtex
@article{zhao2026rsi4eo,
  title   = {The Last Remote Sensing Model Built by Humans? Casting Any Earth Observation Task as Recursive Self-Improvement},
  author  = {Zhao, Sijie and Zhou, Zeqi and Qi, Heli and Fu, Xuanchao and Zheng, Zhuo and Xia, Junshi and Wang, Junjue and Xuan, Weihao and Yokoya, Naoto},
  journal = {arXiv preprint arXiv:2610.18845},
  year    = {2026}
}
```

## Contact

For questions, please open an [issue](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/issues) or contact the corresponding authors.
