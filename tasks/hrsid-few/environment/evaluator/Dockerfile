# Validation self-check of the hidden-validation variant. Build context: environment/evaluator/,
# which the agent image's .dockerignore excludes, so the validation images reach this image
# and no other: neither their labels nor their images are in the agent's container.
#
# It runs submitted pipelines the way the grader does, so it is the grader's image: the
# toolchain block below is the one tests/Dockerfile and environment/Dockerfile share
# (check_common.py checks it).
ARG BASE_IMAGE=nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore PIP_BREAK_SYSTEM_PACKAGES=1 PYTHONUNBUFFERED=1
# The Ubuntu mirrors drop a connection now and then; without retries a single failed download
# aborts a build that installs several hundred packages.
RUN echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries
# Nothing that drags in the distribution's python3-numpy may be installed before pip runs
# (gdal-bin does): pip cannot replace a Debian-installed numpy and the install would fail.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev python-is-python3 \
        build-essential ca-certificates curl git less procps psmisc tmux unzip vim-tiny \
        libgdal-dev \
    && rm -rf /var/lib/apt/lists/*
# PyTorch built for CUDA 13.0. This index publishes it, and the CUDA libraries it needs,
# for both x86-64 and ARM64, so the same Dockerfile builds on either.
RUN pip install --index-url https://download.pytorch.org/whl/cu130 \
        "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
COPY requirements.txt /opt/requirements.txt
RUN pip install -r /opt/requirements.txt
# GDAL's Python bindings have to match the system libgdal and be compiled against the
# installed numpy (that is what makes ReadAsArray work), so they are built here rather
# than pinned in requirements.txt.
RUN pip install --no-build-isolation --no-deps "GDAL[numpy]==$(gdal-config --version)" \
    && python3 -c "from osgeo import gdal, ogr, osr, gdal_array; print('GDAL', gdal.__version__)"
# GDAL's command-line tools (gdalinfo, gdalwarp, ogr2ogr, ...).
RUN apt-get update && apt-get install -y --no-install-recommends gdal-bin \
    && rm -rf /var/lib/apt/lists/*

# --- HRSID: detection and instance-segmentation stack, added to the OpenEarthMap toolchain ---
# pycocotools scores the task (COCO mask AP). mmcv and detectron2 have no official
# torch 2.14 / CUDA 13 builds: these are Astral's prebuilt cu130 wheels (wheels.astral.sh/simple/cu130),
# for x86-64 and aarch64, put in wheels/ by build.py and checked against wheels/SHA256SUMS.
# --no-deps for them, mmdet and sahi: they declare opencv-python (opencv-python-headless is
# installed) and detectron2 declares iopath<0.1.10 (0.1.10 is pinned); what they actually
# need is pinned in requirements-det.txt. mmdet 3.3.0 refuses mmcv >= 2.2.0, which works
# (checked with Mask R-CNN training, evaluation and resume): its bound is raised by one line.
# mmengine 0.11.0rc3, not 0.10.x: 0.10.x cannot load its own checkpoints under torch >= 2.6.
COPY requirements-det.txt /opt/requirements-det.txt
COPY wheels/ /opt/wheels/
RUN pip install -r /opt/requirements-det.txt \
    && cd /opt/wheels && sha256sum -c SHA256SUMS \
    && arch=$(uname -m) \
    && pip install --no-deps ./mmcv-*_${arch}.manylinux*.whl ./detectron2-*_${arch}.manylinux*.whl \
        mmdet==3.3.0 sahi==0.12.8 \
    && cd / && rm -rf /opt/wheels \
    && sed -i "s/mmcv_maximum_version = '2.2.0'/mmcv_maximum_version = '2.3.0'/" \
        "$(python3 -c 'import importlib.util as u; print(u.find_spec("mmdet").origin)')" \
    && python3 -c "import mmcv, mmcv.ops, mmdet, mmengine, detectron2, detectron2._C, pycocotools, faster_coco_eval, sahi, ensemble_boxes; print('detection stack OK')"

# --- GIS desktop tooling (begin) ---
# QGIS with its GRASS plugin, and SAGA, from the distribution; used headless.
# (ESA SNAP is not installed.)
RUN apt-get update && apt-get install -y qgis python3-qgis qgis-plugin-grass saga \
    && rm -rf /var/lib/apt/lists/*
# --- GIS desktop tooling (end) ---
ENV QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg NO_ALBUMENTATIONS_UPDATE=1

# Pretrained checkpoints: same bytes at the same path on the grading side.
COPY checkpoints/ /opt/checkpoints/
ENV TORCH_HOME=/opt/checkpoints/torch \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

# Reference source repositories (official DINOv3 / DINOv2), pinned by commit.
COPY reference/ /opt/reference/

# The account the grader runs the submission as; same uid/gid on the grading side.
RUN groupadd -g 4242 solver && useradd -u 4242 -g 4242 -m -s /usr/sbin/nologin solver
# --- end of the block shared with tests/Dockerfile ---------------------------------------

WORKDIR /srv
COPY common/ /srv/common/
COPY grade.py runner.py check_job.py server.py /srv/

# Validation set. The images are world-readable because the pipeline has to read them; the
# labels are root-only, and a submitted pipeline never runs as root.
COPY val/ /srv/val/
RUN chown -R root:root /srv \
    && chmod 0555 /srv/val /srv/val/images \
    && find /srv/val/images -type f -exec chmod 0444 {} + \
    && chmod 0500 /srv/val/labels \
    && find /srv/val/labels -type f -exec chmod 0400 {} + \
    && test -n "$(ls /srv/val/labels | head -1)" \
    && mkdir -p /var/log/selfcheck /var/lib/selfcheck /app/submissions \
    && touch /var/log/selfcheck/submissions.jsonl \
    && chmod 0711 /var/lib/selfcheck

# Runs as root, like the grader: it has to drop privileges for each submitted pipeline.
HEALTHCHECK --interval=5s --timeout=3s --retries=24 \
  CMD python3 -c "import socket; socket.create_connection(('127.0.0.1', 8765), 2).close()"
CMD ["python3", "/srv/server.py"]
