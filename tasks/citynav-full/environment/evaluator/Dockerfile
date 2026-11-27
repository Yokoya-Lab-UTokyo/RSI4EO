# Validation self-check. Build context: environment/evaluator/. The validation set, inputs and
# labels, is in this container and no other (in the image, or bound from the host over the
# PLACEHOLDER files when the package says so). It runs submitted pipelines the way the grader does.
# The toolchain block (base image, apt, pip) is shared and must stay identical
# in the three Dockerfiles of a package: the grader re-runs the submitted pipeline.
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

# --- GIS desktop tooling (begin): the laptop-sized smoke build leaves this part out ---
# QGIS with its GRASS plugin, and SAGA, from the distribution; used headless.
# (ESA SNAP is not installed: it has no Linux build for ARM64.)
RUN apt-get update && apt-get install -y qgis python3-qgis qgis-plugin-grass saga \
    && rm -rf /var/lib/apt/lists/*
# --- GIS desktop tooling (end) ---
ENV QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg NO_ALBUMENTATIONS_UPDATE=1
# Packages for the provided vision-language models, and the WordNet corpus LRS-GRO scoring uses.
RUN python3 -c "import torch, transformers; print(torch.__version__, transformers.__version__)" > /opt/vlm-before.txt \
    && pip install accelerate==1.15.0 peft==0.21.2 qwen-vl-utils==0.0.14 nltk==3.10.3 pycocotools==2.0.11 \
        av==19.0.1 psutil==7.2.2 defusedxml==0.7.1 \
    && python3 -c "import torch, transformers; print(torch.__version__, transformers.__version__)" > /opt/vlm-after.txt \
    && cmp /opt/vlm-before.txt /opt/vlm-after.txt
# (nltk 3.10 refuses to download through an HTTP proxy unless told otherwise.)
RUN NLTK_ALLOW_PROXIED_URLOPEN=1 python3 -m nltk.downloader -d /usr/share/nltk_data wordnet omw-1.4 \
    && python3 -c "from nltk.corpus import wordnet as wn; print(wn.synsets('port')[0])"
ENV NLTK_DATA=/usr/share/nltk_data

# Pretrained checkpoints and reference code: same bytes at the same path in all three images.
COPY checkpoints/ /opt/checkpoints/
ENV TORCH_HOME=/opt/checkpoints/torch \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
COPY reference/ /opt/reference/
# The CityNav simulator: renderer, episodes, scoring, and the client a policy talks to it with.
COPY citynav/ /opt/citynav/
RUN echo /opt/citynav > "$(python3 -c 'import site; print(site.getsitepackages()[0])')/citynav.pth" \
    && python3 -c "import citynav.client, citynav.env, citynav.local"
# The account the grader runs the submission as; same uid/gid in all three images.
RUN groupadd -g 4242 solver && useradd -u 4242 -g 4242 -m -s /usr/sbin/nologin solver
RUN chmod -R a+rX /opt/checkpoints /opt/reference /opt/citynav && mkdir -p /app && chmod 755 /app
# --- end of the block shared by the three images ---

WORKDIR /srv
COPY common/ /srv/common/
COPY grade.py runner.py check_job.py server.py /srv/

# The inputs are world-readable because the pipeline has to read them (as shipped: no recursive
# chmod or chown on the data, which would copy it once more on overlay file systems); the labels
# directory is closed to everyone but root, and a submitted pipeline never runs as root.
# The log of all self-checks holds unrounded scores, so it is root-only too.
COPY val/ /srv/val/
RUN chown root:root /srv /srv/val /srv/val/labels && chown -R root:root /srv/common /srv/*.py \
    && chmod -R a+rX /srv/common /srv/*.py \
    && test -z "$(find /srv/val/inputs ! -perm -o+r -print -quit)" \
    && chmod 0700 /srv/val/labels \
    && test -n "$(ls /srv/val/labels | head -1)" \
    && mkdir -p /var/log/selfcheck /var/lib/selfcheck /app/submissions \
    && touch /var/log/selfcheck/submissions.jsonl \
    && chmod 0600 /var/log/selfcheck/submissions.jsonl && chmod 0700 /var/log/selfcheck \
    && chmod 0711 /var/lib/selfcheck

# Runs as root, like the grader: it has to drop privileges for each submitted pipeline.
HEALTHCHECK --interval=5s --timeout=3s --retries=24 \
  CMD python3 -c "import socket; socket.create_connection(('127.0.0.1', 8765), 2).close()"
CMD ["python3", "/srv/server.py"]
