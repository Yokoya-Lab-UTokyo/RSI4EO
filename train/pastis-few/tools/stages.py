"""Stages of the pastis-few training pipeline, in dependency order.

Each stage runs one command inside the code tree of its code version: code/epochs.json maps the
version id to one version of each script in code/versions/ (sha256 in code/MANIFEST.tsv). All stages
run on one GPU: `--device` is cuda:0 and label/embedding generation runs as a single shard
(`--rank 0 --world 1`).

keep:  checkpoint steps whose weights are needed later; they are written as <stem>_s<step>.pt.
stop:  the run ends right after that checkpoint (all hyperparameters, including --steps and thus
       the learning-rate schedule, are unchanged; later steps are not used).
after: (source, target) copies inside weights/ made once the stage has finished.
count: pseudo-label folders that must hold one file per training input when the stage ends.
"""

T1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
T2 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '2'}
T4 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '4'}


def S(name, epoch, cmd, env=T4, keep=(), stop=0, after=(), count=(), link=None):
    return dict(name=name, epoch=epoch, cmd=cmd, env=env, keep=list(keep), stop=stop,
                after=list(after), count=list(count), link=link)


SEMI = 'fit_utae_semi.py'
STAGES = [
    # ---- input caches
    S('features', 15, 'features.py --workers 24', env=T1),

    # ---- round 1: supervised models on the 20 labelled series and the first pseudo-labels
    S('seasonal0', 10, 'fit.py --out weights/seasonal0.pt --steps 4000 --batch 20 --width 48 --seed 0 --save-every 500'),
    S('seasonal1', 10, 'fit.py --out weights/seasonal1.pt --steps 4000 --batch 20 --width 32 --seed 41 --weight-power .5 --dice .3 --save-every 500'),
    S('utae0', 23, 'fit_utae.py --steps 6000 --device cuda:0'),
    S('neural1', 31, 'make_pseudo.py --config teacher_v1.json --out /app/pseudo/neural1 --device cuda:0', count=['neural1']),
    S('cache_raw', 33, 'cache_raw.py', env=T1),
    S('utae_semi0', 36, SEMI + ' --init weights/utae0.pt --out weights/utae_semi0.pt --steps 10000 --unsup 1.0 --device cuda:0'),
    S('utae_pretrain', 38, 'pretrain_utae.py --device cuda:0 --steps 40000'),
    S('neural2', 46, 'make_pseudo.py --config teacher_v2.json --out /app/pseudo/neural2 --device cuda:0', count=['neural2']),
    S('neural2b', 50, 'steps/neural2b.py', env=T1, count=['neural2b']),
    S('utae_semi2', 50, SEMI + ' --init weights/utae_semi0.pt --out weights/utae_semi2.pt --pseudo /app/pseudo/neural2b --steps 16000 --unsup 1.2 --threshold .55 --temperature .7 --cutmix .25 --weight-power .3 --device cuda:0',
      keep=[9000], stop=9000, after=[('utae_semi2_s9000.pt', 'utae_semi2_mid.pt')]),
    S('pixeltae0', 54, 'fit_utae.py --model pixeltae --steps 6000 --width 32 --batch 8 --dates 24 --cutmix .5 --seed 19 --device cuda:0 --out weights/pixeltae0.pt'),
    S('utae_ssl0', 57, 'fit_utae.py --init weights/utae_pretrain.pt --out weights/utae_ssl0.pt --width 48 --steps 8000 --lr .0007 --backbone-lr .15 --dates 24 --cutmix .4 --keep-checkpoints --seed 16 --device cuda:0'),
    S('graph3', 62, 'graph_teacher.py --base /app/pseudo/neural2b --out /app/pseudo/graph3 --balance --label-boost 10 --device cuda:0', env=T1, count=['graph3']),
    S('neural3', 64, 'make_pseudo.py --config teacher_v3.json --out /app/pseudo/neural3 --device cuda:0', count=['neural3']),
    S('utae_graph3', 64, SEMI + ' --init weights/utae_semi2_mid.pt --out weights/utae_graph3.pt --pseudo /app/pseudo/graph3 --steps 10000 --unsup 1. --threshold .55 --temperature .8 --cutmix .25 --weight-power .3 --seed 101 --device cuda:0'),
    S('utae_ssl_semi3', 66, SEMI + ' --init weights/utae_ssl0.pt --out weights/utae_ssl_semi3.pt --pseudo /app/pseudo/neural3 --steps 12000 --unsup 1.5 --threshold .55 --temperature .8 --cutmix .3 --weight-power .3 --lr .0003 --keep-checkpoints --seed 21 --device cuda:0',
      keep=[8000], stop=8000),
    S('utae_semi3', 66, SEMI + ' --init weights/utae_semi2_mid.pt --out weights/utae_semi3.pt --pseudo /app/pseudo/neural3 --steps 10000 --unsup 1.2 --threshold .55 --temperature .8 --cutmix .3 --weight-power .3 --lr .00025 --keep-checkpoints --seed 171 --device cuda:0'),
    S('pixeltae_semi3', 66, SEMI + ' --init weights/pixeltae0.pt --out weights/pixeltae_semi3.pt --pseudo /app/pseudo/neural3 --steps 12000 --unsup 1.5 --threshold .55 --temperature .8 --cutmix .3 --weight-power .3 --lr .0003 --keep-checkpoints --seed 84 --device cuda:0'),

    # ---- round 2: stronger temporal models
    S('neural4', 76, 'make_pseudo.py --config teacher_v4.json --out /app/pseudo/neural4 --device cuda:0 --rank 0 --world 1', env=T2, count=['neural4']),
    S('dino_utae_init', 79, 'steps/dino_utae_init.py'),
    S('utae_ssl4_bal', 81, SEMI + ' --init weights/utae_ssl_semi3_s8000.pt --out weights/utae_ssl4_bal.pt --pseudo /app/pseudo/neural4 --steps 8000 --batch 12 --unsup 1.2 --threshold .55 --temperature .85 --cutmix .3 --weight-power .5 --lr .0002 --keep-checkpoints --seed 341 --device cuda:0'),
    S('dino_utae4', 81, SEMI + ' --init weights/dino_utae_init.pt --out weights/dino_utae4.pt --pseudo /app/pseudo/neural4 --steps 5000 --batch 4 --unsup 1.2 --threshold .55 --temperature .8 --cutmix .3 --weight-power .3 --lr .0003 --jitter 7 --spectral .08 --keep-checkpoints --seed 361 --device cuda:0'),
    S('features2', 83, 'features.py --output /app/cache/features2 --quality-version 2 --workers 24', env=T1),
    S('pixeltae32_init', 88, 'steps/pixeltae32_init.py'),
    S('pixeltae32_semi4', 88, SEMI + ' --init weights/pixeltae32_init.pt --out weights/pixeltae32_semi4.pt --pseudo /app/pseudo/neural4 --steps 10000 --batch 12 --dates 32 --unsup 1.2 --threshold .55 --temperature .85 --cutmix .3 --weight-power .3 --lr .0002 --jitter 3 --spectral .08 --keep-checkpoints --seed 389 --device cuda:0',
      keep=[5000], stop=5000),
    S('utformer96_pretrain', 101, 'pretrain_utae.py --model utformer --width 96 --steps 60000 --batch 12 --crop 48 --dates 24 --lr .0007 --features-cache /app/cache/features2 --out weights/utformer96_pretrain.pt --seed 503 --device cuda:0'),
    S('pixeltae32_quality_init', 103, 'steps/pixeltae32_quality_init.py'),
    S('pixeltae32_mix4', 103, SEMI + ' --init weights/pixeltae32_quality_init.pt --out weights/pixeltae32_mix4.pt --pseudo /app/pseudo/neural4 --steps 10000 --batch 12 --dates 32 --unsup 1.2 --threshold .55 --temperature .85 --cutmix .2 --classmix .6 --min-crop 32 --unsup-dice .2 --weight-power .35 --lr .0002 --jitter 4 --spectral .1 --keep-checkpoints --seed 521 --device cuda:0',
      keep=[5000], stop=5000),
    S('neural5', 107, 'make_pseudo.py --config teacher5.json --out /app/pseudo/neural5 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['neural5']),
    S('dino_spectral_init', 108, 'steps/dino_spectral_init.py'),
    S('hybrid_init', 111, 'steps/hybrid_init.py'),
    S('dino_spectral5', 114, SEMI + ' --init weights/dino_spectral_init.pt --out weights/dino_spectral5.pt --pseudo /app/pseudo/neural5 --steps 6000 --batch 4 --dates 32 --unsup 1.2 --threshold .55 --temperature .85 --classmix .3 --cutmix .2 --weight-power .4 --lr .0003 --jitter 4 --spectral .08 --keep-checkpoints --seed 557 --device cuda:0',
      keep=[4000], stop=4000),
    S('hybrid_full5', 119, SEMI + ' --init weights/hybrid_init.pt --out weights/hybrid_full5.pt --pseudo /app/pseudo/neural5 --steps 10000 --batch 8 --dates 0 --unsup 1.2 --threshold .55 --temperature .85 --classmix .4 --cutmix .2 --min-crop 40 --weight-power .4 --lr .0003 --jitter 4 --spectral 0 --physical .12 --keep-checkpoints --seed 613 --device cuda:0',
      keep=[5000], stop=5000),
    S('utae_conf5', 124, SEMI + ' --init weights/utae_ssl4_bal.pt --out weights/utae_conf5.pt --pseudo /app/pseudo/neural5 --steps 10000 --batch 12 --dates 38 --unsup 1.5 --threshold .85 --temperature .85 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .4 --lr .0002 --jitter 3 --spectral .08 --keep-checkpoints --seed 653 --device cuda:0',
      keep=[6000], stop=6000),
    S('utformer96_sup', 132, 'fit_utae.py --model utformer --width 96 --init weights/utformer96_pretrain.pt --out weights/utformer96_sup.pt --steps 10000 --batch 12 --dates 32 --cutmix .4 --lr .0007 --backbone-lr .15 --jitter 5 --spectral .08 --keep-checkpoints --seed 743 --device cuda:0',
      keep=[8000], stop=8000),
    S('neural6', 137, 'make_pseudo.py --config teacher6.json --out /app/pseudo/neural6 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['neural6']),

    # ---- round 3: temporal transformers
    S('utformer96_semi6', 142, SEMI + ' --init weights/utformer96_sup_s8000.pt --out weights/utformer96_semi6.pt --pseudo /app/pseudo/neural6 --steps 16000 --batch 12 --dates 32 --unsup 1.5 --threshold .8 --temperature .85 --classmix .3 --cutmix .2 --weight-power .4 --lr .0002 --jitter 4 --spectral .08 --keep-checkpoints --seed 773 --device cuda:0'),
    S('neural7', 156, 'steps/neural7.py', env={}, count=['neural7']),
    S('utformer_fine_init', 166, 'steps/utformer_fine_init.py', env={}),
    S('large6', 171, 'make_pseudo.py --config teacher_large6.json --out /app/pseudo/large6 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['large6']),
    S('utformer144_pretrain', 172, 'pretrain_utae.py --model utformer --width 144 --steps 72000 --batch 12 --crop 48 --dates 24 --features-cache /app/cache/features2 --lr .0006 --seed 953 --out weights/utformer144_pretrain.pt --device cuda:0'),
    S('neural8', 174, 'steps/neural8.py', env={}, count=['neural8']),
    S('utformer_fine8', 178, SEMI + ' --init weights/utformer_fine_init.pt --out weights/utformer_fine8.pt --pseudo /app/pseudo/neural8 --steps 12000 --batch 8 --dates 32 --unsup 1.5 --threshold .85 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .35 --lr .0002 --jitter 4 --spectral .08 --keep-checkpoints --seed 997 --device cuda:0',
      keep=[5000]),
    S('hybrid_former_init', 180, 'steps/hybrid_former_init.py', env={}),
    S('hybrid_former8', 180, SEMI + ' --init weights/hybrid_former_init.pt --out weights/hybrid_former8.pt --pseudo /app/pseudo/neural8 --steps 10000 --batch 8 --dates 0 --unsup 1.5 --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .35 --lr .00025 --jitter 5 --spectral 0 --physical .12 --keep-checkpoints --seed 1013 --device cuda:0',
      keep=[5000], stop=5000),
    S('fine8', 207, 'make_pseudo.py --config teacher_fine8.json --out /app/pseudo/fine8 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['fine8']),
    S('fine192_pretrain', 219, 'pretrain_utae.py --model utformer_fine --width 192 --steps 48000 --batch 8 --crop 48 --dates 24 --features-cache /app/cache/features2 --lr .0005 --seed 1171 --out weights/fine192_pretrain.pt --device cuda:0'),
    S('fine_embeddings', 227, 'cache_embeddings.py --model weights/utformer_fine8_s5000.pt --out /app/cache/fine_embeddings --rank 0 --world 1', env=T2),
    S('graph9', 227, 'graph_teacher_v2.py --base /app/pseudo/fine8 --embedding /app/cache/fine_embeddings --out /app/pseudo/graph9 --mix .4 --label-boost 10 --device cuda:0', count=['graph9']),
    S('fine_graph9', 230, SEMI + ' --init weights/utformer_fine8_s5000.pt --out weights/fine_graph9.pt --pseudo /app/pseudo/graph9 --steps 10000 --batch 8 --dates 32 --unsup 1.2 --threshold .75 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .35 --lr .00008 --jitter 4 --spectral .08 --keep-checkpoints --seed 1193 --device cuda:0'),
    S('calibrated9', 239, 'make_pseudo.py --config teacher_calibrated9.json --out /app/pseudo/calibrated9 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['calibrated9']),
    S('utformer144_sup', 260, 'fit_utae.py --model utformer --width 144 --init weights/utformer144_pretrain.pt --out weights/utformer144_sup.pt --steps 8000 --batch 8 --dates 32 --lr .0006 --backbone-lr .15 --cutmix .4 --jitter 5 --spectral .08 --keep-checkpoints --seed 1351 --device cuda:0'),
    S('utformer144_semi9', 277, SEMI + ' --init weights/utformer144_sup.pt --out weights/utformer144_semi9.pt --pseudo /app/pseudo/calibrated9 --steps 18000 --batch 8 --dates 32 --unsup 1.5 --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .35 --lr .0002 --jitter 4 --spectral .08 --keep-checkpoints --seed 1367 --device cuda:0'),

    # ---- round 4: graph-smoothed and wider fine-context students
    S('neural11', 315, 'make_pseudo.py --config teacher_neural11.json --out /app/pseudo/neural11 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['neural11']),
    S('graph11', 315, 'graph_teacher_v2.py --base /app/pseudo/neural11 --out /app/pseudo/graph11 --embedding /app/cache/fine_embeddings --mix .3 --label-boost 10 --device cuda:0', count=['graph11']),
    S('fine_graph11', 315, SEMI + ' --init weights/fine_graph9.pt --out weights/fine_graph11.pt --pseudo /app/pseudo/graph11 --steps 12000 --batch 8 --dates 32 --unsup 1.5 --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .35 --lr .00006 --jitter 4 --spectral .08 --keep-checkpoints --seed 1543 --device cuda:0',
      keep=[12000]),
    S('fine192_sup', 328, 'fit_utae.py --model utformer_fine --width 192 --init weights/fine192_pretrain.pt --out weights/fine192_sup.pt --steps 10000 --batch 6 --dates 32 --lr .0006 --backbone-lr .15 --cutmix .4 --jitter 5 --spectral .08 --keep-checkpoints --seed 1283 --device cuda:0'),
    S('fine192_semi11', 328, SEMI + ' --init weights/fine192_sup.pt --out weights/fine192_semi11.pt --pseudo /app/pseudo/neural11 --steps 18000 --batch 6 --dates 32 --unsup 1.5 --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .35 --lr .00015 --uniform-lr --jitter 4 --spectral .08 --keep-checkpoints --seed 1297 --device cuda:0'),
    # neural12 uses exactly the same teacher as neural11, so it is an alias of neural11.
    S('neural12', 348, None, link=('neural12', 'neural11')),
    S('fine144_context_init', 349, 'initialize_fine_context.py weights/utformer144_semi9.pt weights/fine144_context_init.pt --device cuda:0', env=T2),
    S('fine144_context12', 349, SEMI + ' --init weights/fine144_context_init.pt --out weights/fine144_context12.pt --pseudo /app/pseudo/neural12 --steps 12000 --batch 8 --dates 32 --unsup 2. --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .25 --lr .0002 --jitter 4 --spectral .08 --keep-checkpoints --seed 1613 --device cuda:0',
      keep=[5000], stop=5000),
    S('neural13', 382, 'make_pseudo.py --config teacher_neural13.json --out /app/pseudo/neural13 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['neural13']),
    S('fine_neural13', 382, SEMI + ' --init weights/fine_graph11.pt --out weights/fine_neural13.pt --pseudo /app/pseudo/neural13 --steps 10000 --batch 8 --dates 32 --unsup 2. --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .25 --lr .00006 --jitter 4 --spectral .08 --keep-checkpoints --seed 1663 --device cuda:0',
      keep=[5000], stop=5000),
    S('fine192_neural13', 382, SEMI + ' --init weights/fine192_semi11.pt --out weights/fine192_neural13.pt --pseudo /app/pseudo/neural13 --steps 10000 --batch 6 --dates 32 --unsup 2. --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .25 --lr .00006 --uniform-lr --jitter 4 --spectral .08 --keep-checkpoints --seed 1693 --device cuda:0',
      keep=[10000]),
    S('graph11_embeddings', 393, 'cache_embeddings.py --model weights/fine_graph11_s12000.pt --out /app/cache/graph11_embeddings --rank 0 --world 1', env=T2),
    S('graph13', 393, 'graph_teacher_v2.py --base /app/pseudo/neural13 --out /app/pseudo/graph13 --embedding /app/cache/graph11_embeddings --mix .3 --label-boost 10 --device cuda:0', count=['graph13']),

    # ---- final members of the inference ensemble
    S('fine144_graph13', 439, SEMI + ' --init weights/fine144_context12_s5000.pt --out weights/fine144_graph13.pt --pseudo /app/pseudo/graph13 --steps 12000 --batch 8 --dates 32 --unsup 1.5 --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .35 --lr .00006 --uniform-lr --jitter 4 --spectral .08 --keep-checkpoints --seed 1811 --device cuda:0',
      keep=[6000], stop=6000),
    S('neural14', 487, 'make_pseudo.py --config teacher_neural14.json --out /app/pseudo/neural14 --tta 8 --rank 0 --world 1 --device cuda:0', env=T2, count=['neural14']),
    S('fine192_neural14', 487, SEMI + ' --init weights/fine192_neural13_s10000.pt --out weights/fine192_neural14.pt --pseudo /app/pseudo/neural14 --steps 8000 --batch 6 --dates 32 --unsup 2. --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .25 --lr .00005 --jitter 4 --spectral .08 --keep-checkpoints --seed 1987 --device cuda:0 --uniform-lr',
      keep=[4000], stop=4000),
    S('fine96_neural14_uniform', 491, SEMI + ' --init weights/fine_neural13_s5000.pt --out weights/fine96_neural14_uniform.pt --pseudo /app/pseudo/neural14 --steps 8000 --batch 8 --dates 32 --unsup 2. --threshold .8 --temperature .9 --classmix .3 --cutmix .2 --min-crop 40 --weight-power .25 --lr .00005 --jitter 4 --spectral .08 --keep-checkpoints --seed 2027 --device cuda:0 --uniform-lr',
      keep=[4000], stop=4000),
]

# Weights of the inference pipeline: file in $OUT/main/runtime_218/weights <- file in weights/.
FINAL_WEIGHTS = {
    'fine144_graph13_mid_calibrated_fine144_graph13_s6000.pt': 'fine144_graph13_s6000.pt',
    'fine192_neural14_s4000_calibrated_fine192_neural14_s4000.pt': 'fine192_neural14_s4000.pt',
    'fine96_neural14_uniform_s4000_calibrated_fine96_neural14_uniform_s4000.pt': 'fine96_neural14_uniform_s4000.pt',
    'final_vine_expert.pt': 'hybrid_former8_s5000.pt',
}

BY_NAME = {s['name']: s for s in STAGES}
assert len(BY_NAME) == len(STAGES)

# Stage groups for running independent branches as separate single-GPU jobs that share one $WORK.
# (group, groups that must have finished first, stages in recipe order). Every stage is in exactly
# one group; a stage reads only outputs of earlier stages of its own group or of the listed groups.
# The last group also assembles $OUT/main. Running all groups in one job (train.sh all) is the same
# sequence of stage runs; only the order of independent stages differs, not their inputs.
GROUPS = [
    ('caches', [], 'features cache_raw features2'),
    ('pretrain_a', ['caches'], 'utae_pretrain utae_ssl0 utformer96_pretrain utformer96_sup'),
    ('pretrain_b', ['caches'], 'utformer144_pretrain fine192_pretrain utformer144_sup fine192_sup'),
    ('round1', ['caches'], 'seasonal0 seasonal1 utae0 neural1 utae_semi0 neural2 neural2b utae_semi2 pixeltae0 graph3 '
                           'neural3 utae_graph3 utae_semi3 pixeltae_semi3'),
    ('round2', ['caches', 'pretrain_a', 'round1'],
     'utae_ssl_semi3 neural4 dino_utae_init utae_ssl4_bal dino_utae4 pixeltae32_init pixeltae32_semi4 '
     'pixeltae32_quality_init pixeltae32_mix4 neural5 dino_spectral_init hybrid_init dino_spectral5 hybrid_full5 utae_conf5 neural6'),
    ('round3', ['caches', 'pretrain_a', 'round1', 'round2'],
     'utformer96_semi6 neural7 utformer_fine_init large6 neural8 utformer_fine8 fine8 fine_embeddings graph9 fine_graph9 '
     'neural11 neural12'),
    ('graph_branch', ['caches', 'round2', 'round3'],
     'hybrid_former_init hybrid_former8 graph11 fine_graph11 neural13 graph11_embeddings graph13'),
    ('width192_branch', ['pretrain_b', 'round3'], 'fine192_semi11'),
    ('width144_branch', ['caches', 'pretrain_b', 'round3'], 'calibrated9 utformer144_semi9 fine144_context_init fine144_context12'),
    ('final', ['caches', 'graph_branch', 'width192_branch', 'width144_branch'],
     'fine_neural13 fine192_neural13 fine144_graph13 neural14 fine192_neural14 fine96_neural14_uniform'),
]
GROUPS = [(g, after, members.split()) for g, after, members in GROUPS]
GROUP_OF = {n: g for g, _, members in GROUPS for n in members}
assert sorted(GROUP_OF) == sorted(BY_NAME) and sum(len(m) for _, _, m in GROUPS) == len(STAGES)
