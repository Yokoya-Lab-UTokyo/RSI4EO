"""Write configs/r101_strong.yaml: ResNet-101 Cascade Mask R-CNN with SyncBN backbone,
GN in FPN and box head, a 4-conv box head and wide anchor aspect ratios.
Run from the training work directory with the matching d2_model.py importable."""
from pathlib import Path
from d2_model import make_config

c = make_config(depth=101, mask_size=56)
c.MODEL.RESNETS.NORM = 'SyncBN'; c.MODEL.FPN.NORM = 'GN'
c.MODEL.ROI_BOX_HEAD.NUM_CONV = 4; c.MODEL.ROI_BOX_HEAD.NUM_FC = 1; c.MODEL.ROI_BOX_HEAD.NORM = 'GN'; c.MODEL.ROI_BOX_HEAD.CONV_DIM = 256
c.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[.2, .333333, .5, 1., 2., 3., 5.]]
Path('configs').mkdir(exist_ok=True)
Path('configs/r101_strong.yaml').write_text(c.dump())
