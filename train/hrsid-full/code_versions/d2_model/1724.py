"""Ship detectors and precision-preserving Detectron2 operations."""
import torch
from torchvision.ops import roi_align
from detectron2.config import get_cfg
from detectron2.layers import ROIAlign


def _accurate_roi_align(self, x, boxes):
    # BF16 coordinates at x=800 are quantized in four-pixel increments. Never
    # reduce the precision of box coordinates, even with mixed precision features.
    with torch.autocast(device_type=x.device.type, enabled=False):
        y = roi_align(x.float(), boxes.float(), self.output_size,
                      self.spatial_scale, self.sampling_ratio, self.aligned)
    return y.to(dtype=x.dtype)


ROIAlign.forward = _accurate_roi_align


def initialize_grown_r101(model, checkpoint, encoder_checkpoint='weights/r101_imagenet.pkl'):
    """Add trainable residual capacity while preserving the trained R50 function."""
    from detectron2.checkpoint import DetectionCheckpointer
    DetectionCheckpointer(model).load(encoder_checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and all('backbone.bottom_up.res4.' in k and int(k.split('.res4.')[1].split('.')[0])>=6 for k in missing)
    for block in list(model.backbone.bottom_up.res4)[6:]:
        norm=block.conv3.norm
        for name in ['weight','bias']:
            value=torch.zeros_like(getattr(norm,name))
            if name in norm._buffers:del norm._buffers[name]
            else:delattr(norm,name)
            norm.register_parameter(name,torch.nn.Parameter(value))
    return missing


def make_config(depth=50, mask_size=56, cascade=True):
    cfg = get_cfg()
    cfg.MODEL.DINO_FREEZE = 18
    cfg.MODEL.DINO_FIXED_FUSION = 0.
    cfg.MODEL.DINO_KIND = 'sat'
    cfg.merge_from_file('/opt/reference/detectron2/configs/Base-RCNN-FPN.yaml')
    cfg.MODEL.MASK_ON = True
    cfg.MODEL.RESNETS.DEPTH = depth
    cfg.MODEL.RESNETS.STRIDE_IN_1X1 = False
    cfg.MODEL.BACKBONE.FREEZE_AT = 0
    cfg.MODEL.PIXEL_MEAN = [123.675, 116.28, 103.53]
    cfg.MODEL.PIXEL_STD = [58.395, 57.12, 57.375]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.ROI_HEADS.NAME = 'CascadeROIHeads' if cascade else 'StandardROIHeads'
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.5
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.01
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = True
    cfg.MODEL.ROI_BOX_HEAD.NUM_FC = 2
    cfg.MODEL.ROI_BOX_HEAD.FC_DIM = 1024
    cfg.MODEL.ROI_MASK_HEAD.CLS_AGNOSTIC_MASK = True
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = mask_size // 2
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 128
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 4
    cfg.MODEL.ROI_MASK_HEAD.NORM = 'GN'
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[16], [32], [64], [128], [256]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.25, 0.5, 1., 2., 4.]]
    cfg.MODEL.RPN.PRE_NMS_TOPK_TRAIN = 2000
    cfg.MODEL.RPN.POST_NMS_TOPK_TRAIN = 1000
    cfg.MODEL.RPN.PRE_NMS_TOPK_TEST = 1500
    cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 1000
    cfg.MODEL.RPN.BATCH_SIZE_PER_IMAGE = 256
    cfg.TEST.DETECTIONS_PER_IMAGE = 150
    cfg.INPUT.FORMAT = 'RGB'
    cfg.INPUT.MASK_FORMAT = 'polygon'
    cfg.INPUT.MIN_SIZE_TRAIN = (768, 896, 1024, 1152)
    cfg.INPUT.MAX_SIZE_TRAIN = 1152
    cfg.INPUT.MIN_SIZE_TEST = 1024
    cfg.INPUT.MAX_SIZE_TEST = 1024
    cfg.DATALOADER.NUM_WORKERS = 6
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    return cfg


def load_config(path):
    cfg = get_cfg()
    cfg.MODEL.DINO_FREEZE = 18
    cfg.MODEL.DINO_FIXED_FUSION = 0.
    cfg.MODEL.DINO_KIND = 'sat'
    cfg.merge_from_file(str(path))
    if cfg.MODEL.BACKBONE.NAME == 'build_dino_hybrid_fpn':
        import dino_backbone
    return cfg
