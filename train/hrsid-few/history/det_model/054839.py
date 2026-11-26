import torch
from torchvision.models import resnet50, resnet34, resnet101
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.mask_rcnn import MaskRCNNHeads, MaskRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d, MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

def build_detector(pretrained=True,size=800,arch='r50'):
    if arch in ('r50','r50_p1','r101','r50_bn'):
        net=(resnet101 if arch=='r101' else resnet50)(weights=None,norm_layer=torch.nn.BatchNorm2d if arch=='r50_bn' else FrozenBatchNorm2d)
        if pretrained:net.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/'+('resnet101-cd907fc2.pth' if arch=='r101' else 'resnet50-11ad3fa6.pth'),map_location='cpu',weights_only=True))
        chans=[256,512,1024,2048]
    else:
        net=resnet34(weights=None,norm_layer=FrozenBatchNorm2d)
        if pretrained:net.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth',map_location='cpu',weights_only=True))
        chans=[64,128,256,512]
    layers={'layer1':'0','layer2':'1','layer3':'2','layer4':'3'};anchor_sizes=((12,24),(32,48),(64,96),(128,192),(256,384));roi_names=['0','1','2','3']
    if arch=='r50_p1':
        layers={'relu':'0','layer1':'1','layer2':'2','layer3':'3','layer4':'4'};chans=[64]+chans;anchor_sizes=((4,8),)+anchor_sizes;roi_names=['0','1','2','3','4']
    backbone=BackboneWithFPN(net,layers,chans,256,extra_blocks=LastLevelMaxPool())
    anchors=AnchorGenerator(anchor_sizes,((.25,.5,1.,2.,4.),)*len(anchor_sizes))
    model=MaskRCNN(backbone,2,min_size=size,max_size=size,rpn_anchor_generator=anchors,
        rpn_pre_nms_top_n_train=2000,rpn_post_nms_top_n_train=1000,rpn_pre_nms_top_n_test=1500,rpn_post_nms_top_n_test=600,
        box_score_thresh=.025,box_nms_thresh=.4,box_detections_per_img=100,box_batch_size_per_image=256,
        box_positive_fraction=.25,
        box_roi_pool=MultiScaleRoIAlign(featmap_names=roi_names,output_size=7,sampling_ratio=2),
        mask_roi_pool=MultiScaleRoIAlign(featmap_names=roi_names,output_size=28,sampling_ratio=2),
        mask_head=MaskRCNNHeads(256,[256,256,256,256],1))
    return model
