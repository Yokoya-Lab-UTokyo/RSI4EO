"""Exclude uncertain teacher proposals from the student's background losses."""
import types
import torch
from torchvision.ops import box_iou

def enable_ignore_regions(model):
    original_rpn=model.rpn.assign_targets_to_anchors
    def assign(self,anchors,targets):
        labels,boxes=original_rpn(anchors,targets)
        for anchor,label,target in zip(anchors,labels,targets):
            ignore=target.get('ignore_boxes')
            if ignore is not None and len(ignore):
                uncertain=box_iou(anchor,ignore).max(1).values>.25
                label[uncertain & (label!=1)]=-1
        return labels,boxes
    model.rpn.assign_targets_to_anchors=types.MethodType(assign,model.rpn)
    def select(self,proposals,targets):
        self.check_targets(targets);dtype=proposals[0].dtype;device=proposals[0].device
        gt_boxes=[t['boxes'].to(dtype) for t in targets];gt_labels=[t['labels'] for t in targets]
        proposals=self.add_gt_proposals(proposals,gt_boxes);matched_idxs,labels=self.assign_targets_to_proposals(proposals,gt_boxes,gt_labels)
        for proposal,label,target in zip(proposals,labels,targets):
            ignore=target.get('ignore_boxes')
            if ignore is not None and len(ignore):
                uncertain=box_iou(proposal,ignore).max(1).values>.25
                label[uncertain & (label==0)]=-1
        sampled_inds=self.subsample(labels);matched_gt_boxes=[]
        for i in range(len(proposals)):
            inds=sampled_inds[i];proposals[i]=proposals[i][inds];labels[i]=labels[i][inds];matched_idxs[i]=matched_idxs[i][inds]
            boxes=gt_boxes[i]
            if boxes.numel()==0:boxes=torch.zeros((1,4),dtype=dtype,device=device)
            matched_gt_boxes.append(boxes[matched_idxs[i]])
        regression_targets=self.box_coder.encode(matched_gt_boxes,proposals)
        return proposals,matched_idxs,labels,regression_targets
    model.roi_heads.select_training_samples=types.MethodType(select,model.roi_heads)
