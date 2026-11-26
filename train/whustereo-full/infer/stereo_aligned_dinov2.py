"""Aligned stereo matching with a separate frozen DINOv2 encoder."""
from stereo_aligned_dino import StereoAlignedDino
class StereoAlignedDinoV2(StereoAlignedDino):
 def forward(self,left,right,dleft=None,dright=None,return_prob=False):
  if dleft is None:
   if self.dino_encoder is None:
    from dinov2_features import DinoV2Features
    self.dino_encoder=DinoV2Features().to(left.device).eval()
   dleft=self.dino_encoder(left);dright=self.dino_encoder(right)
  return super().forward(left,right,dleft,dright,return_prob)
