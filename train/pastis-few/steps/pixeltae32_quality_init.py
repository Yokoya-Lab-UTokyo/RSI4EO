# Stage pixeltae32_quality_init of tools/stages.py.
import torch
c=torch.load('weights/pixeltae32_semi4_s5000.pt',map_location='cpu',weights_only=False)
c['config']['quality_version']=2
torch.save(c,'weights/pixeltae32_quality_init.pt')
