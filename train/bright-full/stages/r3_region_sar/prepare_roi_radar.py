"""Transfer the trained SAR transformer into the selected region classifier."""
import torch

checkpoint = torch.load('weights/checked_roi_all3k.pt', map_location='cpu',
                        mmap=True, weights_only=False)
radar = torch.load('weights/checked_dual4k.pt', map_location='cpu',
                  mmap=True, weights_only=False)
state = dict(checkpoint['model'])
for name, tensor in radar['model'].items():
    if name.startswith('dino_sar.'):
        state['sar_transformer.' + name[len('dino_sar.'):]] = tensor
state['sar_transformer_project.weight'] = torch.zeros(512, 1024, 1, 1)
state['sar_transformer_project.bias'] = torch.zeros(512)
checkpoint['model'] = state
checkpoint['config']['sar_transformer'] = True
checkpoint['config']['train_dino'] = 6
checkpoint['transfer'] = dict(region='checked_roi_all3k.pt',
                              radar='checked_dual4k.pt', residual='zero')
torch.save(checkpoint, 'weights/roi_radar_init.pt')
print('Saved weights/roi_radar_init.pt')
