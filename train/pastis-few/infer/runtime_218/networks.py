RAW_MODELS={'utae','pixeltae','dino_utae','dino_multiband','utformer','multi_utae','hybrid_tae','bn_utae','proto_utae','contrast_utae','resnet_tae','utformer_fine','group_expert','hybrid_former','contrast_wrapper','region_utae'}

def build_model(config):
    typ=config.get('type','seasonal')
    if typ=='region_utae':
        from region_utae import RegionUTAE
        return RegionUTAE(**config)
    if typ=='contrast_wrapper':
        from contrast_wrapper import ContrastWrapper
        return ContrastWrapper(**config)
    if typ=='hybrid_former':
        from hybrid_former import HybridFormer
        return HybridFormer(**config)
    if typ=='group_expert':
        from group_expert import GroupExpert
        return GroupExpert(**config)
    if typ=='utformer_fine':
        from utformer_fine import UTFormerFine
        return UTFormerFine(**config)
    if typ=='resnet_tae':
        from resnet_tae import ResNetTAE
        return ResNetTAE(**config)
    if typ=='dino_multiband':
        from dino_multiband import DinoMultiband
        return DinoMultiband(**config)
    if typ=='contrast_utae':
        from contrast_utae import ContrastUTAE
        return ContrastUTAE(**config)
    if typ=='proto_utae':
        from proto_utae import ProtoUTAE
        return ProtoUTAE(**config)
    if typ=='bn_utae':
        from bn_utae import BNUTAE
        return BNUTAE(**config)
    if typ=='hybrid_tae':
        from hybrid_tae import HybridTAE
        return HybridTAE(**config)
    if typ=='multi_utae':
        from multi_utae import MultiUTAE
        return MultiUTAE(**config)
    if typ=='utformer':
        from utformer import UTFormer
        return UTFormer(**config)
    if typ=='dino_utae':
        from dino_utae import DinoUTAE
        return DinoUTAE(**config)
    if typ=='utae':
        from utae import UTAE
        return UTAE(**config)
    if typ=='pixeltae':
        from pixeltae import PixelTAE
        return PixelTAE(**config)
    if typ=='tcn':
        from tcn import TCNNet
        return TCNNet(**config)
    if typ=='pixelnet':
        from pixelnet import PixelNet
        return PixelNet(**config)
    from seasonal import SeasonalNet
    return SeasonalNet(**config)
