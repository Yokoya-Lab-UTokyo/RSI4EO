RAW_MODELS={'utae','pixeltae'}

def build_model(config):
    typ=config.get('type','seasonal')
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
