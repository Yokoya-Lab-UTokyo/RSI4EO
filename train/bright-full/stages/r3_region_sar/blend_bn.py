"""Average learned normalization estimates while retaining one trained model."""
import argparse
import os

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('output')
    parser.add_argument('statistics', nargs='+')
    args = parser.parse_args()
    checkpoint = torch.load(args.source, map_location='cpu', mmap=True,
                            weights_only=False)
    estimates = [torch.load(path, map_location='cpu', mmap=True,
                            weights_only=False)['model']
                 for path in args.statistics]
    state = dict(checkpoint['model'])
    count = 0
    for name in checkpoint['model']:
        if not name.endswith('running_mean'):
            continue
        variance_name = name[:-len('running_mean')] + 'running_var'
        means = torch.stack([item[name] for item in estimates])
        variances = torch.stack([item[variance_name] for item in estimates])
        mean = means.mean(0)
        variance = variances.mean(0) + (means - mean).square().mean(0)
        assert torch.isfinite(mean).all() and torch.isfinite(variance).all()
        assert variance.min() >= 0
        state[name] = mean
        state[variance_name] = variance
        count += 1
    checkpoint = dict(checkpoint)
    checkpoint['model'] = state
    checkpoint['normalization_sources'] = args.statistics
    temporary = args.output + '.tmp'
    torch.save(checkpoint, temporary)
    os.replace(temporary, args.output)
    print('Averaged', count, 'normalization layers into', args.output)


if __name__ == '__main__':
    main()
