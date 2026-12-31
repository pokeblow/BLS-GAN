"""Build ordered registration pairs from a layer separation (LS) split."""

import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path


def write_dr_pairs(images, output_path):
    phases_by_joint = defaultdict(dict)
    for row in images:
        # The downstream loader adds the dataset directory to each DR path.
        phase = {key: row[key].split('/', 1)[1] for key in ('image', 'upper', 'lower')}
        joint, filename = phase['image'].split('/')
        phases_by_joint[joint][filename] = phase

    pairs = []
    for joint, phases in phases_by_joint.items():
        for moving, fixed in permutations(phases.values(), 2):
            pairs.append({
                'joint_name': joint,
                'moving': moving['image'],
                'moving_upper': moving['upper'],
                'moving_lower': moving['lower'],
                'fixed': fixed['image'],
                'fixed_upper': fixed['upper'],
                'fixed_lower': fixed['lower'],
            })

    with open(output_path, 'w', encoding='utf-8') as output:
        json.dump(pairs, output, ensure_ascii=False, indent=4)


if __name__ == '__main__':
    data_dir = Path(__file__).resolve().parent
    for split in ('train', 'test'):
        with (data_dir / f'LS_K1_all_{split}').open(encoding='utf-8') as source:
            write_dr_pairs(json.load(source), data_dir / f'DR_K1_{split}')
