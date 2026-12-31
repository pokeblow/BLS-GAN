"""Generate LS image lists and DR registration pairs."""

import argparse
import copy
import json
import os
import random
from collections import defaultdict
from itertools import permutations
from pathlib import Path

ROOT_PATH = os.getcwd()


def write_dr_pairs(images, output_path):
    """Pair distinct phases of each joint in both registration directions."""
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


def rebuild_dr_pairs(data_dir):
    for split in ('train', 'test'):
        with (data_dir / f'LS_K1_all_{split}').open(encoding='utf-8') as source:
            write_dr_pairs(json.load(source), data_dir / f'DR_K1_{split}')


def has_overlap(upper_path, lower_path):
    # Rebuilding DR pairs from existing splits requires only the standard library.
    import cv2
    import numpy as np
    from PIL import Image

    upper_mask = np.array(Image.open(upper_path))
    lower_mask = np.array(Image.open(lower_path))
    upper_mask[upper_mask != 0] = 1
    lower_mask[lower_mask != 0] = 1
    return np.sum(cv2.bitwise_and(upper_mask, lower_mask)) >= 20


def makeup_data(cross_list, file_path, cross, trainortest=''):
    root_path = 'Dataset_cases'

    file_list_nonoverlap = []
    file_list_overlap = []
    file_list = []

    for case in cross_list:
        phase_list_org = os.listdir(root_path + '/' + case)
        phase_list_check = [file for file in phase_list_org if '.bmp' not in file]
        for image in phase_list_check:
            # all images
            row_dic = {'image': '', 'upper': '', 'lower': '', 'background': ''}
            row_dic['image'] = root_path + '/' + case + '/' + image
            row_dic['upper'] = root_path + '/' + case + '/' + image[:-4] + '_mask_upper.bmp'
            row_dic['lower'] = root_path + '/' + case + '/' + image[:-4] + '_mask_lower.bmp'
            row_dic['background'] = root_path + '/background/' + '{}_{}'.format(case, image)
            if not os.path.isfile(row_dic['background']):
                raise FileNotFoundError(row_dic['background'])
            file_list.append(row_dic)

            if has_overlap(row_dic['upper'], row_dic['lower']):
                file_list_overlap.append(row_dic)
            else:
                file_list_nonoverlap.append(row_dic)

    # 将数据写入.json文件
    save_path = '{}/LS_{}_all_{}'.format(file_path, cross, trainortest)
    with open(save_path, 'w', encoding='utf-8') as json_file:
        json.dump(file_list, json_file, ensure_ascii=False, indent=4)

    save_path = '{}/LS_{}_overlap_{}'.format(file_path, cross, trainortest)
    with open(save_path, 'w', encoding='utf-8') as json_file:
        json.dump(file_list_overlap, json_file, ensure_ascii=False, indent=4)

    save_path = '{}/LS_{}_nonoverlap_{}'.format(file_path, cross, trainortest)
    with open(save_path, 'w', encoding='utf-8') as json_file:
        json.dump(file_list_nonoverlap, json_file, ensure_ascii=False, indent=4)

    save_path = '{}/DR_{}_{}'.format(file_path, cross, trainortest)
    write_dr_pairs(file_list, save_path)


def make_folds():
    root_path = ROOT_PATH + '/Dataset_cases'

    file_list = os.listdir(root_path)
    if '.DS_Store' in file_list:
        file_list.remove('.DS_Store')
    for i in file_list:
        if i[0] == 'b':
            file_list.remove(i)

    def partition_array(array, cross_valuation_count=4):
        cases_list = []
        random.shuffle(array)
        for case in array:
            overlap_count = 0
            phase_list_org = os.listdir(root_path + '/' + case)
            phase_list_check = [file for file in phase_list_org if '.bmp' not in file]
            for image in phase_list_check:
                stem = root_path + '/' + case + '/' + image[:-4]
                if has_overlap(stem + '_mask_upper.bmp', stem + '_mask_lower.bmp'):
                    overlap_count += 1

            tmp = {'name': case, 'image_count': len(phase_list_check), 'overlap_count': overlap_count}
            cases_list.append(tmp)
        print(cases_list)

        # 计算数组长度的一半
        part_length = len(array) // cross_valuation_count

        # 将数组划分为多个部分

        part_list = []
        for i in range(cross_valuation_count):
            part_dict = cases_list[part_length * i:part_length * (i + 1)]
            if i == cross_valuation_count - 1:
                part_dict = cases_list[part_length * i: len(array)]
            part = []
            count = 0
            count_overlap = 0
            for i in part_dict:
                part.append(i['name'])
                count += i['image_count']
                count_overlap += i['overlap_count']
            print('images count: ', count, 'overlap image count:', count_overlap)
            part_list.append(part)

        return part_list

    while True:
        part_list = partition_array(file_list)
        user_input = input("True or False (y/n)")
        if user_input.lower() == 'y':
            break

    for part_idx in range(len(part_list)):
        part_list_tmp = copy.deepcopy(part_list)
        test_data_list = part_list_tmp.pop(part_idx)
        train_data_list = []
        for i in part_list_tmp:
            train_data_list += i

        print(len(test_data_list), len(train_data_list))

        cross = 'K{}'.format(part_idx + 1)
        makeup_data(train_data_list, file_path=ROOT_PATH, cross=cross, trainortest='train')
        makeup_data(test_data_list, file_path=ROOT_PATH, cross=cross, trainortest='test')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Create LS and DR folds from Dataset_cases/ in the working directory.')
    parser.add_argument('--dr-only', action='store_true',
                        help='Rebuild DR_K1_train and DR_K1_test from the existing LS splits.')
    if parser.parse_args().dr_only:
        rebuild_dr_pairs(Path(__file__).resolve().parent)
    else:
        make_folds()
