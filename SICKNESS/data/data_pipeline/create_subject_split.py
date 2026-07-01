

import h5py
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple
import random


def extract_subject_id(sample_id: str) -> str:

    return sample_id.split('_clip_')[0]


def load_and_group_by_subject(hdf5_file: str, split: str) -> Dict[str, List[int]]:

    print(f"\n正在加载 {split} 集合...")

    with h5py.File(hdf5_file, 'r') as f:
        split_group = f[split]
        sample_ids = split_group['sample_ids'][:]


        if isinstance(sample_ids[0], bytes):
            sample_ids = [sid.decode('utf-8') for sid in sample_ids]


        subject_samples = defaultdict(list)
        for idx, sample_id in enumerate(sample_ids):
            subject_id = extract_subject_id(sample_id)
            subject_samples[subject_id].append(idx)

        print(f"  总样本数: {len(sample_ids)}")
        print(f"  受试者数: {len(subject_samples)}")
        for subject, indices in sorted(subject_samples.items()):
            print(f"    {subject}: {len(indices)} 样本")

    return dict(subject_samples)


def create_subject_level_splits(
    all_subjects: List[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:


    random.seed(seed)


    subjects = all_subjects.copy()
    random.shuffle(subjects)


    n_subjects = len(subjects)
    n_train = int(n_subjects * train_ratio)
    n_val = int(n_subjects * val_ratio)


    if n_train + n_val >= n_subjects:
        n_train = n_subjects - 2
        n_val = 1


    train_subjects = subjects[:n_train]
    val_subjects = subjects[n_train:n_train + n_val]
    test_subjects = subjects[n_train + n_val:]

    return sorted(train_subjects), sorted(val_subjects), sorted(test_subjects)


def create_new_hdf5_with_subject_split(
    input_file: str,
    output_file: str,
    train_subjects: List[str],
    val_subjects: List[str],
    test_subjects: List[str]
):

    print(f"\n开始创建受试者级划分的HDF5文件...")
    print(f"  输入: {input_file}")
    print(f"  输出: {output_file}")


    print("\n第一遍：分析样本归属...")
    all_sample_ids = []
    split_offsets = {'train': 0, 'val': 0, 'test': 0}
    current_offset = 0

    with h5py.File(input_file, 'r') as f:
        for split in ['train', 'val', 'test']:
            if split not in f:
                continue

            split_offsets[split] = current_offset
            split_group = f[split]
            sample_ids = split_group['sample_ids'][:]


            if isinstance(sample_ids[0], bytes):
                sample_ids = [sid.decode('utf-8') for sid in sample_ids]
            else:
                sample_ids = list(sample_ids)

            all_sample_ids.extend([(sid, split, i) for i, sid in enumerate(sample_ids)])
            current_offset += len(sample_ids)
            print(f"  {split}: {len(sample_ids)} 样本")


    print("\n正在按受试者分组...")
    subject_samples = defaultdict(list)
    for sample_id, split, idx in all_sample_ids:
        subject_id = extract_subject_id(sample_id)
        subject_samples[subject_id].append((sample_id, split, idx))


    def get_samples_for_subjects(subjects: List[str]) -> List[Tuple[str, str, int]]:
        samples = []
        for subject in subjects:
            samples.extend(subject_samples[subject])
        return samples

    train_samples = get_samples_for_subjects(train_subjects)
    val_samples = get_samples_for_subjects(val_subjects)
    test_samples = get_samples_for_subjects(test_subjects)

    print(f"\n新划分统计:")
    print(f"  Train: {len(train_subjects)} 受试者, {len(train_samples)} 样本")
    print(f"    受试者: {train_subjects}")
    print(f"  Val: {len(val_subjects)} 受试者, {len(val_samples)} 样本")
    print(f"    受试者: {val_subjects}")
    print(f"  Test: {len(test_subjects)} 受试者, {len(test_samples)} 样本")
    print(f"    受试者: {test_subjects}")


    print(f"\n第二遍：复制数据到新文件...")

    with h5py.File(input_file, 'r') as f_in:
        with h5py.File(output_file, 'w') as f_out:
            for new_split_name, samples in [
                ('train', train_samples),
                ('val', val_samples),
                ('test', test_samples)
            ]:
                if len(samples) == 0:
                    continue

                print(f"\n  处理 {new_split_name} ({len(samples)} 样本)...")


                first_sample_id, first_old_split, first_idx = samples[0]
                video_shape = f_in[first_old_split]['video'].shape[1:]
                eeg_shape = f_in[first_old_split]['eeg'].shape[1:]
                motion_shape = f_in[first_old_split]['motion'].shape[1:]


                split_group = f_out.create_group(new_split_name)


                video_ds = split_group.create_dataset(
                    'video',
                    shape=(len(samples),) + video_shape,
                    dtype='float32',
                    compression='gzip',
                    compression_opts=4
                )
                eeg_ds = split_group.create_dataset(
                    'eeg',
                    shape=(len(samples),) + eeg_shape,
                    dtype='float32',
                    compression='gzip',
                    compression_opts=4
                )
                motion_ds = split_group.create_dataset(
                    'motion',
                    shape=(len(samples),) + motion_shape,
                    dtype='float32',
                    compression='gzip',
                    compression_opts=4
                )
                labels_list = []
                sample_ids_list = []


                chunk_size = 100
                for chunk_start in range(0, len(samples), chunk_size):
                    chunk_end = min(chunk_start + chunk_size, len(samples))
                    chunk_samples = samples[chunk_start:chunk_end]

                    if chunk_start % 500 == 0:
                        print(f"    进度: {chunk_start}/{len(samples)} ({chunk_start*100//len(samples)}%)")

                    for i, (sample_id, old_split, old_idx) in enumerate(chunk_samples):
                        new_idx = chunk_start + i


                        video_ds[new_idx] = f_in[old_split]['video'][old_idx]
                        eeg_ds[new_idx] = f_in[old_split]['eeg'][old_idx]
                        motion_ds[new_idx] = f_in[old_split]['motion'][old_idx]
                        labels_list.append(int(f_in[old_split]['labels'][old_idx]))
                        sample_ids_list.append(sample_id)

                print(f"    进度: {len(samples)}/{len(samples)} (100%)")


                labels_ds = split_group.create_dataset(
                    'labels',
                    data=np.array(labels_list, dtype='int8'),
                    compression='gzip',
                    compression_opts=4
                )

                dt = h5py.string_dtype(encoding='utf-8')
                sample_ids_ds = split_group.create_dataset(
                    'sample_ids',
                    data=np.array(sample_ids_list, dtype=dt),
                    compression='gzip',
                    compression_opts=4
                )


                split_group.attrs['num_samples'] = len(samples)
                split_group.attrs['subjects'] = ','.join(
                    train_subjects if new_split_name == 'train'
                    else val_subjects if new_split_name == 'val'
                    else test_subjects
                )


                unique, counts = np.unique(labels_list, return_counts=True)
                label_dist = {int(label): int(count) for label, count in zip(unique, counts)}
                split_group.attrs['label_distribution'] = str(label_dist)

                print(f"    ✓ {new_split_name} 完成")

    print(f"\n✓ 创建完成: {output_file}")


def verify_no_subject_leakage(hdf5_file: str):

    print(f"\n验证数据划分（检查受试者泄露）...")

    with h5py.File(hdf5_file, 'r') as f:
        split_subjects = {}

        for split in ['train', 'val', 'test']:
            if split not in f:
                continue

            split_group = f[split]
            sample_ids = split_group['sample_ids'][:]


            if isinstance(sample_ids[0], bytes):
                sample_ids = [sid.decode('utf-8') for sid in sample_ids]


            subjects = set([extract_subject_id(sid) for sid in sample_ids])
            split_subjects[split] = subjects

            print(f"\n{split}:")
            print(f"  样本数: {len(sample_ids)}")
            print(f"  受试者数: {len(subjects)}")
            print(f"  受试者: {sorted(subjects)}")


        print(f"\n交集检查:")
        train_val = split_subjects['train'] & split_subjects['val']
        train_test = split_subjects['train'] & split_subjects['test']
        val_test = split_subjects['val'] & split_subjects['test']

        print(f"  Train ∩ Val: {train_val if train_val else '无 ✓'}")
        print(f"  Train ∩ Test: {train_test if train_test else '无 ✓'}")
        print(f"  Val ∩ Test: {val_test if val_test else '无 ✓'}")

        if not (train_val or train_test or val_test):
            print(f"\n✓ 验证通过！没有受试者泄露。")
            return True
        else:
            print(f"\n✗ 验证失败！存在受试者泄露。")
            return False


def main():

    print("="*70)
    print("受试者级数据划分脚本")
    print("="*70)


    input_file = 'data/dataset.h5'
    output_file = 'data/dataset_subject_split.h5'


    print("\n" + "="*70)
    print("Step 1: 分析当前数据集")
    print("="*70)


    subject_samples = load_and_group_by_subject(input_file, 'train')
    all_subjects = list(subject_samples.keys())

    print(f"\n所有受试者 ({len(all_subjects)}):")
    print(f"  {sorted(all_subjects)}")


    print("\n" + "="*70)
    print("Step 2: 创建受试者级划分")
    print("="*70)

    train_subjects, val_subjects, test_subjects = create_subject_level_splits(
        all_subjects,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )

    print(f"\n划分结果:")
    print(f"  Train: {len(train_subjects)} 受试者 - {train_subjects}")
    print(f"  Val:   {len(val_subjects)} 受试者 - {val_subjects}")
    print(f"  Test:  {len(test_subjects)} 受试者 - {test_subjects}")


    assert len(set(train_subjects) & set(val_subjects)) == 0, "Train和Val有交集！"
    assert len(set(train_subjects) & set(test_subjects)) == 0, "Train和Test有交集！"
    assert len(set(val_subjects) & set(test_subjects)) == 0, "Val和Test有交集！"
    print("\n✓ 受试者划分验证通过（无交集）")


    print("\n" + "="*70)
    print("Step 3: 创建新的HDF5文件")
    print("="*70)

    create_new_hdf5_with_subject_split(
        input_file,
        output_file,
        train_subjects,
        val_subjects,
        test_subjects
    )


    print("\n" + "="*70)
    print("Step 4: 验证新文件")
    print("="*70)

    success = verify_no_subject_leakage(output_file)

    if success:
        print("\n" + "="*70)
        print("✓ 所有步骤完成！")
        print("="*70)
        print(f"\n新的受试者级划分文件: {output_file}")
        print("\n使用方法:")
        print(f"  train_loader = create_dataloader('{output_file}', split='train')")
        print("\n注意: 这个新文件确保了受试者互斥，避免了数据泄露问题。")
    else:
        print("\n" + "="*70)
        print("✗ 验证失败，请检查代码")
        print("="*70)


if __name__ == "__main__":
    main()
