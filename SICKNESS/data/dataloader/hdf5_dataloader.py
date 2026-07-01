import h5py
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from typing import Tuple, Dict, TypeVar
import os
import warnings


T = TypeVar('T', bound=torch.Tensor)

class HDF5MultiModalDataset(Dataset):


    _size_cache = {}

    def __init__(self, hdf5_file: str, split: str = 'train', use_mmap: bool = False):

        self.hdf5_file = hdf5_file
        self.split = split
        self.use_mmap = use_mmap


        self.hf = None
        self.split_group = None
        self.video = None
        self.eeg = None
        self.motion = None
        self.labels = None
        self.sample_ids = None


        self._pid = None


        cache_key = (hdf5_file, split)
        if cache_key not in HDF5MultiModalDataset._size_cache:
            print(">>> Reading dataset size...")
            with h5py.File(hdf5_file, 'r') as f:
                if split not in f:
                    raise KeyError(f"Split '{split}' not found in HDF5 file. Available: {list(f.keys())}")

                if 'num_samples' in f[split].attrs:
                    self.num_samples = f[split].attrs['num_samples']
                elif 'labels' in f[split]:
                    self.num_samples = f[split]['labels'].shape[0]
                    print(f"    Note: 'num_samples' attribute missing, inferred from labels shape: {self.num_samples}")
                else:
                    raise KeyError(f"Cannot determine dataset size: 'num_samples' attribute missing and 'labels' dataset not found in split '{split}'")
            print(f">>> Dataset size: {self.num_samples}")
            HDF5MultiModalDataset._size_cache[cache_key] = self.num_samples
        else:

            self.num_samples = HDF5MultiModalDataset._size_cache[cache_key]

    def _open_hdf5(self):

        current_pid = os.getpid()

        if self.hf is None or self._pid != current_pid:


            if self.hf is not None:
                try:
                    self.hf.close()
                except:
                    pass


            if self.use_mmap:


                try:
                    file_size = os.path.getsize(self.hdf5_file)
                except Exception:
                    file_size = None


                CORE_DRIVER_MAX = 500 * 1024 * 1024

                if file_size is not None and file_size > CORE_DRIVER_MAX:
                    warnings.warn(
                        f"HDF5 file is large ({file_size / (1024**2):.1f} MB). "
                        "Ignoring use_mmap=True to avoid loading entire file into memory. "
                        "Open with normal driver instead.",
                        ResourceWarning,
                    )
                    self.hf = h5py.File(self.hdf5_file, 'r')
                else:

                    self.hf = h5py.File(self.hdf5_file, 'r', driver='core', backing_store=False)
            else:
                self.hf = h5py.File(self.hdf5_file, 'r')


            self.split_group = self.hf[self.split]
            self.video = self.split_group['video']
            self.eeg = self.split_group['eeg']
            self.motion = self.split_group['motion']
            self.labels = self.split_group['labels']
            self.sample_ids = self.split_group['sample_ids']


            self._pid = current_pid

    def __getstate__(self):

        state = self.__dict__.copy()

        state['hf'] = None
        state['split_group'] = None
        state['video'] = None
        state['eeg'] = None
        state['motion'] = None
        state['labels'] = None
        state['sample_ids'] = None
        state['_pid'] = None
        return state

    def __setstate__(self, state):

        self.__dict__.update(state)


    def __len__(self) -> int:

        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], int]:


        self._open_hdf5()


        video_data = torch.from_numpy(self.video[idx])
        eeg_data = torch.from_numpy(self.eeg[idx])
        motion_data = torch.from_numpy(self.motion[idx])
        label = int(self.labels[idx])
        sample_id = str(self.sample_ids[idx])


        video_data = self._normalization(video_data)
        eeg_data = self._normalization(eeg_data)
        motion_data = self._normalization(motion_data)


        data = {
            'video': video_data,
            'eeg': eeg_data,
            'motion': motion_data,
            'sample_id': sample_id
        }

        return data, label

    def close(self):

        if hasattr(self, 'hf') and self.hf is not None:
            try:
                self.hf.close()
            except:
                pass
            self.hf = None

    def _normalization(self, x: torch.Tensor) -> T:

        x_min = x.amin(dim=tuple(range(1, x.dim())), keepdim=True)
        x_max = x.amax(dim=tuple(range(1, x.dim())), keepdim=True)
        x_norm = (x - x_min) / (x_max - x_min + 1e-8)
        return x_norm

def _default_worker_init_fn(worker_id):

    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    dataset = worker_info.dataset
    try:
        dataset._open_hdf5()
    except Exception:

        pass


def _collate_batch(batch):

    data_list = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)


    video = torch.stack([d['video'] for d in data_list], dim=0)
    eeg = torch.stack([d['eeg'] for d in data_list], dim=0)
    motion = torch.stack([d['motion'] for d in data_list], dim=0)
    sample_ids = [d['sample_id'] for d in data_list]

    return {'video': video, 'eeg': eeg, 'motion': motion, 'sample_id': sample_ids}, labels


def create_dataloader(
    hdf5_file: str,
    split: str = 'train',
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    use_mmap: bool = False,
    sampler = None
) -> DataLoader:


    dataset = HDF5MultiModalDataset(
        hdf5_file=hdf5_file,
        split=split,
        use_mmap=use_mmap
    )


    if sampler is not None:
        shuffle = False


    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if num_workers > 0 else 0,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=_default_worker_init_fn,
        collate_fn=_collate_batch,
        drop_last=(split == 'train')
    )

    return dataloader