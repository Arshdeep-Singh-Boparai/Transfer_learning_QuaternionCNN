
import numpy as np
import h5py
import csv
import time
import logging
import os
import glob
import matplotlib.pyplot as plt
import random
import librosa
import logging
import config




from utilities import int16_to_float32


class Base(object):
    def __init__(self, indexes_hdf5_path, batch_size, random_seed):
        self.batch_size = batch_size
        self.random_state = np.random.RandomState(random_seed)

        load_time = time.time()

        with h5py.File(indexes_hdf5_path, 'r') as hf:
            self.audio_names = [audio_name.decode() for audio_name in hf['audio_name'][:]]
            self.indexes_in_hdf5 = hf['index_in_hdf5'][:]
            self.targets = hf['target'][:].astype(np.float32)
            self.folds = hf['fold'][:].astype(np.int32)
        
        (self.audios_num, self.classes_num) = self.targets.shape
        logging.info('Training number: {}'.format(self.audios_num))
        logging.info('Load target time: {:.3f} s'.format(time.time() - load_time))

    def _augment_waveform(self, x, sr=config.sample_rate):
        ops = [
            lambda y: y * np.random.uniform(0.5, 2.0),
            lambda y: np.roll(y, int(np.random.uniform(-0.15, 0.15) * sr)),
            lambda y: librosa.effects.pitch_shift(y, sr, n_steps=np.random.uniform(-6, 6)),
            lambda y: librosa.effects.time_stretch(y, rate=np.random.uniform(0.5, 2.0)),
            lambda y: self._random_mask(y)
        ]
        n_apply = random.randint(1, 3)
        for op in random.sample(ops, n_apply):
            x = op(x)
        from features import pad_truncate_sequence
        x = pad_truncate_sequence(x, config.clip_samples)
        return x

    def _random_mask(self, y):
        y = y.copy()
        pct = np.random.uniform(0.0, 0.10)
        n  = int(len(y) * pct)
        if n > 0:
            idx = np.random.choice(len(y), n, replace=False)
            y[idx] = 0.0
        return y


class GtzanDataset(Base):
    def __init__(self, indexes_hdf5_path, batch_size, random_seed):
        super().__init__(indexes_hdf5_path, batch_size, random_seed)

    def __getitem__(self, meta):
        hdf5_path = meta['hdf5_path']
        index_in_hdf5 = meta['index_in_hdf5']
        augment = meta.get('augment', False)

        with h5py.File(hdf5_path, 'r') as hf:
            audio_name = hf['audio_name'][index_in_hdf5].decode()
            waveform = int16_to_float32(hf['waveform'][index_in_hdf5])
            target = hf['target'][index_in_hdf5].astype(np.float32)

        if augment:
            waveform = self._augment_waveform(waveform)

        return {
            'audio_name': audio_name,
            'waveform': waveform,
            'target': target
        }

    def __init__(self):
        """This class takes the meta of an audio clip as input, and return 
        the waveform and target of the audio clip. This class is used by DataLoader. 
        Args:
          clip_samples: int
          classes_num: int
        """
        pass
    
    def __getitem__(self, meta):
        """Load waveform and target of an audio clip.
        
        Args:
          meta: {
            'audio_name': str, 
            'hdf5_path': str, 
            'index_in_hdf5': int}
        Returns: 
          data_dict: {
            'audio_name': str, 
            'waveform': (clip_samples,), 
            'target': (classes_num,)}
        """
        hdf5_path = meta['hdf5_path']
        index_in_hdf5 = meta['index_in_hdf5']

        with h5py.File(hdf5_path, 'r') as hf:
            audio_name = hf['audio_name'][index_in_hdf5].decode()
            waveform = int16_to_float32(hf['waveform'][index_in_hdf5])
            target = hf['target'][index_in_hdf5].astype(np.float32)

        data_dict = {
            'audio_name': audio_name, 'waveform': waveform, 'target': target}
            
        return data_dict


class Base(object):
    def __init__(self, indexes_hdf5_path, batch_size, random_seed):
        """Base class of train sampler.
        
        Args:
          indexes_hdf5_path: string
          batch_size: int
          black_list_csv: string
          random_seed: int
        """
        self.batch_size = batch_size
        self.random_state = np.random.RandomState(random_seed)

        # Load target
        load_time = time.time()

        with h5py.File(indexes_hdf5_path, 'r') as hf:
            self.audio_names = [audio_name.decode() for audio_name in hf['audio_name'][:]]
            # self.hdf5_paths = [hdf5_path.decode() for hdf5_path in hf['hdf5_path'][:]]
            self.indexes_in_hdf5 = hf['index_in_hdf5'][:]
            self.targets = hf['target'][:].astype(np.float32)
            self.folds = hf['fold'][:].astype(np.int32)
        
        (self.audios_num, self.classes_num) = self.targets.shape
        logging.info('Training number: {}'.format(self.audios_num))
        logging.info('Load target time: {:.3f} s'.format(time.time() - load_time))




    def _augment_waveform(self, x, sr=config.sample_rate):
        ops = [
            lambda y: y * np.random.uniform(0.5, 2.0),
            lambda y: np.roll(y, int(np.random.uniform(-0.15, 0.15) * sr)),
            lambda y: librosa.effects.pitch_shift(y, sr, n_steps=np.random.uniform(-6, 6)),
            lambda y: librosa.effects.time_stretch(y, rate=np.random.uniform(0.5, 2.0)),
            lambda y: self._random_mask(y)
        ]
        n_apply = random.randint(1, 3)
        for op in random.sample(ops, n_apply):
            x = op(x)
        from features import pad_truncate_sequence
        x = pad_truncate_sequence(x, config.clip_samples)
        return x

    def _random_mask(self, y):
        y = y.copy()
        pct = np.random.uniform(0.0, 0.10)
        n  = int(len(y) * pct)
        if n > 0:
            idx = np.random.choice(len(y), n, replace=False)
            y[idx] = 0.0
        return y

class BalancedTrainSampler(object):
    def __init__(self, hdf5_path, holdout_fold, batch_size,
                 target_samples_per_class=10000, random_seed=1234):
        self.hdf5_path  = hdf5_path
        self.batch_size = batch_size
        self.random_state = np.random.RandomState(random_seed)
        self.target_samples_per_class = target_samples_per_class

        with h5py.File(hdf5_path, 'r') as hf:
            self.folds   = hf['fold'][:].astype(np.int32)
            self.targets = hf['target'][:].astype(np.float32)

        self.train_idxs = np.where(self.folds != int(holdout_fold))[0]
        self.classes_num = self.targets.shape[1]

        self.indexes, self.aug_flags = [], []
        self.pointer = 0
        self._prepare_epoch_indices()

    def _prepare_epoch_indices(self):
        idxs, flags = [], []
        for c in range(self.classes_num):
            cls_idxs = [i for i in self.train_idxs if self.targets[i, c] == 1.0]
            cls_count = len(cls_idxs)
            if cls_count >= self.target_samples_per_class:
                chosen = self.random_state.choice(cls_idxs, size=self.target_samples_per_class, replace=False)
                idxs.extend(chosen)
                flags.extend([False] * self.target_samples_per_class)
            else:
                repeats = self.target_samples_per_class - cls_count
                dup     = self.random_state.choice(cls_idxs, size=repeats, replace=True)
                idxs.extend(cls_idxs + dup.tolist())
                flags.extend([False] * cls_count + [True] * repeats)
        perm = self.random_state.permutation(len(idxs))
        self.indexes    = list(np.array(idxs)[perm])
        self.aug_flags  = list(np.array(flags)[perm])
        self.pointer    = 0

    def __iter__(self):
        while True:
            if self.pointer == 0:
                self._prepare_epoch_indices()
            batch_meta = []
            for _ in range(self.batch_size):
                idx    = self.indexes[self.pointer]
                aug_fl = self.aug_flags[self.pointer]
                self.pointer += 1
                if self.pointer >= len(self.indexes):
                    self.pointer = 0
                batch_meta.append({
                    'hdf5_path': self.hdf5_path,
                    'index_in_hdf5': idx,
                    'augment': aug_fl
                })
            yield batch_meta


class TrainSampler(object):
    def __init__(self, hdf5_path, holdout_fold, batch_size, exclude_class_index=None, random_seed=1234):
        """Balanced sampler. Generate batch meta for training.

        Args:
          hdf5_path: string
          holdout_fold: int
          batch_size: int
          exclude_class_index: int or None
          random_seed: int
        """
        self.hdf5_path = hdf5_path
        self.batch_size = batch_size
        self.exclude_class_index = exclude_class_index
        self.random_state = np.random.RandomState(random_seed)

        with h5py.File(hdf5_path, 'r') as hf:
            self.folds = hf['fold'][:].astype(np.int32)
            self.targets = hf['target'][:].astype(np.float32)

        train_fold_indexes = np.where(self.folds != int(holdout_fold))[0]

        if exclude_class_index is not None:
            self.indexes = [i for i in train_fold_indexes if self.targets[i][exclude_class_index] != 1.0]
        else:
            self.indexes = train_fold_indexes.tolist()

        self.audios_num = len(self.indexes)
        self.random_state.shuffle(self.indexes)
        self.pointer = 0

    def __iter__(self):
        batch_size = self.batch_size
        while True:
            batch_meta = []
            i = 0
            while i < batch_size:
                index = self.indexes[self.pointer]
                self.pointer += 1

                if self.pointer >= self.audios_num:
                    self.pointer = 0
                    self.random_state.shuffle(self.indexes)

                batch_meta.append({
                    'hdf5_path': self.hdf5_path,
                    'index_in_hdf5': index})
                i += 1

            yield batch_meta

    def state_dict(self):
        return {'indexes': self.indexes, 'pointer': self.pointer}

    def load_state_dict(self, state):
        self.indexes = state['indexes']
        self.pointer = state['pointer']


class EvaluateSampler(object):
    def __init__(self, hdf5_path, holdout_fold, batch_size, exclude_class_index=None, random_seed=1234):
        """Sampler for evaluation. Generates batch metadata for validation fold.

        Args:
          hdf5_path: string
          holdout_fold: int
          batch_size: int
          exclude_class_index: int or None
          random_seed: int
        """
        self.hdf5_path = hdf5_path
        self.batch_size = batch_size

        with h5py.File(hdf5_path, 'r') as hf:
            self.folds = hf['fold'][:].astype(np.int32)
            self.targets = hf['target'][:].astype(np.float32)

        val_fold_indexes = np.where(self.folds == int(holdout_fold))[0]

        if exclude_class_index is not None:
            self.indexes = [i for i in val_fold_indexes if self.targets[i][exclude_class_index] != 1.0]
        else:
            self.indexes = val_fold_indexes.tolist()

        self.audios_num = len(self.indexes)

    def __iter__(self):
        batch_size = self.batch_size
        pointer = 0

        while pointer < self.audios_num:
            batch_indexes = np.arange(pointer, min(pointer + batch_size, self.audios_num))
            batch_meta = [{
                'hdf5_path': self.hdf5_path,
                'index_in_hdf5': self.indexes[i]
            } for i in batch_indexes]
            pointer += batch_size
            yield batch_meta

def collate_fn(list_data_dict, exclude_class_index=None):
    np_data_dict = {}

    if exclude_class_index is not None:
        for d in list_data_dict:
            assert d['target'][exclude_class_index] == 0.0, \
                f"Found excluded class index {exclude_class_index} in batch!"

    for key in list_data_dict[0].keys():
        np_data_dict[key] = np.array([data_dict[key] for data_dict in list_data_dict])
    
    return np_data_dict

