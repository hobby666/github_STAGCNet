# utils/dataloader.py (Refactored and Robust Version)
import sys
import os
import warnings
import lmdb
import pickle
import numpy as np
from torch.utils.data.dataset import Dataset
import albumentations as A
import torch
from tqdm import tqdm
import random

# --- 核心修改：将 config 导入移到文件顶部 (此部分无改动) ---
from config import IN_CHANNELS, INPUT_SHAPE, NUM_TIMESTEPS
# from ..config import IN_CHANNELS, INPUT_SHAPE, NUM_TIMESTEPS


warnings.filterwarnings('ignore', message='ShiftScaleRotate is a special case of Affine transform')


class SpatioTemporalDataset(Dataset):
    """
    [高性能版] 从“零拷贝”LMDB数据库中高速读取时空数据立方体的加载器。
    集成了可配置的类别均衡过采样功能，以提升稀有类别的学习效果。
    
    [优化] 此版本经过重构，增强了错误处理和代码可读性。
    """

    def __init__(self, lmdb_path, input_shape, num_classes, train, aug_config=None, oversampling_config=None,
                 num_timesteps=4):
        super().__init__()
        self.lmdb_path = lmdb_path
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.train = train
        self.env = None # 每个worker将创建自己的env句柄
        self.num_timesteps = num_timesteps
        self.keys = []
        self.length = 0

        # [优化] 将元数据加载从主逻辑中分离
        self._load_metadata()

        # [重构] 如果是训练模式，则执行过采样和数据增强设置
        if self.train:
            self.oversampling_config = oversampling_config if oversampling_config is not None else {'enabled': False}
            if self.oversampling_config.get('enabled', False):
                self._perform_oversampling()

            self.aug_config = aug_config if aug_config is not None else {'enabled': False}
            self.transform = self._setup_augmentations() if self.aug_config.get('enabled', False) else None
        else:
            self.transform = None

    def _load_metadata(self):
        """
        [新增方法] 从LMDB数据库安全地加载元数据（长度和键列表）。
        """
        # [优化] 增加对LMDB打开失败的异常捕获
        try:
            temp_env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        except lmdb.Error as e:
            raise FileNotFoundError(f"CRITICAL ERROR: Failed to open LMDB at '{self.lmdb_path}'. DB may not exist or is corrupt. LMDB Error: {e}")

        with temp_env.begin(write=False) as txn:
            length_bytes = txn.get(b'__len__')
            keys_bytes = txn.get(b'__keys__')
            if length_bytes is None or keys_bytes is None:
                temp_env.close()
                raise ValueError(f"CRITICAL ERROR: LMDB at '{self.lmdb_path}' is incomplete. Missing '__len__' or '__keys__'.")
            
            # [优化] 增加对 unpickle 失败的异常捕获
            try:
                self.length = pickle.loads(length_bytes)
                self.keys = pickle.loads(keys_bytes)
            except Exception as e:
                temp_env.close()
                raise ValueError(f"CRITICAL ERROR: Failed to unpickle metadata from LMDB at '{self.lmdb_path}'. Error: {e}")
        temp_env.close()

    def _perform_oversampling(self):
        """
        [新增方法] 扫描数据库并根据配置扩展键列表，以实现对稀有类别的过采样。
        """
        print("\n[INFO] Class-balanced oversampling is ENABLED by config.")
        rare_classes_to_sample = self.oversampling_config.get('factors', {})
        if not rare_classes_to_sample:
            print("[WARNING] Oversampling enabled, but no factors defined in config. Skipping.")
            return

        print(f"[INFO] Oversampling factors: {rare_classes_to_sample}")
        keys_with_rare_classes = {class_id: [] for class_id in rare_classes_to_sample.keys()}
        
        scan_env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        with scan_env.begin(write=False) as txn:
            for key in tqdm(self.keys, desc="Scanning LMDB for rare classes"):
                key_str = key.decode() if isinstance(key, bytes) else str(key)
                label_meta_key = f'{key_str}_label_meta'.encode()
                label_bytes_key = f'{key_str}_label_bytes'.encode()
                
                label_meta_bytes = txn.get(label_meta_key)
                label_bytes_data = txn.get(label_bytes_key)

                if label_meta_bytes and label_bytes_data:
                    try:
                        label_meta = pickle.loads(label_meta_bytes)
                        label_img = np.frombuffer(label_bytes_data, dtype=np.dtype(label_meta['dtype'])).reshape(label_meta['shape'])
                        unique_classes = np.unique(label_img)
                        for class_id in rare_classes_to_sample.keys():
                            if class_id in unique_classes:
                                keys_with_rare_classes[class_id].append(key)
                    except Exception as e:
                        print(f"WARNING: Failed to decode label for sample {key_str}. Skipping for oversampling scan. Error: {e}")

        print("[INFO] Scanning complete. Augmenting dataset keys...")
        original_key_count = len(self.keys)
        for class_id, factor in rare_classes_to_sample.items():
            keys_to_add = keys_with_rare_classes.get(class_id, [])
            # [优化] 使用更高效的方式添加样本，并确保 factor > 1 才执行
            if keys_to_add and factor > 1:
                # factor-1, 因为原始样本已经存在一份
                num_to_add = len(keys_to_add) * (factor - 1)
                self.keys.extend(np.random.choice(keys_to_add, size=num_to_add, replace=True).tolist())
                print(f"        Oversampling class '{class_id}' by factor {factor}. Added {num_to_add} samples.")
        
        self.length = len(self.keys)
        # 确保在主进程中设置的np.random.seed生效
        random.shuffle(self.keys) 
        print(f"[INFO] Oversampling finished. Dataset size: {original_key_count} -> {self.length}.\n")
        scan_env.close()
    
    def _setup_augmentations(self):
        """
        [新增方法] 初始化Albumentations数据增强管道。
        """
        prob = self.aug_config.get('prob', 0.5)
        # 使用从 config 导入的 NUM_TIMESTEPS
        additional_targets = {f'image{i}': 'image' for i in range(1, NUM_TIMESTEPS)}
        
        return A.Compose([
            A.HorizontalFlip(p=prob),
            A.VerticalFlip(p=prob),
            A.RandomRotate90(p=prob),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=prob, 
                               interpolation=1, border_mode=4), # cv2.INTER_LINEAR, BORDER_REFLECT_101
            A.RandomBrightnessContrast(p=0.2),
        ], additional_targets=additional_targets)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.env is None:
            self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        
        key = self.keys[index]
        key_str = key.decode() if isinstance(key, bytes) else str(key)

        with self.env.begin(write=False) as txn:
            # [优化] 使用更健壮的try-except块来处理所有可能的读取错误
            try:
                # 获取所有数据
                image_meta_bytes = txn.get(f'{key_str}_image_meta'.encode())
                image_bytes_data = txn.get(f'{key_str}_image_bytes'.encode())
                label_meta_bytes = txn.get(f'{key_str}_label_meta'.encode())
                label_bytes_data = txn.get(f'{key_str}_label_bytes'.encode())

                # 检查是否有任何部分丢失
                if any(x is None for x in [image_meta_bytes, image_bytes_data, label_meta_bytes, label_bytes_data]):
                    raise ValueError("Missing one or more data components in LMDB")

                # 反序列化数据
                img_meta = pickle.loads(image_meta_bytes)
                img_cube = np.frombuffer(image_bytes_data, dtype=np.dtype(img_meta['dtype'])).reshape(img_meta['shape'])
                
                label_meta = pickle.loads(label_meta_bytes)
                label_img = np.frombuffer(label_bytes_data, dtype=np.dtype(label_meta['dtype'])).reshape(label_meta['shape'])

            except (ValueError, pickle.UnpicklingError, lmdb.Error) as e:
                warnings.warn(f"WARNING: Corrupt or incomplete data for key '{key_str}'. Returning a dummy sample. Error: {e}")
                # 使用从文件顶部导入的全局常量
                dummy_img = np.zeros((self.num_timesteps, IN_CHANNELS, self.input_shape[0], self.input_shape[1]), dtype=np.float32)
                dummy_label = np.zeros(self.input_shape, dtype=np.int64)
                return dummy_img, dummy_label

        # 预处理 (无改动)
        img_cube = np.nan_to_num(img_cube, nan=0.0, posinf=1.0, neginf=-1.0)
        img_cube = np.clip(img_cube, a_min=-1.0, a_max=1.0)

        # 数据增强 (无改动)
        if self.transform:
            img_cube_hwc = np.transpose(img_cube, (0, 2, 3, 1))
            transform_input = {'image': img_cube_hwc[0], 'mask': label_img}
            for i in range(1, self.num_timesteps):
                transform_input[f'image{i}'] = img_cube_hwc[i]
            
            augmented = self.transform(**transform_input)
            
            transformed_images = [augmented['image']] + [augmented[f'image{i}'] for i in range(1, self.num_timesteps)]
            img_cube_transformed_hwc = np.stack(transformed_images, axis=0)
            label_img = augmented['mask']

            img_cube = np.transpose(img_cube_transformed_hwc, (0, 3, 1, 2))
        
        # 调试代码 (无改动)
        if self.train:
            base_shape = img_cube.shape[2:]
            for t in range(1, img_cube.shape[0]):
                current_shape = img_cube[t].shape[1:]
                if current_shape != base_shape:
                    raise ValueError(f"FATAL: Inconsistent spatial dimensions for key '{key_str}'. Base: {base_shape}, T{t}: {current_shape}.")

        # [优化] 确保输出为内存连续的数组，可以略微提升后续处理速度
        return np.ascontiguousarray(img_cube, dtype=np.float32), np.ascontiguousarray(label_img, dtype=np.int64)


def spatio_temporal_collate(batch):
    """
    [优化] 使用更Pythonic和高效的方式来整理批次数据。
    """
    # 使用 zip(*) 将 (image, label) 对的列表转换为 (image1, image2, ...), (label1, label2, ...)
    images, labels = zip(*batch)
    
    # 直接在堆叠后的numpy数组上创建Tensor，更清晰
    images_tensor = torch.from_numpy(np.stack(images, axis=0))
    labels_tensor = torch.from_numpy(np.stack(labels, axis=0)).long()
    
    return images_tensor, labels_tensor
