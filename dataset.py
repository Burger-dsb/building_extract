import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T


class SegFVG(Dataset):
    VALID_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')

    def __init__(self, root, split='train', img_size=512):
        self.root = os.path.abspath(root)
        self.split = split
        self.img_size = img_size

        split_file_candidates = [
            os.path.join(self.root, 'ImageSets', 'Segmentation', f'{split}.txt'),
            os.path.join(self.root, f'{split}.txt')
        ]
        split_file = next((p for p in split_file_candidates if os.path.isfile(p)), None)
        if split_file is None:
            raise FileNotFoundError(
                f'未找到{split}划分文件，尝试过：{split_file_candidates}'
            )

        with open(split_file, 'r') as f:
            self.names = [line.strip() for line in f.readlines() if line.strip()]

        image_dir_candidates = [
            os.path.join(self.root, 'images'),
            os.path.join(self.root, 'JPEGImages')
        ]
        label_dir_candidates = [
            os.path.join(self.root, 'masks'),
            os.path.join(self.root, 'SegmentationClass')
        ]
        self.img_dir = next((p for p in image_dir_candidates if os.path.isdir(p)), None)
        self.label_dir = next((p for p in label_dir_candidates if os.path.isdir(p)), None)
        if self.img_dir is None or self.label_dir is None:
            raise FileNotFoundError(
                f'未找到可用图像/标签目录，图像候选：{image_dir_candidates}，标签候选：{label_dir_candidates}'
            )

        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.names)

    def _find_path(self, directory, name):
        base_name = name.strip()
        direct_path = os.path.join(directory, base_name)
        if os.path.isfile(direct_path):
            return direct_path

        stem, ext = os.path.splitext(base_name)
        lookup_name = stem if ext else base_name
        for suffix in self.VALID_EXTS:
            candidate = os.path.join(directory, f'{lookup_name}{suffix}')
            if os.path.isfile(candidate):
                return candidate

        raise FileNotFoundError(f'未找到文件：{base_name}（目录：{directory}）')

    def __getitem__(self, idx):
        name = self.names[idx]
        img_path = self._find_path(self.img_dir, name)
        label_path = self._find_path(self.label_dir, name)

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'未找到图像文件：{img_path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if label is None:
            raise FileNotFoundError(f'未找到标签文件：{label_path}')

        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        if self.split == 'train':
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(np.flip(img, axis=1))
                label = np.ascontiguousarray(np.flip(label, axis=1))
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(np.flip(img, axis=0))
                label = np.ascontiguousarray(np.flip(label, axis=0))

        img = self.transform(img)
        label = (label > 0).astype(np.float32)
        label = torch.from_numpy(label).unsqueeze(0)
        return img, label



def get_loader(dataset, batch_size, num_workers, shuffle=True):
    """
    构建数据加载器
    :param dataset: 数据集实例 (SegFVG)
    :param batch_size: 批次大小
    :param num_workers: 线程数
    :param shuffle: 是否打乱
    :return: DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
