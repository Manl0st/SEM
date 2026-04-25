import os
from random import randint

import torch.utils.data as data
from PIL import Image


class SRDataset(data.Dataset):
    def __init__(
        self,
        path,
        train=True,
        transform=None,
        augmentation=None,
        hr_patch=32,
        scale=2,
        flatten_hr=True,
    ):
        self.path = os.path.join(path, "train" if train else "test")
        self.train = train
        self.transform = transform
        self.augmentation = augmentation
        self.hr_patch = hr_patch
        self.scale = scale
        self.flatten_hr = flatten_hr

        self.files = os.listdir(self.path)
        self.length = len(self.files)

    def __getitem__(self, index):
        path_file = os.path.join(self.path, self.files[index])

        img = Image.open(path_file).convert("RGB")
        W, H = img.size

        if self.train:
            left = randint(0, W - self.hr_patch)
            top = randint(0, H - self.hr_patch)

            hr = img.crop((left, top, left + self.hr_patch, top + self.hr_patch))

            if self.augmentation:
                hr = self.augmentation(hr)
        else:
            left = max(0, (W - self.hr_patch) // 2)
            top = max(0, (H - self.hr_patch) // 2)
            hr = img.crop((left, top, left + self.hr_patch, top + self.hr_patch))

        lr = hr.resize(
            (self.hr_patch // self.scale, self.hr_patch // self.scale),
            Image.Resampling.BICUBIC,
        )

        if self.transform:
            hr = self.transform(hr)
            lr = self.transform(lr)

        if self.flatten_hr:
            hr = hr.reshape(-1)

        return lr, hr

    def __len__(self):
        return self.length
