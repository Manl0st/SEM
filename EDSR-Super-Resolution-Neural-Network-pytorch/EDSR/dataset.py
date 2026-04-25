import os
from random import randint

import torch.utils.data as data
from PIL import Image


class SRDataset(data.Dataset):
    def __init__(self, path, train=True, transform=None, augmentation=None):
        self.path = os.path.join(path, "train" if train else "valid")
        self.train = train
        self.transform = transform
        self.augmentation = augmentation

        self.files = os.listdir(self.path)
        self.length = len(self.files)

    def __getitem__(self, index):
        scale = 2
        hr_patch = 96

        path_file = os.path.join(self.path, self.files[index])

        img = Image.open(path_file).convert("RGB")
        W, H = img.size

        if self.train:
            left = randint(0, W - hr_patch)
            top = randint(0, H - hr_patch)

            hr = img.crop((left, top, left + hr_patch, top + hr_patch))

            if self.augmentation:
                hr = self.augmentation(hr)

            lr = hr.resize(
                (hr_patch // scale, hr_patch // scale), Image.Resampling.BICUBIC
            )
        else:
            W = W - W % scale
            H = H - H % scale
            hr = img.crop((0, 0, W, H))
            lr = hr.resize((W // scale, H // scale), Image.Resampling.BICUBIC)

        if self.transform:
            hr, lr = self.transform(hr), self.transform(lr)

        return lr, hr

    def __len__(self):
        return self.length
