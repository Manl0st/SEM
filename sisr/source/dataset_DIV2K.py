import os
from random import randint

import torch.utils.data as data
from PIL import Image


class DIV2KSuperResolutionDataset(data.Dataset):
    def __init__(
        self,
        path,
        train=True,
        patch_size=96,
        scale=2,
        transform=None,
        augmentation=None,
    ):
        self.path = os.path.join(path, "train" if train else "valid")
        self.train = train
        self.patch_size = patch_size
        self.scale = scale
        self.transform = transform
        self.augmentation = augmentation

        self.files = sorted(os.listdir(self.path))
        self.length = len(self.files)

    def _get_hr_crop(self, image):
        w, h = image.size
        scale = self.scale

        if self.patch_size is None:
            w = w - w % scale
            h = h - h % scale
            return image.crop((0, 0, w, h))

        if self.patch_size > w or self.patch_size > h:
            raise ValueError("patch_size must not exceed image dimensions")

        if self.train:
            left = randint(0, w - self.patch_size)
            top = randint(0, h - self.patch_size)
        else:
            left = max(0, (w - self.patch_size) // 2)
            top = max(0, (h - self.patch_size) // 2)

        right = left + self.patch_size
        bottom = top + self.patch_size
        return image.crop((left, top, right, bottom))

    def __getitem__(self, index):
        path_file = os.path.join(self.path, self.files[index])
        image = Image.open(path_file).convert("RGB")

        hr = self._get_hr_crop(image)

        if self.train:
            if self.augmentation:
                hr = self.augmentation(hr)

        hr_w, hr_h = hr.size
        lr = hr.resize((hr_w // self.scale, hr_h // self.scale), Image.Resampling.BICUBIC)

        if self.transform:
            hr, lr = self.transform(hr), self.transform(lr)

        return lr, hr

    def __len__(self):
        return self.length


SRDataset = DIV2KSuperResolutionDataset
