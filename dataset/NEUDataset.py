import os
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Normalize
from PIL import Image
import numpy as np
import cv2

class NEUDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        self.image_dir = os.path.join(root_dir, f'Image_{split}')
        self.depth_dir = os.path.join(root_dir, f'Depth_{split}')
        self.gt_dir = os.path.join(root_dir, f'GT_{split}') if split == 'train' else None

        self.image_files = sorted([f for f in os.listdir(self.image_dir) if f.endswith('.bmp')])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        depth_path = os.path.join(self.depth_dir, img_name.replace('.bmp', '.tiff'))

        image = Image.open(img_path).convert('RGB')
        depth = Image.open(depth_path).convert('L')

        # Combine RGB and Depth
        image_np = np.array(image)
        depth_np = np.array(depth)

        # Normalize depth to 0-255 and add as 4th channel
        if depth_np.max() > 0:
            depth_np = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min()) * 255.0
        depth_np = depth_np.astype(np.uint8)

        rgbd = np.concatenate([image_np, depth_np[..., np.newaxis]], axis=2)

        sample = {'image': rgbd, 'name': img_name, 'original_size': image.size}

        if self.gt_dir:
            gt_path = os.path.join(self.gt_dir, img_name.replace('.bmp', '.png'))
            gt = Image.open(gt_path).convert('L')
            sample['gt'] = np.array(gt)

        if self.transform:
            sample = self.transform(sample)

        return sample

class ResizeAndPad:
    def __init__(self, output_size):
        self.output_size = output_size
        self.transform = Normalize(mean=[0.485, 0.456, 0.406, 0.5], std=[0.229, 0.224, 0.225, 0.229])

    def __call__(self, sample):
        image, gt = sample['image'], sample.get('gt')

        # Separate RGB and Depth
        rgb = image[:, :, :3]
        depth = image[:, :, 3]

        # Resize using cv2
        rgb_resized = cv2.resize(rgb, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)
        depth_resized = cv2.resize(depth, (self.output_size, self.output_size), interpolation=cv2.INTER_NEAREST)

        # Combine back
        image_resized = np.concatenate([rgb_resized, depth_resized[..., np.newaxis]], axis=2)

        # To tensor and normalize
        img_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float()
        img_tensor = self.transform(img_tensor / 255.0)

        sample['image'] = img_tensor

        if gt is not None:
            gt_resized = cv2.resize(gt, (self.output_size, self.output_size), interpolation=cv2.INTER_NEAREST)
            gt_tensor = torch.from_numpy(gt_resized).unsqueeze(0).float()
            sample['gt'] = gt_tensor / 255.0 # GT is 0 or 255

        return sample