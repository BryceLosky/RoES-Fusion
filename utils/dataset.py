import glob
import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PairedDataset(Dataset):
    def __init__(self, ir_root_dir, vis_root_dir, img_size=(64, 64), transform=None):
        self.ir_root_dir = ir_root_dir
        self.vis_root_dir = vis_root_dir
        self.img_size = img_size

        ir_files = sorted(glob.glob(os.path.join(ir_root_dir, "*")))
        vis_files = sorted(glob.glob(os.path.join(vis_root_dir, "*")))
        ir_basenames = {os.path.basename(path): path for path in ir_files}
        vis_basenames = {os.path.basename(path): path for path in vis_files}

        self.paired_basenames = sorted(set(ir_basenames) & set(vis_basenames))
        if not self.paired_basenames:
            raise ValueError(
                f"No paired images were found between '{ir_root_dir}' and '{vis_root_dir}'."
            )

        self.ir_image_paths = [ir_basenames[name] for name in self.paired_basenames]
        self.vis_image_paths = [vis_basenames[name] for name in self.paired_basenames]
        self.transform = transform or transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paired_basenames)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = int(idx.item())

        ir_img_path = self.ir_image_paths[idx]
        vis_img_path = self.vis_image_paths[idx]

        ir_image = Image.open(ir_img_path).convert("L")
        vis_image = Image.open(vis_img_path).convert("RGB")
        vis_ycbcr = vis_image.convert("YCbCr")
        vis_y, vis_cb, vis_cr = vis_ycbcr.split()

        ir_image = self.transform(ir_image)
        vis_y = self.transform(vis_y)
        vis_cb = self.transform(vis_cb)
        vis_cr = self.transform(vis_cr)

        return {
            "ir": ir_image,
            "vis_y": vis_y,
            "vis_cb": vis_cb,
            "vis_cr": vis_cr,
            "ir_path": ir_img_path,
            "vis_path": vis_img_path,
        }
