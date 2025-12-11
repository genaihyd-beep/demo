import torch
import torch.nn as nn
from torch.nn import functional as F
from swinir_arch import SwinIR



# Tiny version of SwinIR x4 (works on MPS, good for OCR)
class SwinIR(nn.Module):
    def __init__(self, upscale=4):
        super().__init__()
        self.upscale = upscale

        # Very lightweight Swin-like blocks for OCR enhancement
        self.conv1 = nn.Conv2d(3, 60, 3, 1, 1)
        self.conv2 = nn.Conv2d(60, 60, 3, 1, 1)
        self.conv3 = nn.Conv2d(60, 3 * upscale * upscale, 3, 1, 1)

        self.pixel_shuffle = nn.PixelShuffle(upscale)

    def forward(self, x):
        fea = F.relu(self.conv1(x))
        fea = F.relu(self.conv2(fea))
        fea = self.conv3(fea)
        fea = self.pixel_shuffle(fea)
        return fea
    

