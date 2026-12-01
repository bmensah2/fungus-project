"""The network and what it needs to run: building it, preparing an image, predicting, cleaning the mask."""
from __future__ import annotations

import cv2
import numpy as np

from fungus.ml.config import MIN_BLOB


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------------------------- pictures
def fit_size(shape, long_side: int):
    h, w = shape[:2]
    scale = long_side / float(max(h, w))
    return max(8, int(round(w * scale))), max(8, int(round(h * scale)))


def to_tensor_batch(images: list):
    import torch
    x = (np.stack(images).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


# ----------------------------------------------------------------------------------------------- the model
def build_model(arch: str, pretrained: bool = False, log=None):
    """A U-Net.  ``model.encoder`` / ``model.decoder`` exist in both so fine-tuning can freeze the encoder."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    class Up(nn.Module):
        def __init__(self, cin, cskip, cout):
            super().__init__()
            self.block = block(cin + cskip, cout)

        def forward(self, x, skip):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.block(torch.cat([x, skip], 1))

    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = (16, 32, 64, 128, 256)
            self.encoder = nn.ModuleList([block(3, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
            self.decoder = nn.ModuleList([Up(ch[4], ch[3], ch[3]), Up(ch[3], ch[2], ch[2]),
                                          Up(ch[2], ch[1], ch[1]), Up(ch[1], ch[0], ch[0])])
            self.head = nn.Conv2d(ch[0], 1, 1)

        def forward(self, x):
            feats = []
            for i, enc in enumerate(self.encoder):
                x = enc(x if i == 0 else F.max_pool2d(x, 2))
                feats.append(x)
            x = feats[-1]
            for up, skip in zip(self.decoder, reversed(feats[:-1])):
                x = up(x, skip)
            return self.head(x)

    class BasicBlock(nn.Module):
        """ResNet-18's block, with the same layer names as torchvision's (so the weights of both are interchangeable)."""
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
            self.downsample = None
            if stride != 1 or cin != cout:
                self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

        def forward(self, x):
            out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
            return self.relu(out + (x if self.downsample is None else self.downsample(x)))

    class ResNet18Body(nn.Module):
        """ResNet-18 without the classifier: the layers the U-Net uses, named like torchvision's resnet18."""
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, 2, 1)
            self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
            self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
            self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
            self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))

    class ResUNet(nn.Module):
        def __init__(self):
            super().__init__()
            net = None
            if pretrained:                                # only here torchvision is needed (it downloads the weights)
                try:
                    import torchvision
                    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
                except Exception as exc:                  # offline, the download is blocked, or no torchvision
                    if log:
                        log(f"The ImageNet weights could not be loaded ({exc}); the encoder starts from scratch.")
            if net is None:                               # a trained model brings its own weights: no torchvision needed
                net = ResNet18Body()
            self.encoder = nn.ModuleList([nn.Sequential(net.conv1, net.bn1, net.relu),
                                          nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3, net.layer4])
            self.decoder = nn.ModuleList([Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 64)])
            self.head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, 1, 1))

        def forward(self, x):
            size = x.shape[-2:]
            feats = []
            for enc in self.encoder:
                x = enc(x)
                feats.append(x)
            x = feats[-1]
            for up, skip in zip(self.decoder, reversed(feats[:-1])):
                x = up(x, skip)
            return self.head(F.interpolate(x, size=size, mode="bilinear", align_corners=False))

    if arch == "unet_small":
        return SmallUNet()
    if arch == "unet_resnet18":
        return ResUNet()
    raise ValueError(f"Unknown model: {arch}")


def device_name(prefer: str | None = None) -> str:
    try:
        import torch
        return prefer or ("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        return "cpu"


def infer_prob(model, rgb: np.ndarray, device: str, long_side: int | None = None) -> np.ndarray:
    """Colony probability (float32, the picture's own size).  The picture is shrunk to ``long_side`` first, padded
    to a multiple of 32, and the answer is scaled back."""
    import torch
    h, w = rgb.shape[:2]
    work = rgb
    if long_side:
        work = cv2.resize(rgb, fit_size(rgb.shape, long_side), interpolation=cv2.INTER_AREA)
    wh, ww = work.shape[:2]
    ph, pw = (-wh) % 32, (-ww) % 32
    if ph or pw:
        work = cv2.copyMakeBorder(work, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    model.eval()
    with torch.no_grad():
        logits = model(to_tensor_batch([work]).to(device))
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    prob = prob[:wh, :ww]
    if (wh, ww) != (h, w):
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob.astype(np.float32)


def postprocess(mask: np.ndarray, mode: str = "largest", min_area: int = MIN_BLOB) -> np.ndarray:
    """0/255 mask -> 0/255 mask with the stray blobs removed and the holes filled."""
    out = (mask > 0).astype(np.uint8)
    if mode == "none" or not out.any():
        return out * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if mode == "largest":
        keep = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    else:
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    out = np.isin(labels, keep).astype(np.uint8)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled * 255
