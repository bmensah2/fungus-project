"""The settings of a model (architecture, image size, post-processing) - saved inside every model file."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


ARCHS = {
    "unet_resnet18": "U-Net, ResNet-18 encoder (ImageNet start)",
    "unet_small": "U-Net, small (trained from scratch)",
}
POST_MODES = {"largest": "Keep the largest blob (one colony)", "all": "Keep every blob above the minimum size",
              "none": "No clean-up"}
FINE_TUNE_MODES = {"decoder": "Decoder only (the encoder stays frozen)", "all": "Entire network"}
MIN_BLOB = 300                                           # px (working size) - smaller blobs are noise in "all" mode


# ----------------------------------------------------------------------------------------------- settings
@dataclass
class TrainConfig:
    # data
    only_checked: bool = True
    group_size: int = 2                 # pictures of one colony stay together in one set (no leakage)
    val_frac: float = 0.2
    test_frac: float = 0.2
    seed: int = 42
    # preprocessing / augmentation
    long_side: int = 768                # the picture is shrunk so that its long side is this many pixels
    patch: int = 384                    # random square crops of this size are used for training
    patches_per_image: int = 4          # crops per picture per epoch
    aug_flip: bool = True
    aug_rotate: bool = True
    aug_scale: bool = True
    aug_color: bool = True
    aug_noise: bool = True
    # model
    arch: str = "unet_resnet18"
    pretrained: bool = True
    epochs: int = 60
    batch: int = 4
    workers: int = 0                    # threads that prepare the next batches while the GPU trains (0 = automatic)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15                  # stop when the validation Dice has not improved for this many epochs
    # prediction
    threshold: float = 0.5
    postprocess: str = "largest"
    # fine-tuning (set by the program when a run is started from an older one)
    init_from: str = ""
    fine_tune: str = ""

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in names})
