"""Our own brain tumour segmenter: a 2.5D U-Net for one skull-stripped FLAIR series (docs/MRI_MODEL_PLAN.md).

The network sees three neighbouring slices and outlines the tumour on the middle one. Slices keep their own
thickness, so a 5 mm clinical scan is not stretched to 1 mm; training averages thin slices to teach it that.
Arrays are (z, y, x) in the layout of cxr.volume.Series: feet to head, front to back, patient's right to left.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

# --- data -------------------------------------------------------------------------------------------------------------

def read_nifti(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """(volume, spacing), both (z, y, x), turned as cxr.volume.load turns an uploaded NIfTI."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    vol = np.asarray(img.dataobj).squeeze().transpose(2, 1, 0)[:, ::-1, ::-1]
    return np.ascontiguousarray(vol), tuple(float(s) for s in img.header.get_zooms()[2::-1])


def same_grid(a: Path, b: Path) -> bool:
    a, b = nib.load(str(a)), nib.load(str(b))
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-2)


def manual_mask(folder: Path, cfg: dict) -> Path | None:
    """The patient's hand-corrected mask that lies on the FLAIR grid, if any."""
    flair = folder / cfg["data"]["flair"][0]
    return next((folder / n for n in cfg["data"]["manual_masks"]
                 if (folder / n).is_file() and same_grid(folder / n, flair)), None)


def read_flair(folder: Path, cfg: dict) -> np.ndarray:
    """The FLAIR scan with every voxel that at least one of the two skull-stripped versions kept."""
    return np.maximum.reduce([read_nifti(folder / name)[0] for name in cfg["data"]["flair"]])


def load_case(folder: Path, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(normalised FLAIR float16, whole tumour bool), cut to the brain. Hand-corrected mask when there is one."""
    flair = read_flair(folder, cfg)
    mask, _ = read_nifti(manual_mask(folder, cfg) or folder / cfg["data"]["auto_mask"])
    box = brain_box(flair)
    # Any label is tumour (some hand-corrected masks use one label, 3, for all of it), but only where the scan shows it
    return normalise(flair[box], cfg).astype(np.float16), (mask[box] > 0) & (flair[box] > 0)


def brain_box(vol: np.ndarray) -> tuple[slice, slice, slice]:
    """The box around the non-zero voxels (skull-stripped: the brain); the whole volume when all are zero."""
    if not (vol > 0).any():
        return (slice(None),) * 3
    return ndimage.find_objects((vol > 0).astype(np.uint8))[0]


def normalise(vol: np.ndarray, cfg: dict) -> np.ndarray:
    """Clip and z-score the brain voxels. The background gets the brain's low end, so its edge is no bright rim."""
    brain = vol > 0
    if not brain.any():
        return np.zeros(vol.shape, np.float32)
    lo, hi = np.percentile(vol[brain], cfg["input"]["clip_percentiles"])
    v = np.clip(vol, lo, hi).astype(np.float32)
    return (v - v[brain].mean()) / max(float(v[brain].std()), 1e-6)


def thicken(vol: np.ndarray, thickness: int) -> np.ndarray:
    """Every `thickness` slices averaged into one, as a thick-slice scan would show them."""
    n = vol.shape[0] // thickness * thickness
    return vol[:n].astype(np.float32).reshape(-1, thickness, *vol.shape[1:]).mean(1)


def fit_size(img: np.ndarray, size: int) -> np.ndarray:
    """The last two axes cut or padded around the centre to size x size (padding: the image's lowest value)."""
    for axis in (-2, -1):
        n = img.shape[axis]
        if n > size:
            img = np.take(img, range((n - size) // 2, (n - size) // 2 + size), axis=axis)
        elif n < size:
            pad = [(0, 0)] * img.ndim
            pad[axis] = ((size - n) // 2, size - n - (size - n) // 2)
            img = np.pad(img, pad, constant_values=img.min())
    return img


class SliceDataset(torch.utils.data.Dataset):
    """Random training slices: (3 neighbouring slabs, tumour mask of the middle one), of a random thickness."""

    def __init__(self, cases: list[tuple[np.ndarray, np.ndarray]], cfg: dict, length: int):
        self.cases, self.cfg, self.length = cases, cfg, length
        self.tumour_slices = [np.flatnonzero(m.any((1, 2))) for _, m in cases]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng, tr = np.random.default_rng(torch.randint(2**62, (1,)).item()), self.cfg["train"]
        k = rng.integers(len(self.cases))
        vol, mask = self.cases[k]
        n, with_tumour = len(vol), self.tumour_slices[k]
        z = rng.choice(with_tumour) if len(with_tumour) and rng.random() < tr["tumour_fraction"] else rng.integers(n)
        t = int(rng.integers(1, tr["max_thickness_mm"] + 1))

        def slab(a: np.ndarray, start: int) -> np.ndarray:
            start = int(np.clip(start, 0, max(n - t, 0)))
            return a[start:start + t].astype(np.float32).mean(0)

        x = np.stack([slab(vol, z - t // 2 + step * t) for step in (-1, 0, 1)])
        y = slab(mask, z - t // 2) >= 0.5
        size = self.cfg["input"]["size"]
        return torch.from_numpy(fit_size(x, size)), torch.from_numpy(fit_size(y, size).astype(np.float32))


def augment(x: torch.Tensor, y: torch.Tensor, tr: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Random turn, scale, left-right flip, grey gain and shift, noise: whole batches, on the GPU."""
    b, dev = len(x), x.device
    angle = (torch.rand(b, device=dev) * 2 - 1) * np.deg2rad(tr["rotate_deg"])
    scale = tr["scale"][0] + torch.rand(b, device=dev) * (tr["scale"][1] - tr["scale"][0])
    flip = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    cos, sin, zero = torch.cos(angle) / scale, torch.sin(angle) / scale, torch.zeros(b, device=dev)
    theta = torch.stack([torch.stack([cos * flip, -sin, zero], 1), torch.stack([sin * flip, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    low = x.amin((1, 2, 3), keepdim=True)  # grid_sample pads with 0: move the background there and back
    x = F.grid_sample(x - low, grid, align_corners=False) + low
    y = F.grid_sample(y[:, None], grid, align_corners=False)[:, 0]
    gain, shift = (1 + (torch.rand(2, b, 1, 1, 1, device=dev) * 2 - 1) * tr["contrast"]).unbind(0)
    return x * gain + (shift - 1) + torch.randn_like(x) * tr["noise"], (y >= 0.5).float()


# --- model ------------------------------------------------------------------------------------------------------------

class UNet(nn.Module):
    """A torchvision ResNet as the encoder, a plain convolutional decoder with skip connections."""

    def __init__(self, cfg: dict, pretrained: bool = False):
        super().__init__()
        import torchvision

        net = getattr(torchvision.models, cfg["model"]["encoder"])(weights="DEFAULT" if pretrained else None)
        self.stages = nn.ModuleList([nn.Sequential(net.conv1, net.bn1, net.relu), nn.Sequential(net.maxpool, net.layer1),
                                     net.layer2, net.layer3, net.layer4])
        skips = [net.layer3[-1].conv2.out_channels, net.layer2[-1].conv2.out_channels,
                 net.layer1[-1].conv2.out_channels, net.conv1.out_channels, 0]
        c_in, blocks = net.layer4[-1].conv2.out_channels, []
        for skip, c in zip(skips, cfg["model"]["decoder_channels"], strict=True):
            blocks.append(nn.Sequential(nn.Conv2d(c_in + skip, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                                        nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()))
            c_in = c
        self.blocks, self.head = nn.ModuleList(blocks), nn.Conv2d(c_in, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(b, 3, h, w) -> logits (b, h, w); h and w must be multiples of 32."""
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        skips.pop()
        for block in self.blocks:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, skips.pop()], 1) if skips else x)
        return self.head(x)[:, 0]


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy (steady gradients) + soft Dice over the batch (tumour is a few percent of the pixels)."""
    p = torch.sigmoid(logits.float())
    dice = (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits.float(), y) + 1 - dice


# --- use --------------------------------------------------------------------------------------------------------------

@torch.inference_mode()
def predict(model: nn.Module, vol: np.ndarray, spacing: tuple[float, float, float], cfg: dict,
            normalised: bool = False, batch: int = 32) -> np.ndarray:
    """Tumour probability for every voxel of a skull-stripped FLAIR volume, on its own (z, y, x) grid."""
    size, out = cfg["input"]["size"], np.zeros(vol.shape, np.float32)
    box = (slice(None),) * 3 if normalised else brain_box(vol)
    v = vol[box].astype(np.float32) if normalised else normalise(vol[box], cfg)
    device, shape = next(model.parameters()).device, v.shape[1:]
    planes = torch.from_numpy(v)[:, None]
    small = [max(1, round(n * s / cfg["input"]["spacing_mm"])) for n, s in zip(shape, spacing[1:], strict=True)]
    if small != list(shape):
        planes = F.interpolate(planes, small, mode="bilinear", antialias=True, align_corners=False)
    planes = planes[:, 0].numpy()
    padded = np.concatenate([planes[:1], planes, planes[-1:]])  # the end slices are their own neighbours
    probs = []
    for i in range(0, len(planes), batch):
        x = np.stack([fit_size(padded[z:z + 3], size) for z in range(i, min(i + batch, len(planes)))])
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(torch.from_numpy(x).to(device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    p = np.concatenate(probs)
    # Back from the size x size frame: undo the centre cut or padding, then the resampling
    back = np.zeros((len(p), *small), np.float32)
    src, dst = [], []
    for n in small:
        k = min(n, size)
        src.append(slice((size - n) // 2, (size - n) // 2 + n) if n <= size else slice(0, size))
        dst.append(slice(0, n) if n <= size else slice((n - size) // 2, (n - size) // 2 + k))
    back[:, dst[0], dst[1]] = p[:, src[0], src[1]]
    if small != list(shape):
        back = F.interpolate(torch.from_numpy(back)[:, None], shape, mode="bilinear", align_corners=False)[:, 0].numpy()
    out[box] = back
    return out


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two masks, 0 to 1; two empty masks agree (1)."""
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2 * int((a & b).sum()) / total
