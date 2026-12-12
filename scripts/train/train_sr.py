"""Training Super-Resolution x4 untuk crop plat TNKB (IndoPlate-SR).

Jalankan dari root repo:
    python scripts/train/train_sr.py --data data/processed_sr --epochs 50

Asumsi struktur data (sesuaikan kalau punya Gerizt berbeda):
    data/processed_sr/train/lr/<nama>.png   data/processed_sr/train/hr/<nama>.png
    data/processed_sr/val/lr/<nama>.png     data/processed_sr/val/hr/<nama>.png
Nama file LR dan HR harus sama, ukuran HR = ukuran LR x scale.

Gambar dibaca dengan cv2 (BGR) dan dilatih langsung dalam BGR, sesuai
Interface Contract (uint8 BGR). Jadi saat inference tidak perlu konversi warna.
Output: models/sr/best_sr_x4.pt dan models/sr/best_sr_x4.onnx
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, Dataset


def to_tensor(img):
    """uint8 HWC BGR -> float32 CHW [0, 1]."""
    return torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0


def to_uint8(t):
    """float CHW [0, 1] -> uint8 HWC."""
    return (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


class PlateSRDataset(Dataset):
    def __init__(self, root, split, scale, patch, train):
        self.lr_dir = Path(root) / split / "lr"
        self.hr_dir = Path(root) / split / "hr"
        self.files = sorted(
            p.name for p in self.lr_dir.iterdir() if (self.hr_dir / p.name).exists()
        )
        assert self.files, f"Tidak ada pasangan LR/HR di {Path(root) / split}"
        self.scale, self.patch, self.train = scale, patch, train

    def __len__(self):
        return len(self.files)

    def _crop(self, lr, hr):
        p, s = self.patch, self.scale
        pad_h, pad_w = max(0, p - lr.shape[0]), max(0, p - lr.shape[1])
        if pad_h or pad_w:
            lr = cv2.copyMakeBorder(lr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            hr = cv2.copyMakeBorder(hr, 0, pad_h * s, 0, pad_w * s, cv2.BORDER_REFLECT)
        y = random.randint(0, lr.shape[0] - p)
        x = random.randint(0, lr.shape[1] - p)
        return lr[y:y + p, x:x + p], hr[y * s:(y + p) * s, x * s:(x + p) * s]

    def __getitem__(self, i):
        name = self.files[i]
        lr = cv2.imread(str(self.lr_dir / name))
        hr = cv2.imread(str(self.hr_dir / name))
        s = self.scale
        assert hr.shape[0] == lr.shape[0] * s and hr.shape[1] == lr.shape[1] * s, (
            f"Ukuran tidak cocok untuk {name}: LR {lr.shape}, HR {hr.shape}"
        )
        # Sengaja TANPA flip/rotasi: karakter plat tidak boleh tercermin.
        if self.train:
            lr, hr = self._crop(lr, hr)
        return to_tensor(lr), to_tensor(hr)


class SmallSR(nn.Module):
    """SR ringan: bicubic + koreksi residual (PixelShuffle). Cocok untuk real-time."""

    def __init__(self, scale=4, ch=64):
        super().__init__()
        self.scale = scale
        self.body = nn.Sequential(
            nn.Conv2d(3, ch, 5, padding=2), nn.PReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.PReLU(),
            nn.Conv2d(ch, ch // 2, 3, padding=1), nn.PReLU(),
            nn.Conv2d(ch // 2, 3 * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + self.body(x)


def grad_loss(a, b):
    """Loss tepi: menjaga garis/struktur goresan karakter tetap tajam."""
    dx = lambda t: t[..., :, 1:] - t[..., :, :-1]
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    return F.l1_loss(dx(a), dx(b)) + F.l1_loss(dy(a), dy(b))


@torch.no_grad()
def evaluate(model, loader, device, scale):
    model.eval()
    m = {"psnr_sr": [], "ssim_sr": [], "psnr_bicubic": [], "ssim_bicubic": []}
    for lr, hr in loader:
        lr = lr.to(device)
        sr = model(lr).cpu()
        bic = F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False).cpu()
        hr_img = to_uint8(hr[0])
        for key, pred in (("sr", sr), ("bicubic", bic)):
            p_img = to_uint8(pred[0])
            m[f"psnr_{key}"].append(cv2.PSNR(p_img, hr_img))
            m[f"ssim_{key}"].append(structural_similarity(p_img, hr_img, channel_axis=2))
    return {k: float(np.mean(v)) for k, v in m.items()}


def export_onnx(model, path):
    model.eval().cpu()
    dummy = torch.rand(1, 3, 32, 96)
    torch.onnx.export(
        model, dummy, str(path),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "n", 2: "h", 3: "w"}, "output": {0: "n", 2: "H", 3: "W"}},
        opset_version=17, external_data=False, external_data=False,
    )
    print(f"ONNX tersimpan: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_sr")
    ap.add_argument("--out", default="models/sr")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--patch", type=int, default=24, help="ukuran patch LR")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=64, help="lebar model")
    ap.add_argument("--ch", type=int, default=64, help="lebar model")
    ap.add_argument("--edge_w", type=float, default=0.1, help="bobot loss tepi")
    args = ap.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_ds = PlateSRDataset(args.data, "train", args.scale, args.patch, train=True)
    val_ds = PlateSRDataset(args.data, "val", args.scale, args.patch, train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=1)

    model = SmallSR(args.scale, args.ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for lr, hr in train_dl:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr)
            loss = F.l1_loss(sr, hr) + args.edge_w * grad_loss(sr, hr)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()

        metrics = evaluate(model, val_dl, device, args.scale)
        print(
            f"Epoch {epoch:03d} | loss {total / len(train_dl):.4f} | "
            f"PSNR SR {metrics['psnr_sr']:.2f} (bicubic {metrics['psnr_bicubic']:.2f}) | "
            f"SSIM SR {metrics['ssim_sr']:.4f} (bicubic {metrics['ssim_bicubic']:.4f})"
        )
        if metrics["psnr_sr"] > best_psnr:
            best_psnr = metrics["psnr_sr"]
            torch.save(model.state_dict(), out_dir / f"best_sr_x{args.scale}.pt")

    model.load_state_dict(torch.load(out_dir / f"best_sr_x{args.scale}.pt", map_location="cpu"))
    export_onnx(model, out_dir / f"best_sr_x{args.scale}.onnx")


if __name__ == "__main__":
    main()