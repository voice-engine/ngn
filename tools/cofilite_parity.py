#!/usr/bin/env python3
"""CoFi-Lite C 流式实现 vs torch 离线模型 逐样本对拍（两个变体各跑一遍）。

torch 参考侧把 stft 第 0 帧谱替换为零历史版本（与 C 流式起始状态一致），
其余帧 torch.stft(center=True) 的滑窗与 C 因果窗逐帧对齐；两端各跳过 512
样本（WOLA 边界归一化差异，同 test_gtcrn 口径）。

用法: coofilite_parity.py <16k.wav> [variant 0|1|2] [--bin PATH/test_cofilite]
      variant 2 = 两个都测（默认）
判定: 内部区间 max|Δ| < 1e-3（PCM16 量化底 ~3e-5，留 30× 余量）
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NS_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

WIN = torch.hann_window(512).pow(0.5)


def torch_official(x):
    sys.path.insert(0, os.path.join(NS_ROOT, "CoFi-Lite"))
    from model.cofilite import CoFiLite
    m = CoFiLite().eval()
    ck = torch.load(os.path.join(NS_ROOT, "CoFi-Lite/checkpoint/model_on_dns3.tar"),
                    map_location="cpu")
    m.load_state_dict(ck["model"])
    with torch.no_grad():
        spec = torch.stft(x, 512, 256, 512, window=WIN, return_complex=True)
        # 第 0 帧 → 零历史（C 流式起始）
        z0 = torch.cat([torch.zeros(256), x[0, :256]]) * WIN
        spec[:, :, 0] = torch.fft.rfft(z0)

        class Feeder(torch.nn.Module):
            def __init__(s, spec):
                super().__init__()
                s.spec = spec

            def forward(s, wav):
                return torch.view_as_real(s.spec).permute(0, 3, 2, 1)  # -> (B,2,T,F)
        m.stft_encoder = Feeder(spec)
        y = m(torch.zeros_like(x))  # 波形入参被 Feeder 短路；仅取 n_samples
    sys.path.pop(0)
    return y[0].numpy()


def torch_replica(x):
    sys.path.insert(0, os.path.join(NS_ROOT, "cofi-lite-x"))
    from cofi_lite import CoFiLite
    m = CoFiLite().eval()
    ck = torch.load(os.path.join(NS_ROOT, "cofi-lite-x/checkpoints/cofi_lite_vb_100ep.pt"),
                    map_location="cpu")
    sd = {k[4:] if k.startswith("net.") else k: v for k, v in ck["sd"].items()}
    m.load_state_dict(sd)
    with torch.no_grad():
        spec = torch.stft(x, 512, 256, 512, window=WIN, return_complex=True)
        z0 = torch.cat([torch.zeros(256), x[0, :256]]) * WIN
        spec[:, :, 0] = torch.fft.rfft(z0)
        enh = m.enhance_spec(spec)
        y = torch.istft(enh, 512, 256, 512, window=WIN)
    sys.path.pop(0)
    return y[0].numpy()


def c_run(bin_path, variant, wav_path):
    out = tempfile.mktemp(suffix=".wav")
    subprocess.run([bin_path, str(variant), wav_path, out], check=True,
                   stdout=subprocess.DEVNULL)
    y, _ = sf.read(out, dtype="float32")
    os.unlink(out)
    return y


def compare(name, yt, yc, skip=512):
    n = min(len(yt), len(yc))
    a, b = yt[skip:n - skip], yc[skip:n - skip]
    d = np.abs(a - b)
    corr = float(np.corrcoef(a, b)[0, 1])
    ok = d.max() < 1e-3
    print(f"  {name}: n {n}  max|Δ| {d.max():.2e}  rms|Δ| {np.sqrt((d**2).mean()):.2e}"
          f"  corr {corr:.6f}  {'通过' if ok else '<-- 未过'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("variant", nargs="?", default="2")
    ap.add_argument("--bin", default=os.path.join(HERE, "..", "algo", "test_cofilite"))
    a = ap.parse_args()

    x, sr = sf.read(a.wav, dtype="float32")
    assert sr == 16000, sr
    xt = torch.from_numpy(x).unsqueeze(0)
    vs = [0, 1] if a.variant == "2" else [int(a.variant)]
    allok = True
    for v in vs:
        nm = "official" if v == 0 else "replica"
        yt = torch_official(xt) if v == 0 else torch_replica(xt)
        yc = c_run(a.bin, v, a.wav)
        allok &= compare(nm, yt, yc)
    print("PARITY", "通过" if allok else "未过")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
