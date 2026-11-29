#!/usr/bin/env python3
"""官方/复刻 CoFi-Lite torch 逐级中间量 vs C dump（VA_COFILITE_DUMP）对拍。
用法: coofilite_stage_debug.py <wav> <dump_dir> [variant] [帧数]
帧 0 因 stft 边界（torch reflect vs C 零历史）不含参考，跳过。
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

NS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WIN = torch.hann_window(512).pow(0.5)


def stages_official(m, x):
    spec = torch.stft(x, 512, 256, 512, window=WIN, return_complex=True)
    z0 = torch.cat([torch.zeros(256), x[0, :256]]) * WIN
    spec[:, :, 0] = torch.fft.rfft(z0)
    X = torch.view_as_real(spec).permute(0, 3, 2, 1)          # (B,2,T,F)
    st = {}
    X_amp = torch.sqrt(X[:, 0].pow(2) + X[:, 1].pow(2) + 1e-12).unsqueeze(1)
    x_erb = torch.log10(m.ERB.erb(X_amp))
    st["erb129"] = x_erb
    sfe3 = m.sfe(x_erb)
    x3 = torch.cat([torch.log10(X_amp), X.div(X_amp.pow(0.7))], dim=1)
    st["sfe9"] = m.sfe(x3[..., :65])
    en1 = m.en_erb1(sfe3)
    st["en0"] = en1
    en2 = m.en_erb2(en1)
    st["en1"] = en2
    en3 = m.en_erb3(en2)
    st["en2"] = en3
    ef = m.en_lfb1(st["sfe9"])
    st["fen"] = ef
    i1 = m.inter_rnn1(en3)
    st["ir1c"] = i1
    i2 = m.inter_rnn2(ef)
    st["ir1f"] = i2
    c1, c2 = m.spgrnn(i1, i2)
    st["cpf_c"] = c1
    st["cpf_f"] = c2
    i3 = m.inter_rnn3(c1)
    st["ir2c"] = i3
    i4 = m.inter_rnn4(c2)
    st["ir2f"] = i4
    st["d0"] = m.de_erb3(i3 + en3)
    st["d1"] = m.de_erb2(st["d0"] + en2)
    st["m129"] = torch.sigmoid(m.de_erb1(st["d1"] + en1))
    st["mf65"] = torch.sigmoid(m.de_lfb1(i4 + ef))
    return st


def stages_replica(m, x):
    spec = torch.stft(x, 512, 256, 512, window=WIN, return_complex=True)
    z0 = torch.cat([torch.zeros(256), x[0, :256]]) * WIN
    spec[:, :, 0] = torch.fft.rfft(z0)
    mag = spec.abs().clamp(1e-12).permute(0, 2, 1)            # (B,T,F)
    ml = mag[..., :65]
    x_low = spec[..., :65, :]
    rl = x_low.real.permute(0, 2, 1) / ml.clamp(1e-8) ** 0.7
    il = x_low.imag.permute(0, 2, 1) / ml.clamp(1e-8) ** 0.7
    st = {}
    ic = m.sfe(m.erb.bm(torch.log10(mag).unsqueeze(1)))       # (B,3,T,129)
    st["erb129"] = torch.log10(mag).unsqueeze(1) if False else ic
    iff = m.sfe(torch.stack([torch.log10(ml), rl, il], dim=1))
    st["sfe9"] = iff
    ec0 = m.c_enc[0](ic); st["en0"] = ec0
    ec1 = m.c_enc[1](ec0); st["en1"] = ec1
    ec2 = m.c_enc[2](ec1); st["en2"] = ec2
    ef0 = m.f_enc(iff); st["fen"] = ef0
    ec = m.inter1_c(ec2); st["ir1c"] = ec
    ef = m.inter1_f(ef0); st["ir1f"] = ef
    ec, ef = m.cpf(ec, ef)
    st["cpf_c"] = ec; st["cpf_f"] = ef
    ec = m.inter2_c(ec); st["ir2c"] = ec
    ef = m.inter2_f(ef); st["ir2f"] = ef
    dc = m.c_dec[0](ec + ec2); st["d0"] = dc
    dc = m.c_dec[1](dc + ec1); st["d1"] = dc
    st["m129"] = torch.sigmoid(m.c_final(dc + ec0))
    st["mf65"] = torch.sigmoid(m.f_final(st["ir2f"] + ef0))
    return st


def main():
    wav, dump_dir = sys.argv[1], sys.argv[2]
    variant = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    nframes = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    x, sr = sf.read(wav, dtype="float32")
    xt = torch.from_numpy(x).unsqueeze(0)
    torch.set_grad_enabled(False)
    if variant == 0:
        sys.path.insert(0, os.path.join(NS, "CoFi-Lite"))
        from model.cofilite import CoFiLite
        m = CoFiLite().eval()
        m.load_state_dict(torch.load(os.path.join(NS, "CoFi-Lite/checkpoint/model_on_dns3.tar"),
                                     map_location="cpu")["model"])
        st = stages_official(m, xt)
    else:
        sys.path.insert(0, os.path.join(NS, "cofi-lite-x"))
        from cofi_lite import CoFiLite
        m = CoFiLite().eval()
        ck = torch.load(os.path.join(NS, "cofi-lite-x/checkpoints/cofi_lite_vb_100ep.pt"),
                        map_location="cpu")
        m.load_state_dict({k[4:] if k.startswith("net.") else k: v for k, v in ck["sd"].items()})
        st = stages_replica(m, xt)
    worst = {}
    for name, ref in st.items():
        ref = ref.detach().numpy()[0]        # (C,T,F)
        for t in range(1, nframes):
            p = os.path.join(dump_dir, f"f{t:03d}_{name}.bin")
            if not os.path.exists(p):
                continue
            got = np.fromfile(p, np.float32)
            r = ref[:, t, :].ravel()
            if got.size != r.size:
                print(f"  f{t} {name}: 尺寸 {got.size} vs {r.size}")
                continue
            d = np.abs(got - r).max()
            rel = d / (np.abs(r).max() + 1e-12)
            flag = " <-- 发散" if rel > 1e-3 else ""
            if t == 1:
                print(f"  f{t} {name:8s} max|Δ| {d:.2e} rel {rel:.2e}{flag}")
            worst[name] = max(worst.get(name, 0), rel if t > 1 else 0)
    bad = [k for k, v in worst.items() if v > 1e-3]
    print("发散阶段:", bad if bad else "无（帧 1 起）")


if __name__ == "__main__":
    main()
