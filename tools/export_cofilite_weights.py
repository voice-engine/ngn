#!/usr/bin/env python3
"""从 CoFi-Lite checkpoint 导出 C 权重 → ngn/algo/cofilite_weights_{official,replica}.{c,h}。

一个实现兼容两个来源（结构差异在导出端归一，见 algo/cofilite.cpp 的 meta 表）：
  变体 1（official，前缀 cwo_）：官方仓库 CoFi-Lite/（DNS3 权重）
      - ERB 分带 64 线性 + 65 带（low_lim=2000）；特征 = log10(ERB(|X|))
      - InterRNN = 逐频率 bin GRU(C→C) + fc + LN + 残差
      - 末端块 = 完整 MB（pw→dw(ConvT)→pw→TRA）
  变体 2（replica，前缀 cwr_）：论文复刻 cofi-lite-x/（VB-Demand 100ep 权重）
      - ERB 分带 65 线性 + 64 带（f_low=65）；特征 = ERB(log10|X|)
      - InterRNN = 全带扁平 GRU(C·F'→h) + fc + LN + 残差
      - 末端块 = ZeroPad + ConvT + BN（无 pw/TRA）

导出时的等价变换（保持数学不变，简化 C 实现）：
- BatchNorm2d 推理态折叠进前层：W' = W·s, b' = s·b + β − s·μ, s = γ/√(σ²+ε)
- 编码 dw Conv2d 的时域核翻转（ConstantPad 因果窗 → C 侧 hist[t-2],hist[t-1],cur
  与核序 w[0..kt-1] 对齐）；解码 ConvTranspose2d 保持原生 tap（已因果对齐）
- pw 1×1 卷积转 (out,in) GEMV 布局；GRU 双偏置 b_ih/b_hh 分离（n 门门控语义），
  gate 顺序 torch 默认 [r, z, n]
- 末端 ConvT（in,1,kt,kf）折叠 BN 后保持 scatter 布局

用法: export_cofilite_weights.py [--official-ckpt TAR] [--replica-ckpt PT]
                                [--official-repo DIR] [--replica-repo DIR]
                                [--out-dir DIR] [--only official|replica]
默认指向本仓库相邻的 ../CoFi-Lite 与 ../cofi-lite-x（相对本文件 ../../）。
"""
import argparse
import os
import sys

import numpy as np
import torch

BN_EPS = 1e-5  # nn.BatchNorm2d 默认


def fold_bn(w, b, bn):
    """推理态 BN 沿 out 通道轴折叠（Conv2d (out,in,kh,kw) / ConvT (in,out,...) 见各调用点）。"""
    g = bn.weight.detach().numpy()
    beta = bn.bias.detach().numpy()
    mu = bn.running_mean.detach().numpy()
    rv = bn.running_var.detach().numpy()
    s = g / np.sqrt(rv + BN_EPS)
    sh = [1] * w.ndim
    sh[0] = -1
    return (w * s.reshape(sh)).astype(np.float32), (s * b + beta - s * mu).astype(np.float32)


class Exporter:
    def __init__(self, prefix):
        self.arrs = {}
        self.prefix = prefix

    def put(self, name, a):
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
        assert a.ndim >= 1
        self.arrs[name] = a

    def gru(self, g, base):
        """g: nn.GRU 实例；base: 完整数组基名（如 cwo_cpf_rnn1）。"""
        self.put(f"{base}_wih", g.weight_ih_l0.detach().numpy())
        self.put(f"{base}_whh", g.weight_hh_l0.detach().numpy())
        self.put(f"{base}_bih", g.bias_ih_l0.detach().numpy())
        self.put(f"{base}_bhh", g.bias_hh_l0.detach().numpy())

    # ConvBlock/MobileNetBlockv2（官方）：pwconv/dwconv 为 Sequential
    # MBBlock（复刻）：pconv1/dconv/pconv2 为 Sequential
    # 官方 ConvBlock 即使 (1,1) 核也插 ConstantPad2d(0)，故一律按类型定位子模块。
    @staticmethod
    def _conv1x1(seq):
        c = next(m for m in seq if isinstance(m, torch.nn.Conv2d))
        bn = next(m for m in seq if isinstance(m, torch.nn.BatchNorm2d))
        return c, bn

    def mb_block(self, blk, name, deconv, out_ch, dw_in_w):
        """导出一个 MB 块。dw_in_w：dwconv 的输入频率宽度（stride2 前一档）。"""
        p = self.prefix
        # --- pw1：Conv2d 1×1 + BN + AffinePReLU(宽度 = dw 输入宽) ---
        seq = getattr(blk, "pwconv1", None) or getattr(blk, "pconv1")
        conv, bn = self._conv1x1(seq)
        w, b = conv.weight.detach().numpy()[:, :, 0, 0], conv.bias.detach().numpy()
        w, b = fold_bn(w, b, bn)
        self.put(f"{p}{name}_pw1_w", w)
        self.put(f"{p}{name}_pw1_b", b)
        ap = next(m for m in seq if type(m).__name__ == "AffinePReLU")
        self.put(f"{p}{name}_pw1_aw", ap.affine_weight.detach().numpy())
        self.put(f"{p}{name}_pw1_ab", ap.affine_bias.detach().numpy())
        self.put(f"{p}{name}_pw1_sl", ap.slope_weight.detach().numpy())

        # --- dw：depthwise (kt,kf)，Conv2d（翻转时域）或 ConvTranspose2d（原生）---
        seq = getattr(blk, "dwconv", None) or getattr(blk, "dconv")
        conv = next(m for m in seq if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)))
        bn = next(m for m in seq if isinstance(m, torch.nn.BatchNorm2d))
        w = conv.weight.detach().numpy()           # (C,1,kt,kf)，groups=C
        b = conv.bias.detach().numpy()
        w, b = fold_bn(w, b, bn)                    # out 通道 = C（depthwise 逐组一一对应）
        if not deconv:                              # 时域翻转：w[j]·xpad[t+j] → hist 序
            w = w[:, :, ::-1, :]
        self.put(f"{p}{name}_dw_w", w)
        self.put(f"{p}{name}_dw_b", b)
        ap = next(m for m in seq if type(m).__name__ == "AffinePReLU")
        self.put(f"{p}{name}_dw_aw", ap.affine_weight.detach().numpy())
        self.put(f"{p}{name}_dw_ab", ap.affine_bias.detach().numpy())
        self.put(f"{p}{name}_dw_sl", ap.slope_weight.detach().numpy())

        # --- pw2：Conv2d 1×1 + BN（+ TRA）或复刻 pconv2（同构）---
        seq = getattr(blk, "pwconv2", None) or getattr(blk, "pconv2")
        if seq is not None:
            conv, bn = self._conv1x1(seq)
            w, b = conv.weight.detach().numpy()[:, :, 0, 0], conv.bias.detach().numpy()
            w, b = fold_bn(w, b, bn)
            self.put(f"{p}{name}_pw2_w", w)
            self.put(f"{p}{name}_pw2_b", b)
        tra = getattr(blk, "tra", None) or next(
            (m for m in seq[2:] if type(m).__name__ == "TRA"), None)
        if tra is not None:
            self.gru(tra.att_gru, f"{p}{name}_tra")
            self.put(f"{p}{name}_tra_fc_w", tra.att_fc.weight.detach().numpy())
            self.put(f"{p}{name}_tra_fc_b", tra.att_fc.bias.detach().numpy())
        return out_ch

    def final_convt(self, blk, name):
        """复刻 FinalBlock：ZeroPad + ConvT(in,1,kt,kf) + BN(1)。"""
        p = self.prefix
        seq = blk.block
        conv = seq[1]
        w, b = conv.weight.detach().numpy(), conv.bias.detach().numpy()   # (in,1,kt,kf)
        w, b = fold_bn(w, b, seq[2])                                      # out=1 通道
        self.put(f"{p}{name}_ct_w", w)
        self.put(f"{p}{name}_ct_b", b)

    def inter_official(self, m, name):
        """官方 InterRNN：逐频 GRU(C→C)+fc+LN+残差。"""
        p = self.prefix
        self.gru(m.inter_rnn, f"{p}{name}")
        self.put(f"{p}{name}_fc_w", m.inter_fc.weight.detach().numpy())
        self.put(f"{p}{name}_fc_b", m.inter_fc.bias.detach().numpy())
        self.put(f"{p}{name}_ln_w", m.inter_ln.weight.detach().numpy().ravel())
        self.put(f"{p}{name}_ln_b", m.inter_ln.bias.detach().numpy().ravel())
        return float(m.inter_ln.eps)

    def inter_replica(self, m, name):
        p = self.prefix
        self.gru(m.gru, f"{p}{name}")
        self.put(f"{p}{name}_fc_w", m.fc.weight.detach().numpy())
        self.put(f"{p}{name}_fc_b", m.fc.bias.detach().numpy())
        self.put(f"{p}{name}_ln_w", m.ln.weight.detach().numpy())
        self.put(f"{p}{name}_ln_b", m.ln.bias.detach().numpy())
        return float(m.ln.eps)

    def write(self, out_dir, stem, meta_lines, src):
        total = sum(a.size for a in self.arrs.values())
        h = os.path.join(out_dir, stem + ".h")
        c = os.path.join(out_dir, stem + ".c")
        with open(h, "w") as fh:
            fh.write(f"/* 由 tools/export_cofilite_weights.py 生成，勿手改。\n"
                     f" * 源: {src}  共 {total} 个 fp32 权重 */\n"
                     f"#ifndef {stem.upper()}_H\n#define {stem.upper()}_H\n\n")
            fh.write("/* 结构 meta（cofilite.cpp 数据驱动用） */\n")
            for ln in meta_lines:
                fh.write(ln + "\n")
            fh.write("\n")
            for name, a in self.arrs.items():
                fh.write(f"extern const float {name}[{a.size}];\n")
            fh.write(f"\n#endif\n")
        with open(c, "w") as fc:
            fc.write(f"/* 由 tools/export_cofilite_weights.py 生成，勿手改 */\n"
                     f'#include "{stem}.h"\n\n')
            for name, a in self.arrs.items():
                fc.write(f"const float {name}[{a.size}] = {{\n")
                flat = a.ravel()
                for i in range(0, flat.size, 10):
                    fc.write(" ".join("%.9g," % v for v in flat[i:i + 10]) + "\n")
                fc.write("};\n\n")
        np.savez(os.path.join(out_dir, stem + ".npz"), **self.arrs)
        print(f"[{stem}] {len(self.arrs)} arrays, {total} floats "
              f"({total * 4 / 1024:.0f} KB)")


def export_official(model, ckpt_path, out_dir):
    m = model
    ex = Exporter("cwo_")
    ex.put("cwo_erb_w", m.ERB.erb_fc.weight.detach().numpy())    # (65,193) 作用域 [64,257)
    ex.put("cwo_ierb_w", m.ERB.ierb_fc.weight.detach().numpy())  # (193,65)
    # 编码器（dw 输入宽 129/65/33；fen 65）
    ex.mb_block(m.en_erb1, "en0", False, 6, 129)
    ex.mb_block(m.en_erb2, "en1", False, 6, 65)
    ex.mb_block(m.en_erb3, "en2", False, 6, 33)
    ex.mb_block(m.en_lfb1, "fen", False, 6, 65)
    # InterRNN（逐频）
    e1 = ex.inter_official(m.inter_rnn1, "ir1c")
    e2 = ex.inter_official(m.inter_rnn2, "ir1f")
    e3 = ex.inter_official(m.inter_rnn3, "ir2c")
    e4 = ex.inter_official(m.inter_rnn4, "ir2f")
    # CPF
    ex.put("cwo_cpf_fc_in_w", m.spgrnn.fc.weight.detach().numpy())
    ex.put("cwo_cpf_fc_in_b", m.spgrnn.fc.bias.detach().numpy())
    ex.put("cwo_cpf_ln_w", m.spgrnn.ln.weight.detach().numpy())
    ex.put("cwo_cpf_ln_b", m.spgrnn.ln.bias.detach().numpy())
    ex.gru(m.spgrnn.rnn.rnn1, "cwo_cpf_g1")
    ex.gru(m.spgrnn.rnn.rnn2, "cwo_cpf_g2")
    ex.put("cwo_cpf_fc_out_w", m.spgrnn.fc_out.weight.detach().numpy())
    ex.put("cwo_cpf_fc_out_b", m.spgrnn.fc_out.bias.detach().numpy())
    ecpf = float(m.spgrnn.ln.eps)
    # 解码器 MB（deconv）
    ex.mb_block(m.de_erb3, "d0", True, 6, 17)
    ex.mb_block(m.de_erb2, "d1", True, 6, 33)
    ex.mb_block(m.de_erb1, "dfin", True, 1, 65)
    ex.mb_block(m.de_lfb1, "ffin", True, 1, 33)
    meta = [
        "#define CWO_VARIANT      1   /* 1=official(DNS3) 2=replica(VB) */",
        "#define CWO_F_ERB_LIN    64  /* ERB 线性直通 bin 数（官方 low_lim=2000） */",
        "#define CWO_F_ERB_BANDS  65",
        "#define CWO_ERB_THEN_LOG 1   /* 特征 = log10(ERB(|X|))；0 = ERB(log10|X|) */",
        "#define CWO_INTER_PERFREQ 1  /* InterRNN 逐频 GRU；0 = 全带扁平 */",
        "#define CWO_FINAL_MB     1   /* 末端块 = 完整 MB+TRA；0 = ConvT+BN */",
        f"#define CWO_LN_EPS_IR {e1!r}   /* 官方全部 LN eps=1e-8 */",
        f"#define CWO_LN_EPS_CPF {ecpf!r}",
        "/* ir1f/ir2c/ir2f eps 与 ir1c 相同（官方统一 1e-8） */",
    ]
    assert (e1, e2, e3, e4, ecpf) == (e1,) * 5, "官方 LN eps 应统一"
    ex.write(out_dir, "cofilite_weights_official", meta, os.path.basename(ckpt_path))


def export_replica(model, ckpt_path, out_dir):
    m = model
    ex = Exporter("cwr_")
    ex.put("cwr_erb_w", m.erb.erb_fc.weight.detach().numpy())    # (64,192) 作用域 [65,257)
    ex.put("cwr_ierb_w", m.erb.ierb_fc.weight.detach().numpy())
    ex.mb_block(m.c_enc[0], "en0", False, 6, 129)
    ex.mb_block(m.c_enc[1], "en1", False, 6, 65)
    ex.mb_block(m.c_enc[2], "en2", False, 6, 33)
    ex.mb_block(m.f_enc, "fen", False, 6, 65)
    e1 = ex.inter_replica(m.inter1_c, "ir1c")
    e2 = ex.inter_replica(m.inter1_f, "ir1f")
    e3 = ex.inter_replica(m.inter2_c, "ir2c")
    e4 = ex.inter_replica(m.inter2_f, "ir2f")
    ex.put("cwr_cpf_fc_in_w", m.cpf.fc_in.weight.detach().numpy())
    ex.put("cwr_cpf_fc_in_b", m.cpf.fc_in.bias.detach().numpy())
    ex.put("cwr_cpf_ln_w", m.cpf.ln.weight.detach().numpy())
    ex.put("cwr_cpf_ln_b", m.cpf.ln.bias.detach().numpy())
    ex.gru(m.cpf.grus[0], "cwr_cpf_g1")
    ex.gru(m.cpf.grus[1], "cwr_cpf_g2")
    ex.put("cwr_cpf_fc_out_w", m.cpf.fc_out.weight.detach().numpy())
    ex.put("cwr_cpf_fc_out_b", m.cpf.fc_out.bias.detach().numpy())
    ecpf = float(m.cpf.ln.eps)
    ex.mb_block(m.c_dec[0], "d0", True, 6, 17)
    ex.mb_block(m.c_dec[1], "d1", True, 6, 33)
    ex.final_convt(m.c_final, "dfin")
    ex.final_convt(m.f_final, "ffin")
    meta = [
        "#define CWR_VARIANT      2",
        "#define CWR_F_ERB_LIN    65  /* 复刻 f_low=65（论文口径 2031.25Hz） */",
        "#define CWR_F_ERB_BANDS  64",
        "#define CWR_ERB_THEN_LOG 0",
        "#define CWR_INTER_PERFREQ 0",
        "#define CWR_FINAL_MB     0",
        f"#define CWR_LN_EPS_IR {e1!r}   /* 复刻 LN eps=1e-5（torch 默认） */",
        f"#define CWR_LN_EPS_CPF {ecpf!r}",
    ]
    assert (e1, e2, e3, e4, ecpf) == (e1,) * 5, "复刻 LN eps 应统一"
    ex.write(out_dir, "cofilite_weights_replica", meta, os.path.basename(ckpt_path))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ns_root = os.path.normpath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-repo", default=os.path.join(ns_root, "CoFi-Lite"))
    ap.add_argument("--replica-repo", default=os.path.join(ns_root, "cofi-lite-x"))
    ap.add_argument("--official-ckpt",
                    default=os.path.join(ns_root, "CoFi-Lite/checkpoint/model_on_dns3.tar"))
    ap.add_argument("--replica-ckpt",
                    default=os.path.join(ns_root, "cofi-lite-x/checkpoints/cofi_lite_vb_100ep.pt"))
    ap.add_argument("--out-dir", default=os.path.join(here, "..", "algo"))
    ap.add_argument("--only", choices=["official", "replica"])
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    if not args.only or args.only == "official":
        sys.path.insert(0, args.official_repo)
        from model.cofilite import CoFiLite as Official
        m = Official().eval()
        ck = torch.load(args.official_ckpt, map_location="cpu")
        m.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
        export_official(m, args.official_ckpt, args.out_dir)
        sys.path.pop(0)
    if not args.only or args.only == "replica":
        sys.path.insert(0, args.replica_repo)
        from cofi_lite import CoFiLite as Replica
        m = Replica().eval()
        ck = torch.load(args.replica_ckpt, map_location="cpu")
        sd = {k[4:] if k.startswith("net.") else k: v for k, v in ck["sd"].items()}
        m.load_state_dict(sd, strict=True)
        export_replica(m, args.replica_ckpt, args.out_dir)


if __name__ == "__main__":
    main()
