// cofilite.cpp — CoFi-Lite 流式降噪，C/C++ 实现（固定形状，逐帧状态机）
//
// 单实现兼容两种权重的结构差异（meta 见 cofilite_weights_{official,replica}.h）：
//   变体 0 official：特征 log10(ERB(|X|))，ERB 64 线性 + 65 带，InterRNN 逐频
//                    GRU(C→C)，末端 = 完整 MB（pw→dw(ConvT)→pw→TRA）
//   变体 1 replica ：特征 ERB(log10|X|)，ERB 65 线性 + 64 带，InterRNN 全带扁平
//                    GRU(C·F'→h)，末端 = ConvT+BN
// 权重布局见 tools/export_cofilite_weights.py：BN 已折叠；编码 dw Conv2d 已做
// 时域核翻转（与解码统一"帧 [t-j] × w[j]"约定）；ConvTranspose2d 保持原生 tap。
//
// 布局约定：激活一律 [C][F] 平面（f 连续）；kt=3 的 dw/末端块历史帧按
// [2][CH][W+2pf] 存（频轴两侧 pf 零）；GRU 双偏置分离（n 门语义），gate 顺序
// torch 默认 [r, z, n]。CPF/扁平 InterRNN 的 (c,f) 展平序与 torch 一致。
// sigmoid/tanh 用多项式快速实现（|err|≲3e-6，整链对拍验证）。
//
// 逐帧流程：STFT(512/256) → 双路特征 → en0/en1/en2(粗)+fen(细) →
// InterRNN ×2 → CPF 跨路融合 → InterRNN ×2 → d0/d1+skip → 末端块 ×2 →
// sigmoid 掩码 → iERB → 复数掩码 → iFFT + WOLA。
#include "cofilite.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "cofilite_weights_official.h"
#include "cofilite_weights_replica.h"

namespace {

constexpr int HOP = 256;
constexpr int NFFT = 512;
constexpr int F257 = 257;
constexpr int FE = 129;      // ERB 后粗路带宽
constexpr int W1 = 65;       // 粗路第一档 / 细路输入
constexpr int W2 = 33;       // 粗路第二档 / 细路输出
constexpr int W3 = 17;       // 粗路瓶颈
constexpr int CH = 6;        // MB 通道
constexpr int CPH = 76;      // CPF 隐层
constexpr int CPG = 38;      // CPF GRU 半宽
constexpr int DC = CH * W3;  // 粗路扁平维 102
constexpr int DF = CH * W2;  // 细路扁平维 198
constexpr int FL_MASK = 65;  // 低频掩码带宽（两变体一致）
constexpr int WMAX = 135;    // 最大频率宽度（129 + pad）

// ---- 快速 exp/sigmoid/tanh（多项式，|err|≲3e-6；整链对拍验证覆盖） ----
inline float fast_expf_(float x) {
    if (x > 80.f) return INFINITY;
    if (x < -80.f) return 0.f;
    const float INV_LN2 = 1.44269504088896f;
    const float LN2 = 0.69314718055995f;
    float k = rintf(x * INV_LN2);
    float r = x - k * LN2;
    float p = 1.f / 120.f;
    p = p * r + 1.f / 24.f;
    p = p * r + 1.f / 6.f;
    p = p * r + 0.5f;
    p = p * r + 1.f;
    p = p * r + 1.f;
    union { uint32_t i; float f; } sc;
    sc.i = (uint32_t)((int)k + 127) << 23;
    return p * sc.f;
}
inline float sigmoidf_(float x) {
    float e = fast_expf_(-fabsf(x));
    return x >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
}
inline float tanhf_(float x) {
    float ax = fabsf(x);
    if (ax > 15.f) return x >= 0.f ? 1.f : -1.f;
    float e = fast_expf_(-2.f * ax);
    float t = 2.f / (1.f + e) - 1.f;
    return x >= 0.f ? t : -t;
}

#if defined(__ARM_NEON) && !defined(__aarch64__)
#include <arm_neon.h>
// AArch32（Cortex-A7）dot/axpy NEON；arm64 宿主走标量（行为一致）
inline void axpy_(float* y, const float* x, float a, int n) {
    float32x4_t va = vdupq_n_f32(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t s0 = vld1q_f32(y + i), s1 = vld1q_f32(y + i + 4);
        vst1q_f32(y + i, vmlaq_f32(s0, vld1q_f32(x + i), va));
        vst1q_f32(y + i + 4, vmlaq_f32(s1, vld1q_f32(x + i + 4), va));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, vmlaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), va));
    for (; i < n; i++) y[i] += a * x[i];
}
inline float dot_(const float* a, const float* b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vmlaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vmlaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t s = vaddq_f32(s0, s1);
    for (; i + 4 <= n; i += 4) s = vmlaq_f32(s, vld1q_f32(a + i), vld1q_f32(b + i));
    float t[4];
    vst1q_f32(t, s);
    float r = t[0] + t[1] + t[2] + t[3];
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}
#else
inline void axpy_(float* y, const float* x, float a, int n) {
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}
inline float dot_(const float* a, const float* b, int n) {
    float r = 0.f;
    for (int i = 0; i < n; i++) r += a[i] * b[i];
    return r;
}
#endif

// ---- 512 点 radix-2 复 FFT（迭代，位反转，表驱动） ----
struct FFT {
    float wr[NFFT], wi[NFFT];
    uint16_t rev[NFFT];
    FFT() {
        int lg = 0;
        while ((1 << lg) < NFFT) lg++;
        for (int i = 0; i < NFFT; i++) {
            wr[i] = cosf(-2.f * (float)M_PI * i / NFFT);
            wi[i] = sinf(-2.f * (float)M_PI * i / NFFT);
        }
        rev[0] = 0;
        for (int i = 1; i < NFFT; i++)
            rev[i] = (uint16_t)((rev[i >> 1] >> 1) | ((i & 1) << (lg - 1)));
    }
    void run(float* re, float* im, bool inv) const {
        for (int i = 0; i < NFFT; i++) {
            uint16_t j = rev[i];
            if ((uint16_t)i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
        }
        for (int len = 2; len <= NFFT; len <<= 1) {
            int step = NFFT / len;
            for (int i = 0; i < NFFT; i += len) {
                for (int k = 0; k < len / 2; k++) {
                    int tw = k * step;
                    float c = wr[tw], s = inv ? -wi[tw] : wi[tw];
                    float ur = re[i + k], ui = im[i + k];
                    float xr = re[i + k + len / 2], xi = im[i + k + len / 2];
                    float vr = xr * c - xi * s;
                    float vi = xr * s + xi * c;
                    re[i + k] = ur + vr; im[i + k] = ui + vi;
                    re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
                }
            }
        }
        if (inv) {
            for (int i = 0; i < NFFT; i++) { re[i] /= NFFT; im[i] /= NFFT; }
        }
    }
};

// y[O][F] = b ⊕ Σ_i W[o][i]·x[i][*]（行 axpy，f 连续）
void gemm_rows(const float* W, const float* b, const float* x, float* y,
               int O, int I, int F) {
    for (int o = 0; o < O; o++) {
        float* yo = y + (size_t)o * F;
        float bo = b ? b[o] : 0.f;
        for (int f = 0; f < F; f++) yo[f] = bo;
        const float* Wo = W + (size_t)o * I;
        for (int i = 0; i < I; i++)
            axpy_(yo, x + (size_t)i * F, Wo[i], F);
    }
}

// GRU 单步（torch 语义：n = tanh(gi_n + r⊙gh_n)；gate [r,z,n]；任意 H ≤ 40）
void gru_step(const float* x, const float* h, float* hout,
              const float* wih, const float* whh,
              const float* bi, const float* bh, int I, int H) {
    float gr[40], gz[40], gn[40], gh2[40];
    for (int r = 0; r < H; r++) {
        gr[r] = dot_(wih + (size_t)r * I, x, I) + bi[r] +
                dot_(whh + (size_t)r * H, h, H) + bh[r];
        gz[r] = dot_(wih + (size_t)(H + r) * I, x, I) + bi[H + r] +
                dot_(whh + (size_t)(H + r) * H, h, H) + bh[H + r];
    }
    for (int r = 0; r < H; r++) {
        gh2[r] = dot_(whh + (size_t)(2 * H + r) * H, h, H) + bh[2 * H + r];
        gn[r] = dot_(wih + (size_t)(2 * H + r) * I, x, I) + bi[2 * H + r];
    }
    for (int r = 0; r < H; r++) {
        float rg = sigmoidf_(gr[r]);
        float zg = sigmoidf_(gz[r]);
        float ng = tanhf_(gn[r] + rg * gh2[r]);
        hout[r] = ng + zg * (h[r] - ng);
    }
}

// 通用 LayerNorm（biased 方差；元素序与导出展平一致）
void layernorm_(float* x, int n, const float* w, const float* b, float eps) {
    float mu = 0.f;
    for (int i = 0; i < n; i++) mu += x[i];
    mu /= n;
    float var = 0.f;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mu;
        var += d * d;
    }
    var /= n;
    float inv = 1.f / sqrtf(var + eps);
    for (int i = 0; i < n; i++) x[i] = (x[i] - mu) * inv * w[i] + b[i];
}

// AffinePReLU：y = aw[c][f]·x + ab[c][f] + (x>0 ? x : sl[c]·x)
void aprelu_(float* x, int C, int F, const float* aw, const float* ab, const float* sl) {
    for (int c = 0; c < C; c++) {
        float* xc = x + (size_t)c * F;
        const float* w = aw + (size_t)c * F;
        const float* b = ab + (size_t)c * F;
        float s = sl[c];
        for (int f = 0; f < F; f++)
            xc[f] = w[f] * xc[f] + b[f] + (xc[f] > 0.f ? xc[f] : s * xc[f]);
    }
}

// SFE：dst (C*3,F)，通道 c*3+j = x[c][f+j-1]（k=3, s1, p1）
void sfe_band(const float* x, int C, int F, float* dst) {
    for (int c = 0; c < C; c++) {
        const float* src = x + (size_t)c * F;
        for (int j = 0; j < 3; j++) {
            float* d = dst + (size_t)(c * 3 + j) * F;
            for (int f = 0; f < F; f++) {
                int q = f + j - 1;
                d[f] = (q >= 0 && q < F) ? src[q] : 0.f;
            }
        }
    }
}

// 平面频轴 pad（两侧 pf 零），供 dw 抽 tap 免边界判断
inline void pad_freq(float* dst, const float* src, int W, int pf) {
    memset(dst, 0, sizeof(float) * (size_t)(W + 2 * pf));
    memcpy(dst + pf, src, sizeof(float) * W);
}

}  // namespace

// ---- 权重组 ----
struct MBW {   // MB 块（编码/解码通用；replica 末端无 pw2/tra → 指针 null）
    const float *pw1_w = nullptr, *pw1_b = nullptr;
    const float *pw1_aw = nullptr, *pw1_ab = nullptr, *pw1_sl = nullptr;
    const float *dw_w = nullptr, *dw_b = nullptr;
    const float *dw_aw = nullptr, *dw_ab = nullptr, *dw_sl = nullptr;
    const float *pw2_w = nullptr, *pw2_b = nullptr;
    const float *tra_wih = nullptr, *tra_whh = nullptr, *tra_bih = nullptr;
    const float *tra_bhh = nullptr, *tra_fc_w = nullptr, *tra_fc_b = nullptr;
};
struct IRW {   // InterRNN（official 逐频 / replica 扁平）
    const float *wih, *whh, *bih, *bhh, *fc_w, *fc_b, *ln_w, *ln_b;
};
struct CPFW {
    const float *fc_in_w, *fc_in_b, *ln_w, *ln_b;
    const float *g1_wih, *g1_whh, *g1_bih, *g1_bhh;
    const float *g2_wih, *g2_whh, *g2_bih, *g2_bhh;
    const float *fc_out_w, *fc_out_b;
};

struct va_cofilite {
    // 变体 meta
    int variant = 0;
    int f_erb_lin = 64;
    int erb_then_log = 1;
    int inter_perfreq = 1;
    int final_mb = 1;
    float ln_eps_ir = 1e-8f, ln_eps_cpf = 1e-8f;
    const float* erb_w;
    const float* ierb_w;
    MBW en0, en1, en2, fen, d0, d1, dfin, ffin;
    const float *dfin_ct_w = nullptr, *dfin_ct_b = nullptr;
    const float *ffin_ct_w = nullptr, *ffin_ct_b = nullptr;
    IRW ir1c, ir1f, ir2c, ir2f;
    CPFW cpf;

    // 流式状态
    float hist[HOP];
    float ola[NFFT];
    FFT fft;
    float win[NFFT];

    // kt=3 块的 dw/末端输入历史帧（pw1 输出或末端输入平面，频轴 pad 后）
    float h_en0[2][CH][WMAX], h_fen[2][CH][WMAX];
    float h_dfin[2][CH][WMAX], h_ffin[2][CH][WMAX];
    float th[6][12];        // TRA hidden：en0/en1/en2/fen/d0/d1（out 6ch → 12）
    float th_fin[2][2];     // official 末端 TRA（out 1ch → 2）
    float ih_pf[4][W2][CH]; // official 逐频 InterRNN hidden（ir1c/ir1f/ir2c/ir2f）
    float ih_fl[4][3];      // replica 扁平 InterRNN hidden（h=3/1）
    float cpf_h[2][CPG];

    // 工作平面
    float wbuf[NFFT], fre[NFFT], fim[NFFT];
    float re[F257], im[F257];
    float amp[F257];
    float f3[3][FE], e1[FE];   // f3：粗路 SFE (3,129)
    float sfe9[9][W1];
    float p6a[CH][WMAX], p6b[CH][WMAX];
    float din[CH][WMAX];   // 解码块输入（避免与 pw1 输出 p6a 别名）
    float en0o[CH][W1], en1o[CH][W2], en2o[CH][W3], feno[CH][W2];
    float dc1[CH][W3], df1[CH][W2];
    float zc[DC], zf[DF], zz[DC + DF], h76[CPH], y76[CPH];
    float d0o[CH][W2], d1o[CH][W1];
    float x129[FE], xf65[W1];
    float m129[FE], m257[F257];
    float enh_r[F257], enh_i[F257];

    int frame = 0;
    int dump_frames = 0;
    char dump_dir[256] = {0};

    // ---- 算子（需要访问成员 scratch/状态，放成员函数） ----
    void dump(const char* name, const void* p, int rows, int cols) const {
        if (!dump_frames || frame >= dump_frames) return;
        char path[320];
        snprintf(path, sizeof path, "%s/f%03d_%s.bin", dump_dir, frame, name);
        FILE* f = fopen(path, "wb");
        if (f) {
            fwrite(p, 4, (size_t)rows * cols, f);
            fclose(f);
        }
    }
    // 步长缓冲（[CH][WMAX]）专用：逐行拷紧再落盘
    void dump_s(const char* name, const float* p, int rows, int cols, int stride) const {
        if (!dump_frames || frame >= dump_frames) return;
        char path[320];
        snprintf(path, sizeof path, "%s/f%03d_%s.bin", dump_dir, frame, name);
        FILE* f = fopen(path, "wb");
        if (f) {
            for (int r = 0; r < rows; r++) fwrite(p + (size_t)r * stride, 4, cols, f);
            fclose(f);
        }
    }

    // TRA：zt = mean(x²) → GRU(C→2C) → fc → sigmoid → 逐通道缩放
    void tra(float* x, int C, int F, const MBW& w, float* h) {
        float zt[8], hn[12];
        for (int c = 0; c < C; c++) {
            float s2 = 0.f;
            for (int f = 0; f < F; f++) s2 += x[(size_t)c * F + f] * x[(size_t)c * F + f];
            zt[c] = s2 / F;
        }
        gru_step(zt, h, hn, w.tra_wih, w.tra_whh, w.tra_bih, w.tra_bhh, C, 2 * C);
        memcpy(h, hn, sizeof(float) * 2 * C);
        for (int c = 0; c < C; c++) {
            float at = sigmoidf_(dot_(w.tra_fc_w + (size_t)c * 2 * C, hn, 2 * C) +
                                 w.tra_fc_b[c]);
            for (int f = 0; f < F; f++) x[(size_t)c * F + f] *= at;
        }
    }

    // dw 下采样（编码 Conv2d s2，gather）：out[c][m] = b + Σ_j Σ_k w[c][j][k]·fr_j[2m+k]
    // fr_0=cur(t)，fr_1=hist[1](t-1)，fr_2=hist[0](t-2)；时域核导出端已翻转。
    void dw_down(const float* src, float* dst, int C, int Wi, int Wo,
                 float (&hst)[2][CH][WMAX], const float* w, const float* b,
                 int kt, int kf, int pf) {
        static thread_local float cur[CH][WMAX];
        for (int c = 0; c < C; c++) pad_freq(cur[c], src + (size_t)c * Wi, Wi, pf);
        for (int c = 0; c < C; c++) {
            const float* wc = w + (size_t)c * kt * kf;
            const float* frj[3] = {cur[c], hst[1][c], hst[0][c]};
            float* out = dst + (size_t)c * Wo;
            for (int m = 0; m < Wo; m++) out[m] = b[c];
            for (int j = 0; j < kt; j++) {
                const float* fr = frj[j];
                const float* wk = wc + j * kf;
                for (int m = 0; m < Wo; m++) {
                    float a = out[m];
                    for (int k = 0; k < kf; k++) a += wk[k] * fr[2 * m + k];
                    out[m] = a;
                }
            }
        }
        if (kt == 3) {
            memcpy(hst[0], hst[1], sizeof(float) * CH * WMAX);
            for (int c = 0; c < C; c++)
                memcpy(hst[1][c], cur[c], sizeof(float) * (size_t)(Wi + 2 * pf));
        }
    }

    // dw 上采样（解码 ConvTranspose2d s2，scatter）：n = 2i + k − 2pf
    // 时域 tap 原生：w[j] 对应帧 [t-j]。
    void dw_up(const float* src, float* dst, int C, int Wi, int Wo,
               float (&hst)[2][CH][WMAX], const float* w, const float* b,
               int kt, int kf, int pf) {
        static thread_local float cur[CH][WMAX];
        for (int c = 0; c < C; c++) pad_freq(cur[c], src + (size_t)c * Wi, Wi, pf);
        for (int c = 0; c < C; c++) {
            const float* wc = w + (size_t)c * kt * kf;
            const float* frj[3] = {cur[c], hst[1][c], hst[0][c]};
            float* out = dst + (size_t)c * Wo;
            for (int n = 0; n < Wo; n++) out[n] = b[c];
            for (int j = 0; j < kt; j++) {
                const float* fr = frj[j];
                const float* wk = wc + j * kf;
                for (int i = 0; i < Wi; i++) {
                    float v = fr[pf + i];
                    if (v == 0.f) continue;
                    for (int k = 0; k < kf; k++) {
                        int n = 2 * i + k - pf;
                        if ((unsigned)n < (unsigned)Wo) out[n] += wk[k] * v;
                    }
                }
            }
        }
        if (kt == 3) {
            memcpy(hst[0], hst[1], sizeof(float) * CH * WMAX);
            for (int c = 0; c < C; c++)
                memcpy(hst[1][c], cur[c], sizeof(float) * (size_t)(Wi + 2 * pf));
        }
    }

    // MB 编码块：x (Ci,Wi) → out (CH,Wo)。Wi = 2*Wo − 1。
    void mb_down(const float* x, int Ci, int Wi, int Wo, const MBW& w,
                 float (&hst)[2][CH][WMAX], float* trah, float* out,
                 int kt, int kf, int pf, const char* tag) {
        gemm_rows(w.pw1_w, w.pw1_b, x, &p6a[0][0], CH, Ci, Wi);
        aprelu_(&p6a[0][0], CH, Wi, w.pw1_aw, w.pw1_ab, w.pw1_sl);
        { char nm[32]; snprintf(nm, sizeof nm, "%s.pw1", tag); dump_s(nm, &p6a[0][0], CH, Wi, WMAX); }
        dw_down(&p6a[0][0], &p6b[0][0], CH, Wi, Wo, hst, w.dw_w, w.dw_b, kt, kf, pf);
        aprelu_(&p6b[0][0], CH, Wo, w.dw_aw, w.dw_ab, w.dw_sl);
        { char nm[32]; snprintf(nm, sizeof nm, "%s.dw", tag); dump_s(nm, &p6b[0][0], CH, Wo, WMAX); }
        gemm_rows(w.pw2_w, w.pw2_b, &p6b[0][0], out, CH, CH, Wo);
        { char nm[32]; snprintf(nm, sizeof nm, "%s.pc2", tag); dump_s(nm, out, CH, Wo, WMAX); }
        tra(out, CH, Wo, w, trah);
    }

    // MB 解码块（dw 为 ConvT 上采样）：x (CH,Wi) → out (CH,2Wi−1)
    void mb_up(const float* x, int Wi, const MBW& w, float (&hst)[2][CH][WMAX],
               float* trah, float* out, int kt, int kf, int pf, const char* tag) {
        gemm_rows(w.pw1_w, w.pw1_b, x, &p6a[0][0], CH, CH, Wi);
        aprelu_(&p6a[0][0], CH, Wi, w.pw1_aw, w.pw1_ab, w.pw1_sl);
        { char nm[32]; snprintf(nm, sizeof nm, "%s.pw1", tag); dump_s(nm, &p6a[0][0], CH, Wi, WMAX); }
        dw_up(&p6a[0][0], &p6b[0][0], CH, Wi, 2 * Wi - 1, hst, w.dw_w, w.dw_b,
              kt, kf, pf);
        aprelu_(&p6b[0][0], CH, 2 * Wi - 1, w.dw_aw, w.dw_ab, w.dw_sl);
        { char nm[32]; snprintf(nm, sizeof nm, "%s.dw", tag); dump_s(nm, &p6b[0][0], CH, 2 * Wi - 1, WMAX); }
        gemm_rows(w.pw2_w, w.pw2_b, &p6b[0][0], out, CH, CH, 2 * Wi - 1);
        { char nm[32]; snprintf(nm, sizeof nm, "%s.pc2", tag); dump_s(nm, out, CH, 2 * Wi - 1, WMAX); }
        tra(out, CH, 2 * Wi - 1, w, trah);
    }

    // official 末端 MB（pw2 → 1ch + TRA(1)）：x (CH,Wi) → out (1, 2Wi−1)
    void mb_up_final(const float* x, int Wi, const MBW& w, float (&hst)[2][CH][WMAX],
                     float* trah, float* out, int kt, int kf, int pf) {
        gemm_rows(w.pw1_w, w.pw1_b, x, &p6a[0][0], CH, CH, Wi);
        aprelu_(&p6a[0][0], CH, Wi, w.pw1_aw, w.pw1_ab, w.pw1_sl);
        dw_up(&p6a[0][0], &p6b[0][0], CH, Wi, 2 * Wi - 1, hst, w.dw_w, w.dw_b,
              kt, kf, pf);
        aprelu_(&p6b[0][0], CH, 2 * Wi - 1, w.dw_aw, w.dw_ab, w.dw_sl);
        gemm_rows(w.pw2_w, w.pw2_b, &p6b[0][0], out, 1, CH, 2 * Wi - 1);
        tra(out, 1, 2 * Wi - 1, w, trah);
    }

    // replica 末端 ConvT（in,1,kt,kf）+ BN 折叠：x (CH,Wi) → out (1, 2Wi−1)
    void ct_up_final(const float* x, int Wi, int Wo, const float* w, const float* b,
                     float (&hst)[2][CH][WMAX], float* out, int kt, int kf, int pf) {
        static thread_local float cur[CH][WMAX];
        for (int c = 0; c < CH; c++) pad_freq(cur[c], x + (size_t)c * Wi, Wi, pf);
        for (int n = 0; n < Wo; n++) out[n] = b[0];
        for (int j = 0; j < kt; j++) {
            const float* frbase = j == 0 ? &cur[0][0]
                              : (j == 1 ? &hst[1][0][0] : &hst[0][0][0]);
            for (int c = 0; c < CH; c++) {
                const float* fr = frbase + (size_t)c * WMAX + pf;
                const float* wk = w + ((size_t)c * kt + j) * kf;
                for (int i = 0; i < Wi; i++) {
                    float v = fr[i];
                    if (v == 0.f) continue;
                    for (int k = 0; k < kf; k++) {
                        int n = 2 * i + k - pf;
                        if ((unsigned)n < (unsigned)Wo) out[n] += wk[k] * v;
                    }
                }
            }
        }
        memcpy(hst[0], hst[1], sizeof(float) * CH * WMAX);
        for (int c = 0; c < CH; c++)
            memcpy(hst[1][c], cur[c], sizeof(float) * (size_t)(Wi + 2 * pf));
    }

    // InterRNN（official 逐频）：x (CH,F) → out；h (F,CH)
    void ir_perfreq(const float* x, const IRW& w, float* h, float* out, int F) {
        static thread_local float y[W2 * CH];
        float xi[CH], hn[CH];
        for (int f = 0; f < F; f++) {
            for (int c = 0; c < CH; c++) xi[c] = x[(size_t)c * F + f];
            gru_step(xi, h + f * CH, hn, w.wih, w.whh, w.bih, w.bhh, CH, CH);
            memcpy(h + f * CH, hn, sizeof hn);
            for (int c = 0; c < CH; c++)
                y[f * CH + c] = dot_(w.fc_w + (size_t)c * CH, hn, CH) + w.fc_b[c];
        }
        layernorm_(y, F * CH, w.ln_w, w.ln_b, ln_eps_ir);
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < F; f++)
                out[(size_t)c * F + f] = x[(size_t)c * F + f] + y[f * CH + c];
    }

    // InterRNN（replica 扁平）：x (C,F) → out；h (Hh,)
    void ir_flat(const float* x, const IRW& w, float* h, float* out, int C, int F,
                 int Hh) {
        const int d = C * F;
        static thread_local float flat[DF], y[DF];
        float h2[3];
        for (int c = 0; c < C; c++)
            for (int f = 0; f < F; f++) flat[(size_t)c * F + f] = x[(size_t)c * F + f];
        gru_step(flat, h, h2, w.wih, w.whh, w.bih, w.bhh, d, Hh);
        memcpy(h, h2, sizeof(float) * Hh);
        for (int i = 0; i < d; i++)
            y[i] = dot_(w.fc_w + (size_t)i * Hh, h2, Hh) + w.fc_b[i];
        layernorm_(y, d, w.ln_w, w.ln_b, ln_eps_ir);
        for (int c = 0; c < C; c++)
            for (int f = 0; f < F; f++)
                out[(size_t)c * F + f] = flat[(size_t)c * F + f] + y[(size_t)c * F + f];
    }

    // InterRNN 分派
    void inter_rnn(const float* x, const IRW& w, float* h_pf, float* h_fl,
                   float* out, int C, int F, int Hh) {
        if (inter_perfreq) ir_perfreq(x, w, h_pf, out, F);
        else ir_flat(x, w, h_fl, out, C, F, Hh);
    }

    // CPF 跨路融合：ec (CH,W3) + ef (CH,W2) → 原位更新两平面
    void cpf_step(float* ec, float* ef) {
        const CPFW& w = cpf;
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W3; f++) zc[(size_t)c * W3 + f] = ec[(size_t)c * W3 + f];
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W2; f++) zf[(size_t)c * W2 + f] = ef[(size_t)c * W2 + f];
        memcpy(zz, zc, sizeof zc);
        memcpy(zz + DC, zf, sizeof zf);
        for (int o = 0; o < CPH; o++)
            h76[o] = dot_(w.fc_in_w + (size_t)o * (DC + DF), zz, DC + DF) + w.fc_in_b[o];
        layernorm_(h76, CPH, w.ln_w, w.ln_b, ln_eps_cpf);
        for (int o = 0; o < CPH; o++) h76[o] = h76[o] > 0.f ? h76[o] : fast_expf_(h76[o]) - 1.f;
        float hn[CPG];
        gru_step(h76, cpf_h[0], hn, w.g1_wih, w.g1_whh, w.g1_bih, w.g1_bhh, CPG, CPG);
        memcpy(cpf_h[0], hn, sizeof hn);
        memcpy(y76, hn, sizeof hn);
        gru_step(h76 + CPG, cpf_h[1], hn, w.g2_wih, w.g2_whh, w.g2_bih, w.g2_bhh,
                 CPG, CPG);
        memcpy(cpf_h[1], hn, sizeof hn);
        memcpy(y76 + CPG, hn, sizeof hn);
        for (int i = 0; i < DC + DF; i++)
            zz[i] = dot_(w.fc_out_w + (size_t)i * CPH, y76, CPH) + w.fc_out_b[i];
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W3; f++)
                ec[(size_t)c * W3 + f] = zc[(size_t)c * W3 + f] + zz[(size_t)c * W3 + f];
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W2; f++)
                ef[(size_t)c * W2 + f] = zf[(size_t)c * W2 + f] + zz[DC + (size_t)c * W2 + f];
    }

    // ---- 逐帧处理：x/y 各 256 样本 ----
    void step(const float* x, float* y) {
        // 1. STFT：窗口 = [hist | x]
        memcpy(wbuf, hist, HOP * sizeof(float));
        memcpy(wbuf + HOP, x, HOP * sizeof(float));
        memcpy(hist, x, HOP * sizeof(float));
        for (int i = 0; i < NFFT; i++) {
            fre[i] = wbuf[i] * win[i];
            fim[i] = 0.f;
        }
        fft.run(fre, fim, false);
        for (int f = 0; f < F257; f++) {
            re[f] = fre[f];
            im[f] = fim[f];
        }

        // 2. 双路特征（变体差异在此归一）
        // 官方：amp=√(re²+im²+1e-12)；粗=log10(ERB(amp))；细 dv=amp^0.7
        // 复刻：mag=clamp(|X|,1e-12)；粗=ERB(log10(mag))；细 dv=clamp(mag,1e-8)^0.7
        float dv[FL_MASK];
        if (erb_then_log) {
            for (int f = 0; f < F257; f++) {
                amp[f] = sqrtf(re[f] * re[f] + im[f] * im[f] + 1e-12f);
                if (f < FL_MASK) dv[f] = powf(amp[f], 0.7f);
            }
            const int lin = f_erb_lin;                       // 64
            memcpy(e1, amp, sizeof(float) * lin);
            for (int b = 0; b < FE - lin; b++)
                e1[lin + b] = dot_(erb_w + (size_t)b * (F257 - lin), amp + lin,
                                   F257 - lin);
            for (int f = 0; f < FE; f++) e1[f] = log10f(e1[f]);
        } else {
            // 复刻：ERB(log10|X|)——log 在分带之前
            for (int f = 0; f < F257; f++) {
                float m = sqrtf(re[f] * re[f] + im[f] * im[f]);
                amp[f] = log10f(m < 1e-12f ? 1e-12f : m);
                if (f < FL_MASK) {
                    float m8 = m < 1e-8f ? 1e-8f : m;
                    dv[f] = powf(m8, 0.7f);
                }
            }
            const int lin = f_erb_lin;                       // 65
            memcpy(e1, amp, sizeof(float) * lin);
            for (int b = 0; b < FE - lin; b++)
                e1[lin + b] = dot_(erb_w + (size_t)b * (F257 - lin), amp + lin,
                                   F257 - lin);
        }
        dump("erb129", e1, 1, FE);
        sfe_band(e1, 1, FE, &f3[0][0]);   // 粗路 (3,129)
        // 细路 3ch → SFE (9,65)：[log10|X|, re/dv, im/dv] 低 65 bin
        static thread_local float low3[3][W1];
        for (int f = 0; f < W1; f++) {
            low3[0][f] = erb_then_log ? log10f(sqrtf(re[f] * re[f] + im[f] * im[f] + 1e-12f))
                                      : e1[f];
            low3[1][f] = re[f] / dv[f];
            low3[2][f] = im[f] / dv[f];
        }
        sfe_band(&low3[0][0], 3, W1, &sfe9[0][0]);
        dump("sfe9", sfe9, 9, W1);

        // 3. 编码器：粗路 3×MB（129→65→33→17）+ 细路 1×MB（65→33）
        mb_down(&f3[0][0], 3, FE, W1, en0, h_en0, th[0], &en0o[0][0], 3, 5, 2, "en0");
        dump("en0", en0o, CH, W1);
        mb_down(&en0o[0][0], CH, W1, W2, en1, h_en0, th[1], &en1o[0][0], 1, 5, 2, "en1");
        dump("en1", en1o, CH, W2);
        mb_down(&en1o[0][0], CH, W2, W3, en2, h_en0, th[2], &en2o[0][0], 1, 5, 2, "en2");
        dump("en2", en2o, CH, W3);
        mb_down(&sfe9[0][0], 9, W1, W2, fen, h_fen, th[3], &feno[0][0], 3, 3, 1, "fen");
        dump("fen", feno, CH, W2);

        // 4. InterRNN#1 → CPF → InterRNN#2（粗 17 / 细 33）
        inter_rnn(&en2o[0][0], ir1c, &ih_pf[0][0][0], ih_fl[0], &dc1[0][0], CH, W3, 3);
        inter_rnn(&feno[0][0], ir1f, &ih_pf[1][0][0], ih_fl[1], &df1[0][0], CH, W2, 1);
        dump("ir1c", dc1, CH, W3);
        dump("ir1f", df1, CH, W2);
        cpf_step(&dc1[0][0], &df1[0][0]);
        dump("cpf_c", dc1, CH, W3);
        dump("cpf_f", df1, CH, W2);
        inter_rnn(&dc1[0][0], ir2c, &ih_pf[2][0][0], ih_fl[2], &dc1[0][0], CH, W3, 3);
        inter_rnn(&df1[0][0], ir2f, &ih_pf[3][0][0], ih_fl[3], &df1[0][0], CH, W2, 1);
        dump("ir2c", dc1, CH, W3);
        dump("ir2f", df1, CH, W2);

        // 5. 解码器：skip 相加 → MB 上采样（17→33→65）→ 末端块（65→129 / 33→65）
        // 注意：din/p6b 是宽缓冲；算法子层（gemm/dw）按紧凑 [C][W] 布局读写，
        // 因此 skip 求和必须紧凑写。
        float* dpi = &din[0][0];
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W3; f++) dpi[(size_t)c * W3 + f] = dc1[c][f] + en2o[c][f];
        mb_up(&din[0][0], W3, d0, h_en0, th[4], &d0o[0][0], 1, 5, 2, "d0");
        dump("d0", d0o, CH, W2);
        float* d1i = &p6b[0][0];
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W2; f++) d1i[(size_t)c * W2 + f] = d0o[c][f] + en1o[c][f];
        mb_up(&p6b[0][0], W2, d1, h_en0, th[5], &d1o[0][0], 1, 5, 2, "d1");
        dump("d1", d1o, CH, W1);
        dpi = &din[0][0];
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W1; f++) dpi[(size_t)c * W1 + f] = d1o[c][f] + en0o[c][f];
        if (final_mb) {
            mb_up_final(&din[0][0], W1, dfin, h_dfin, th_fin[0], x129, 3, 5, 2);
        } else {
            ct_up_final(&din[0][0], W1, FE, dfin_ct_w, dfin_ct_b, h_dfin, x129,
                        3, 5, 2);
        }
        dpi = &din[0][0];
        for (int c = 0; c < CH; c++)
            for (int f = 0; f < W2; f++) dpi[(size_t)c * W2 + f] = df1[c][f] + feno[c][f];
        if (final_mb) {
            mb_up_final(&din[0][0], W2, ffin, h_ffin, th_fin[1], xf65, 3, 3, 1);
        } else {
            ct_up_final(&din[0][0], W2, W1, ffin_ct_w, ffin_ct_b, h_ffin, xf65,
                        3, 3, 1);
        }
        for (int f = 0; f < FE; f++) m129[f] = sigmoidf_(x129[f]);
        float mf[W1];
        memcpy(mf, xf65, sizeof mf);
        for (int f = 0; f < W1; f++) mf[f] = sigmoidf_(mf[f]);
        dump("m129", m129, 1, FE);
        dump("mf65", mf, 1, W1);

        // 6. iERB → 257 掩码 → 复数掩码（est_erb 作用于实/虚部）
        const int lin = f_erb_lin;
        memcpy(m257, m129, sizeof(float) * lin);
        for (int k = 0; k < F257 - lin; k++)
            m257[lin + k] = dot_(ierb_w + (size_t)k * (FE - lin), m129 + lin, FE - lin);
        dump("m257", m257, 1, F257);
        for (int f = 0; f < F257; f++) {
            float m = m257[f];
            if (f < FL_MASK) m *= mf[f];   // 低频双掩码，两变体一致
            enh_r[f] = re[f] * m;
            enh_i[f] = im[f] * m;
        }

        // 7. iFFT + WOLA（同 GTCRN：帧 t 定稿 [256t, 256t+256)，流水 1 帧）
        for (int f = 0; f < F257; f++) {
            fre[f] = enh_r[f];
            fim[f] = enh_i[f];
            if (f > 0 && f < 256) {
                fre[NFFT - f] = enh_r[f];
                fim[NFFT - f] = -enh_i[f];
            }
        }
        fim[0] = fim[256] = 0.f;
        fft.run(fre, fim, true);
        for (int i = 0; i < NFFT; i++) ola[i] += fre[i] * win[i];
        memcpy(y, ola, HOP * sizeof(float));
        memmove(ola, ola + HOP, HOP * sizeof(float));
        memset(ola + HOP, 0, HOP * sizeof(float));
        frame++;
    }
};

// ---- 权重表装配 ----
namespace {

struct MBSrc {
    const float *pw1_w, *pw1_b, *pw1_aw, *pw1_ab, *pw1_sl;
    const float *dw_w, *dw_b, *dw_aw, *dw_ab, *dw_sl;
    const float *pw2_w, *pw2_b;
    const float *tra_wih, *tra_whh, *tra_bih, *tra_bhh, *tra_fc_w, *tra_fc_b;
};

void fill_mb(MBW& d, const MBSrc& s) {
    d.pw1_w = s.pw1_w; d.pw1_b = s.pw1_b; d.pw1_aw = s.pw1_aw;
    d.pw1_ab = s.pw1_ab; d.pw1_sl = s.pw1_sl;
    d.dw_w = s.dw_w; d.dw_b = s.dw_b; d.dw_aw = s.dw_aw; d.dw_ab = s.dw_ab;
    d.dw_sl = s.dw_sl;
    d.pw2_w = s.pw2_w; d.pw2_b = s.pw2_b;
    d.tra_wih = s.tra_wih; d.tra_whh = s.tra_whh; d.tra_bih = s.tra_bih;
    d.tra_bhh = s.tra_bhh; d.tra_fc_w = s.tra_fc_w; d.tra_fc_b = s.tra_fc_b;
}

}  // namespace

// ---- C ABI ----

va_cofilite* va_cofilite_create(int variant) {
    va_cofilite* g = new (std::nothrow) va_cofilite();
    if (!g) return nullptr;

    if (variant == 0) {
        // 官方（DNS3）
        g->variant = 0;
        g->f_erb_lin = CWO_F_ERB_LIN;
        g->erb_then_log = CWO_ERB_THEN_LOG;
        g->inter_perfreq = CWO_INTER_PERFREQ;
        g->final_mb = CWO_FINAL_MB;
        g->ln_eps_ir = CWO_LN_EPS_IR;
        g->ln_eps_cpf = CWO_LN_EPS_CPF;
        g->erb_w = cwo_erb_w;
        g->ierb_w = cwo_ierb_w;
        fill_mb(g->en0, {cwo_en0_pw1_w, cwo_en0_pw1_b, cwo_en0_pw1_aw, cwo_en0_pw1_ab,
                         cwo_en0_pw1_sl, cwo_en0_dw_w, cwo_en0_dw_b, cwo_en0_dw_aw,
                         cwo_en0_dw_ab, cwo_en0_dw_sl, cwo_en0_pw2_w, cwo_en0_pw2_b,
                         cwo_en0_tra_wih, cwo_en0_tra_whh, cwo_en0_tra_bih,
                         cwo_en0_tra_bhh, cwo_en0_tra_fc_w, cwo_en0_tra_fc_b});
        fill_mb(g->en1, {cwo_en1_pw1_w, cwo_en1_pw1_b, cwo_en1_pw1_aw, cwo_en1_pw1_ab,
                         cwo_en1_pw1_sl, cwo_en1_dw_w, cwo_en1_dw_b, cwo_en1_dw_aw,
                         cwo_en1_dw_ab, cwo_en1_dw_sl, cwo_en1_pw2_w, cwo_en1_pw2_b,
                         cwo_en1_tra_wih, cwo_en1_tra_whh, cwo_en1_tra_bih,
                         cwo_en1_tra_bhh, cwo_en1_tra_fc_w, cwo_en1_tra_fc_b});
        fill_mb(g->en2, {cwo_en2_pw1_w, cwo_en2_pw1_b, cwo_en2_pw1_aw, cwo_en2_pw1_ab,
                         cwo_en2_pw1_sl, cwo_en2_dw_w, cwo_en2_dw_b, cwo_en2_dw_aw,
                         cwo_en2_dw_ab, cwo_en2_dw_sl, cwo_en2_pw2_w, cwo_en2_pw2_b,
                         cwo_en2_tra_wih, cwo_en2_tra_whh, cwo_en2_tra_bih,
                         cwo_en2_tra_bhh, cwo_en2_tra_fc_w, cwo_en2_tra_fc_b});
        fill_mb(g->fen, {cwo_fen_pw1_w, cwo_fen_pw1_b, cwo_fen_pw1_aw, cwo_fen_pw1_ab,
                         cwo_fen_pw1_sl, cwo_fen_dw_w, cwo_fen_dw_b, cwo_fen_dw_aw,
                         cwo_fen_dw_ab, cwo_fen_dw_sl, cwo_fen_pw2_w, cwo_fen_pw2_b,
                         cwo_fen_tra_wih, cwo_fen_tra_whh, cwo_fen_tra_bih,
                         cwo_fen_tra_bhh, cwo_fen_tra_fc_w, cwo_fen_tra_fc_b});
        fill_mb(g->d0, {cwo_d0_pw1_w, cwo_d0_pw1_b, cwo_d0_pw1_aw, cwo_d0_pw1_ab,
                        cwo_d0_pw1_sl, cwo_d0_dw_w, cwo_d0_dw_b, cwo_d0_dw_aw,
                        cwo_d0_dw_ab, cwo_d0_dw_sl, cwo_d0_pw2_w, cwo_d0_pw2_b,
                        cwo_d0_tra_wih, cwo_d0_tra_whh, cwo_d0_tra_bih, cwo_d0_tra_bhh,
                        cwo_d0_tra_fc_w, cwo_d0_tra_fc_b});
        fill_mb(g->d1, {cwo_d1_pw1_w, cwo_d1_pw1_b, cwo_d1_pw1_aw, cwo_d1_pw1_ab,
                        cwo_d1_pw1_sl, cwo_d1_dw_w, cwo_d1_dw_b, cwo_d1_dw_aw,
                        cwo_d1_dw_ab, cwo_d1_dw_sl, cwo_d1_pw2_w, cwo_d1_pw2_b,
                        cwo_d1_tra_wih, cwo_d1_tra_whh, cwo_d1_tra_bih, cwo_d1_tra_bhh,
                        cwo_d1_tra_fc_w, cwo_d1_tra_fc_b});
        fill_mb(g->dfin, {cwo_dfin_pw1_w, cwo_dfin_pw1_b, cwo_dfin_pw1_aw,
                          cwo_dfin_pw1_ab, cwo_dfin_pw1_sl, cwo_dfin_dw_w,
                          cwo_dfin_dw_b, cwo_dfin_dw_aw, cwo_dfin_dw_ab,
                          cwo_dfin_dw_sl, cwo_dfin_pw2_w, cwo_dfin_pw2_b,
                          cwo_dfin_tra_wih, cwo_dfin_tra_whh, cwo_dfin_tra_bih,
                          cwo_dfin_tra_bhh, cwo_dfin_tra_fc_w, cwo_dfin_tra_fc_b});
        fill_mb(g->ffin, {cwo_ffin_pw1_w, cwo_ffin_pw1_b, cwo_ffin_pw1_aw,
                          cwo_ffin_pw1_ab, cwo_ffin_pw1_sl, cwo_ffin_dw_w,
                          cwo_ffin_dw_b, cwo_ffin_dw_aw, cwo_ffin_dw_ab,
                          cwo_ffin_dw_sl, cwo_ffin_pw2_w, cwo_ffin_pw2_b,
                          cwo_ffin_tra_wih, cwo_ffin_tra_whh, cwo_ffin_tra_bih,
                          cwo_ffin_tra_bhh, cwo_ffin_tra_fc_w, cwo_ffin_tra_fc_b});
        g->ir1c = {cwo_ir1c_wih, cwo_ir1c_whh, cwo_ir1c_bih, cwo_ir1c_bhh,
                   cwo_ir1c_fc_w, cwo_ir1c_fc_b, cwo_ir1c_ln_w, cwo_ir1c_ln_b};
        g->ir1f = {cwo_ir1f_wih, cwo_ir1f_whh, cwo_ir1f_bih, cwo_ir1f_bhh,
                   cwo_ir1f_fc_w, cwo_ir1f_fc_b, cwo_ir1f_ln_w, cwo_ir1f_ln_b};
        g->ir2c = {cwo_ir2c_wih, cwo_ir2c_whh, cwo_ir2c_bih, cwo_ir2c_bhh,
                   cwo_ir2c_fc_w, cwo_ir2c_fc_b, cwo_ir2c_ln_w, cwo_ir2c_ln_b};
        g->ir2f = {cwo_ir2f_wih, cwo_ir2f_whh, cwo_ir2f_bih, cwo_ir2f_bhh,
                   cwo_ir2f_fc_w, cwo_ir2f_fc_b, cwo_ir2f_ln_w, cwo_ir2f_ln_b};
        g->cpf = {cwo_cpf_fc_in_w, cwo_cpf_fc_in_b, cwo_cpf_ln_w, cwo_cpf_ln_b,
                  cwo_cpf_g1_wih, cwo_cpf_g1_whh, cwo_cpf_g1_bih, cwo_cpf_g1_bhh,
                  cwo_cpf_g2_wih, cwo_cpf_g2_whh, cwo_cpf_g2_bih, cwo_cpf_g2_bhh,
                  cwo_cpf_fc_out_w, cwo_cpf_fc_out_b};
    } else {
        // 复刻（VB-Demand）
        g->variant = 1;
        g->f_erb_lin = CWR_F_ERB_LIN;
        g->erb_then_log = CWR_ERB_THEN_LOG;
        g->inter_perfreq = CWR_INTER_PERFREQ;
        g->final_mb = CWR_FINAL_MB;
        g->ln_eps_ir = CWR_LN_EPS_IR;
        g->ln_eps_cpf = CWR_LN_EPS_CPF;
        g->erb_w = cwr_erb_w;
        g->ierb_w = cwr_ierb_w;
        fill_mb(g->en0, {cwr_en0_pw1_w, cwr_en0_pw1_b, cwr_en0_pw1_aw, cwr_en0_pw1_ab,
                         cwr_en0_pw1_sl, cwr_en0_dw_w, cwr_en0_dw_b, cwr_en0_dw_aw,
                         cwr_en0_dw_ab, cwr_en0_dw_sl, cwr_en0_pw2_w, cwr_en0_pw2_b,
                         cwr_en0_tra_wih, cwr_en0_tra_whh, cwr_en0_tra_bih,
                         cwr_en0_tra_bhh, cwr_en0_tra_fc_w, cwr_en0_tra_fc_b});
        fill_mb(g->en1, {cwr_en1_pw1_w, cwr_en1_pw1_b, cwr_en1_pw1_aw, cwr_en1_pw1_ab,
                         cwr_en1_pw1_sl, cwr_en1_dw_w, cwr_en1_dw_b, cwr_en1_dw_aw,
                         cwr_en1_dw_ab, cwr_en1_dw_sl, cwr_en1_pw2_w, cwr_en1_pw2_b,
                         cwr_en1_tra_wih, cwr_en1_tra_whh, cwr_en1_tra_bih,
                         cwr_en1_tra_bhh, cwr_en1_tra_fc_w, cwr_en1_tra_fc_b});
        fill_mb(g->en2, {cwr_en2_pw1_w, cwr_en2_pw1_b, cwr_en2_pw1_aw,
                         cwr_en2_pw1_ab, cwr_en2_pw1_sl, cwr_en2_dw_w, cwr_en2_dw_b,
                         cwr_en2_dw_aw, cwr_en2_dw_ab, cwr_en2_dw_sl, cwr_en2_pw2_w,
                         cwr_en2_pw2_b, cwr_en2_tra_wih, cwr_en2_tra_whh,
                         cwr_en2_tra_bih, cwr_en2_tra_bhh, cwr_en2_tra_fc_w,
                         cwr_en2_tra_fc_b});
        fill_mb(g->fen, {cwr_fen_pw1_w, cwr_fen_pw1_b, cwr_fen_pw1_aw, cwr_fen_pw1_ab,
                         cwr_fen_pw1_sl, cwr_fen_dw_w, cwr_fen_dw_b, cwr_fen_dw_aw,
                         cwr_fen_dw_ab, cwr_fen_dw_sl, cwr_fen_pw2_w, cwr_fen_pw2_b,
                         cwr_fen_tra_wih, cwr_fen_tra_whh, cwr_fen_tra_bih,
                         cwr_fen_tra_bhh, cwr_fen_tra_fc_w, cwr_fen_tra_fc_b});
        fill_mb(g->d0, {cwr_d0_pw1_w, cwr_d0_pw1_b, cwr_d0_pw1_aw, cwr_d0_pw1_ab,
                        cwr_d0_pw1_sl, cwr_d0_dw_w, cwr_d0_dw_b, cwr_d0_dw_aw,
                        cwr_d0_dw_ab, cwr_d0_dw_sl, cwr_d0_pw2_w, cwr_d0_pw2_b,
                        cwr_d0_tra_wih, cwr_d0_tra_whh, cwr_d0_tra_bih, cwr_d0_tra_bhh,
                        cwr_d0_tra_fc_w, cwr_d0_tra_fc_b});
        fill_mb(g->d1, {cwr_d1_pw1_w, cwr_d1_pw1_b, cwr_d1_pw1_aw, cwr_d1_pw1_ab,
                        cwr_d1_pw1_sl, cwr_d1_dw_w, cwr_d1_dw_b, cwr_d1_dw_aw,
                        cwr_d1_dw_ab, cwr_d1_dw_sl, cwr_d1_pw2_w, cwr_d1_pw2_b,
                        cwr_d1_tra_wih, cwr_d1_tra_whh, cwr_d1_tra_bih, cwr_d1_tra_bhh,
                        cwr_d1_tra_fc_w, cwr_d1_tra_fc_b});
        g->dfin_ct_w = cwr_dfin_ct_w;
        g->dfin_ct_b = cwr_dfin_ct_b;
        g->ffin_ct_w = cwr_ffin_ct_w;
        g->ffin_ct_b = cwr_ffin_ct_b;
        g->ir1c = {cwr_ir1c_wih, cwr_ir1c_whh, cwr_ir1c_bih, cwr_ir1c_bhh,
                   cwr_ir1c_fc_w, cwr_ir1c_fc_b, cwr_ir1c_ln_w, cwr_ir1c_ln_b};
        g->ir1f = {cwr_ir1f_wih, cwr_ir1f_whh, cwr_ir1f_bih, cwr_ir1f_bhh,
                   cwr_ir1f_fc_w, cwr_ir1f_fc_b, cwr_ir1f_ln_w, cwr_ir1f_ln_b};
        g->ir2c = {cwr_ir2c_wih, cwr_ir2c_whh, cwr_ir2c_bih, cwr_ir2c_bhh,
                   cwr_ir2c_fc_w, cwr_ir2c_fc_b, cwr_ir2c_ln_w, cwr_ir2c_ln_b};
        g->ir2f = {cwr_ir2f_wih, cwr_ir2f_whh, cwr_ir2f_bih, cwr_ir2f_bhh,
                   cwr_ir2f_fc_w, cwr_ir2f_fc_b, cwr_ir2f_ln_w, cwr_ir2f_ln_b};
        g->cpf = {cwr_cpf_fc_in_w, cwr_cpf_fc_in_b, cwr_cpf_ln_w, cwr_cpf_ln_b,
                  cwr_cpf_g1_wih, cwr_cpf_g1_whh, cwr_cpf_g1_bih, cwr_cpf_g1_bhh,
                  cwr_cpf_g2_wih, cwr_cpf_g2_whh, cwr_cpf_g2_bih, cwr_cpf_g2_bhh,
                  cwr_cpf_fc_out_w, cwr_cpf_fc_out_b};
    }

    va_cofilite_reset(g);
    for (int i = 0; i < NFFT; i++)
        g->win[i] = sqrtf(0.5f * (1.f - cosf(2.f * (float)M_PI * i / NFFT)));

    if (const char* d = getenv("VA_COFILITE_DUMP")) {
        snprintf(g->dump_dir, sizeof g->dump_dir, "%s", d);
        g->dump_frames = getenv("VA_COFILITE_DUMP_FRAMES")
                             ? atoi(getenv("VA_COFILITE_DUMP_FRAMES")) : 8;
    }
    return g;
}

const char* va_cofilite_name(int variant) {
    return variant == 0 ? "cofilite-official-dns3" : "cofilite-replica-vb";
}

void va_cofilite_destroy(va_cofilite* g) { delete g; }

void va_cofilite_reset(va_cofilite* g) {
    memset(g->hist, 0, sizeof g->hist);
    memset(g->ola, 0, sizeof g->ola);
    memset(g->h_en0, 0, sizeof g->h_en0);
    memset(g->h_fen, 0, sizeof g->h_fen);
    memset(g->h_dfin, 0, sizeof g->h_dfin);
    memset(g->h_ffin, 0, sizeof g->h_ffin);
    memset(g->th, 0, sizeof g->th);
    memset(g->th_fin, 0, sizeof g->th_fin);
    memset(g->ih_pf, 0, sizeof g->ih_pf);
    memset(g->ih_fl, 0, sizeof g->ih_fl);
    memset(g->cpf_h, 0, sizeof g->cpf_h);
    g->frame = 0;
}

int va_cofilite_process(va_cofilite* g, const float* x, float* y, int n) {
    if (!g || !x || !y || n <= 0 || n % HOP) return -1;
    for (int off = 0; off < n; off += HOP)
        g->step(x + off, y + off);
    return n / HOP;
}
