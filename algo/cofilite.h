// cofilite — CoFi-Lite 单通道降噪（IEEE SPL'26, 83.12K 参数, 12.87M MACs/s, 全因果）
//
// 一个 C 实现兼容两种权重的结构差异（meta 由导出头携带，数据驱动）：
//   变体 1 official：DNS3 权重（CoFi-Lite/checkpoint/model_on_dns3.tar）
//   变体 2 replica ：VB-Demand 100ep 权重（cofi-lite-x，论文盲复刻）
// 差异点：ERB 分带 64+65 / 65+64；特征 log10∘ERB / ERB∘log10；
//         InterRNN 逐频 GRU / 全带扁平 GRU；末端块 完整 MB+TRA / ConvT+BN。
// 权重由 tools/export_cofilite_weights.py 导出（BN 已折叠）。
//
// 16k mono 逐帧流式：STFT(512/256, sqrt-Hann) → 双路特征 → 粗路 3×MB +
// 细路 1×MB → InterRNN → CPF 跨路融合 → InterRNN → 解码 MB + skip → 双路
// sigmoid 掩码 → iERB/iSTFT(WOLA)。算法延迟 32ms（与 GTCRN 同口径）。
//
// 线程安全：实例不共享即可多线程；单实例非线程安全。
#ifndef COFILITE_H
#define COFILITE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct va_cofilite va_cofilite;

// 0 = official(DNS3)，1 = replica(VB-Demand)；权重两套均已链入。
va_cofilite* va_cofilite_create(int variant);
void      va_cofilite_destroy(va_cofilite*);
void      va_cofilite_reset(va_cofilite*);
const char* va_cofilite_name(int variant);   // "cofilite-official-dns3" / "cofilite-replica-vb"

// 16k mono，n 为 256 的倍数。每 256 样本一帧，输出同长度；
// 输出相对输入恒延迟 1 帧（16ms WOLA 流水），模型因果窗另含 1 帧，
// 总算法延迟 32ms。返回处理的帧数，出错返回负值。
int va_cofilite_process(va_cofilite*, const float* x, float* y, int n);

#ifdef __cplusplus
}
#endif

#endif  // COFILITE_H
