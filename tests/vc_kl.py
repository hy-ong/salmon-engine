# vision：salmon-engine（build/run SALMON_VIS，SALMON_VIS_OUT 的 <名稱>.lg、負對照 <名稱>.neg<m>.lg）對 llama.cpp（tests/vc_llcpp_logits.cpp 的 <名稱>.lg 第一列）
# 的最後 logits 比 KL(llama.cpp ‖ salmon-engine)（float64 log-softmax）與 argmax；純文字案例當雜訊基準。
# 用法：python3 vc_kl.py <llama.cpp 輸出目錄> <salmon-engine 輸出目錄> 名稱…
import sys, os
import numpy as np
L, Q = sys.argv[1], sys.argv[2]
NEG = {1: '圖片用 1D rope', 2: '區塊 key 用列號旋轉', 3: '不扣 Δ', 4: 'PLE 用別的 token'}
def ls(x):
    x = x.astype(np.float64); x = x - x.max(); return x - np.log(np.exp(x).sum())
def kl(p, q):
    lp, lq = ls(p), ls(q); return float((np.exp(lp) * (lp - lq)).sum())
for n in sys.argv[3:]:
    rows = len(open(f'{L}/{n}.gen').read().strip().split(','))  # prompt 最後一列 + ngen 步
    ref = np.fromfile(f'{L}/{n}.lg', np.float32)
    V = ref.size // rows
    ref = ref[:V]
    q = np.fromfile(f'{Q}/{n}.lg', np.float32)[:V]  # salmon-engine 的 logits 有補齊到 248320 的尾巴；只比 llama.cpp 的 vocab
    print(f'{n}：KL(llama.cpp‖salmon-engine) {kl(ref, q):.4e}，argmax {int(ref.argmax())} / {int(q.argmax())}')
    for m, d in NEG.items():
        f = f'{Q}/{n}.neg{m}.lg'
        if os.path.exists(f):
            g = np.fromfile(f, np.float32)[:V]
            print(f'  負對照 {d}：KL(llama.cpp‖負對照) {kl(ref, g):.4e}，argmax {int(g.argmax())}')
