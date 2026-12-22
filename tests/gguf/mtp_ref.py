# MTP drafter 的 float64 參考 forward（numpy），對 build/mtp_dump 的傾印比 draft head 的 logits 與殘差流。
# 輸入只有：mtp_dump 存的主模型殘差流 h（每個 prompt 位置，mixer 之前）、prompt 的 token、引擎的猜測（連續猜時當下一步的 token）。
# MTP 這一層全部在這裡從權重重算（不用引擎的任何中間值）：
#   --w gguf：權重 = GGUF 檔（主檔 + mtp sidecar）的 Q8_0 / BF16 / F32 原值解碼（與引擎吃的同一份數值；差異只來自引擎的 activation 量化、
#             FP16 的 KV、FP32 的加總順序）
#   --w hf：權重 = OpenUncensored 的 HF BF16 原始權重（--hf 目錄，*.raw + *.json）；差異多了 Q8_0 權重量化（判斷對映 / 慣例有沒有錯）
#   embed / lm_head 兩者都用 GGUF 主檔的 Q8_0（token_embd / output，主模型的權重，不屬於 MTP）。
# 算式（同 llama.cpp qwen4exp.cpp 的 graph_mtp 與 Strata q4_mtp.cu）：
#   HN = RMSNorm_flat(h)·hnorm（8192 一起）；e2 = W_fe·(RMSNorm(embed(x))·enorm)；R_s = W_fh·HN_s + e2
#   → attn HC（hc_ref）→ q / k / v（q 每個 head [q 256 | gate 256]）、q / k 的 RMSNorm、RoPE（前 64 維 rotate_half，θ = 1e7）、
#     因果 attention（≤ 2048 個位置：dense；GQA 16 / 2，scale 1/16）× sigmoid(gate) → o_proj
#   → R1 = R + out·js(inj_attn) → ffn HC → router（top-8 依 logit，softmax 正規化）+ shared（× sigmoid(shared gate)）+ routed
#   → R2 = R1 + out·js(inj_ffn)（下一步的 h）→ mixer HC（hc_head）→ output 的前 N 列
#   位置 p 的 KV = (h_p, x_{p+1})：p = 0 … np − 2 由 prompt 寫，猜測第 k 步在位置 np − 1 + k
# 用法：python3 -I tests/gguf/mtp_ref.py --dump <mtp_dump 輸出目錄> --ids <ids 檔> --gguf <GGUF 目錄> [--w gguf|hf] [--hf <HF 目錄>]
import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kops'))
from ggidx import GG

ap = argparse.ArgumentParser()
ap.add_argument('--dump', required=True)
ap.add_argument('--ids', required=True)
ap.add_argument('--gguf', required=True)
ap.add_argument('--w', default='gguf', choices=['gguf', 'hf'])
ap.add_argument('--hf')
ap.add_argument('--neg', choices=['eh', 'hnorm'], help='負對照（應該 FAIL）：eh = fc_embedding / fc_hidden 對調；hnorm = 每條流各自 RMSNorm')
A = ap.parse_args()
D, HC, HCD, LR = 2048, 4, 8192, 256
QH, KVH, HD, E, TOPK, FF = 16, 2, 256, 256, 8, 512
EPS, TH = 1e-6, 1e7
g = GG(A.gguf)
B = 'blk.40.'

def sig(v): return 1 / (1 + np.exp(-v))
def silu(v): return v * sig(v)
def rms(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w
def rope(x, pos):
    x = x.copy(); d = np.arange(32); ang = pos * TH ** (-2.0 * d / 64)
    c, s = np.cos(ang), np.sin(ang); a, b = x[..., :32].copy(), x[..., 32:64].copy()
    x[..., :32] = a * c - b * s; x[..., 32:64] = b * c + a * s
    return x

# ---------------------------------------------------------------- 權重
def hf(name):
    j = json.load(open(os.path.join(A.hf, name + '.json')))
    raw = np.fromfile(os.path.join(A.hf, name + '.raw'), np.uint16)
    assert j['dtype'] == 'BF16'
    return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(j['shape'])
W = {}
if A.w == 'gguf':
    eh = g.full(B + 'nextn.eh_proj.weight') # [2048][4096] = [fc_embedding | fc_hidden]（欄）
    W['fe'], W['fh'] = eh[:, :D], eh[:, D:]
    W['enorm'], W['hnorm'] = g.full(B + 'nextn.enorm.weight'), g.full(B + 'nextn.hnorm.weight').reshape(HCD)
    for k, pre in (('a', 'hc_attn_'), ('f', 'hc_ffn_')):
        di = g.full(B + pre + 'down_inject.weight')
        W[k + 'n'], W[k + 'd'], W[k + 'i'], W[k + 'u'] = g.full(B + pre + 'norm.weight').reshape(HCD), di[:LR], di[LR:], g.full(B + pre + 'up.weight')
    W['mn'], W['md'], W['mi'], W['mu'] = (g.full(B + 'nextn.hc_head_norm.weight').reshape(HCD), g.full(B + 'nextn.hc_head_down.weight'), None,
                                          g.full(B + 'nextn.hc_head_up.weight'))
    for k, n in (('q', 'attn_q'), ('k', 'attn_k'), ('v', 'attn_v'), ('o', 'attn_output'), ('qn', 'attn_q_norm'), ('kn', 'attn_k_norm'),
                 ('r', 'ffn_gate_inp'), ('sg', 'ffn_gate_shexp'), ('su', 'ffn_up_shexp'), ('sd', 'ffn_down_shexp'), ('sgw', 'ffn_gate_inp_shexp')):
        W[k] = g.full(B + n + '.weight')
    W['sgw'] = W['sgw'].reshape(D)
    def expert(e):
        return (g.rows(B + 'ffn_gate_exps.weight', e * FF, FF), g.rows(B + 'ffn_up_exps.weight', e * FF, FF), g.rows(B + 'ffn_down_exps.weight', e * D, D))
else:
    P = 'mtp.'; L = P + 'layers.0.'
    # HF 的 norm 是零中心存法（Qwen4 的 RMSNorm 用 1 + w；converter 寫進 GGUF 時已加 1）：這裡加 1，並印出與 GGUF 的對照當證據
    def n1(hn, gn):
        w = 1 + hf(hn).reshape(-1); gw = g.full(gn).reshape(-1)
        print('  norm %-58s max|GGUF − (1 + HF)| = %.3g、max|GGUF − HF| = %.3g' % (hn, np.abs(gw - w).max(), np.abs(gw - (w - 1)).max()))
        return w
    W['fe'], W['fh'] = hf(P + 'fc_embedding.weight'), hf(P + 'fc_hidden.weight')
    W['enorm'] = n1(P + 'pre_fc_norm_embedding.weight', B + 'nextn.enorm.weight')
    W['hnorm'] = n1(P + 'pre_fc_norm_hidden.weight', B + 'nextn.hnorm.weight')
    for k, pre, gp in (('a', L + 'attn_hyper_connection.', 'hc_attn_'), ('f', L + 'mlp_hyper_connection.', 'hc_ffn_')):
        W[k + 'n'] = n1(pre + 'hc_norm.weight', B + gp + 'norm.weight')
        W[k + 'd'], W[k + 'i'], W[k + 'u'] = hf(pre + 'input_mix_weight_down.weight'), hf(pre + 'block_inject_weight.weight'), hf(pre + 'input_mix_weight_up.weight')
    W['mn'] = n1(P + 'hyper_connection_mixer.hc_norm.weight', B + 'nextn.hc_head_norm.weight')
    W['md'], W['mi'], W['mu'] = hf(P + 'hyper_connection_mixer.input_mix_weight_down.weight'), None, hf(P + 'hyper_connection_mixer.input_mix_weight_up.weight')
    sa = L + 'self_attn.'
    W['q'], W['k'], W['v'], W['o'] = hf(sa + 'q_proj.weight'), hf(sa + 'k_proj.weight'), hf(sa + 'v_proj.weight'), hf(sa + 'o_proj.weight')
    W['qn'] = n1(sa + 'q_norm.weight', B + 'attn_q_norm.weight'); W['kn'] = n1(sa + 'k_norm.weight', B + 'attn_k_norm.weight')
    W['r'], W['sgw'] = hf(L + 'mlp.gate.weight'), hf(L + 'mlp.shared_expert_gate.weight').reshape(D)
    W['sg'], W['su'], W['sd'] = hf(L + 'mlp.shared_expert.gate_proj.weight'), hf(L + 'mlp.shared_expert.up_proj.weight'), hf(L + 'mlp.shared_expert.down_proj.weight')
    GU = np.fromfile(os.path.join(A.hf, L + 'mlp.experts.gate_up_proj.raw'), np.uint16, ).reshape(E, 2 * FF, D)
    DN = np.fromfile(os.path.join(A.hf, L + 'mlp.experts.down_proj.raw'), np.uint16).reshape(E, D, FF)
    bf = lambda a: (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    def expert(e): return bf(GU[e, :FF]), bf(GU[e, FF:]), bf(DN[e])

if A.neg == 'eh': W['fe'], W['fh'] = W['fh'], W['fe']
meta = open(os.path.join(A.dump, 'meta.txt')).read().split()
NP, FIRST, K, N = map(int, meta)
ids = [int(t) for t in re.findall(r'\d+', open(A.ids).read())]
assert len(ids) == NP, (len(ids), NP)
H = np.fromfile(os.path.join(A.dump, 'h.f32'), np.float32).reshape(NP, HCD).astype(np.float64)
LG = np.fromfile(os.path.join(A.dump, 'lg.f32'), np.float32).reshape(K, N).astype(np.float64)
RM = np.fromfile(os.path.join(A.dump, 'rm.f32'), np.float32).reshape(K, HCD).astype(np.float64)
DT = np.fromfile(os.path.join(A.dump, 'dtok.i32'), np.int32)
emb_cache, out_w = {}, g.rows('output.weight', 0, N)
def embed(t):
    if t not in emb_cache: emb_cache[t] = g.rows('token_embd.weight', t, 1)[0]
    return emb_cache[t]

# ---------------------------------------------------------------- forward
def hc(h, w, apply_out=None, inj=None):
    """h [HC][D]；apply_out：先 h += out·js(inj)。回傳 (x [D], h', inject 部分和 [HC(s)][HC(q)] 或 None)"""
    n, Wd, Wi, Wu = W[w + 'n'], W[w + 'd'], W[w + 'i'], W[w + 'u']
    h1 = h.copy()
    if apply_out is not None: h1 = h + apply_out[None, :] * (2 * sig(inj.sum(0) / HC))[:, None]
    r = 1 / np.sqrt((h1 ** 2).mean(1) + EPS)
    y = (h1 * r[:, None]).reshape(HCD) * n
    u = Wu @ silu((Wd @ y) / HC)
    x = (sig(u) * y).reshape(HC, D).mean(0)
    ip = None if Wi is None else np.einsum('si,qsi->sq', y.reshape(HC, D), Wi.reshape(HC, HC, D))
    return x, h1, ip
KV = [] # [(k [2][256], v [2][256])]，第 p 個 = 位置 p
def layer(h, tok, pos, want_out):
    """h [HCD]（主模型或上一步的殘差流）、tok、位置 pos：寫 KV[pos]；want_out 時回傳 (R2 [HC][D], logits [N])"""
    HN = rms(h.reshape(HC, D), W['hnorm'].reshape(HC, D)) if A.neg == 'hnorm' else rms(h, W['hnorm']).reshape(HC, D)
    e2 = W['fe'] @ rms(embed(tok), W['enorm'])
    R = HN @ W['fh'].T + e2[None, :]
    x, _, ia = hc(R, 'a')
    qg, k, v = W['q'] @ x, (W['k'] @ x).reshape(KVH, HD), (W['v'] @ x).reshape(KVH, HD)
    kr = np.stack([rope(rms(k[j], W['kn']), pos) for j in range(KVH)])
    assert len(KV) == pos
    KV.append((kr, v))
    if not want_out: return None
    Kc, Vc = np.stack([a for a, b in KV]), np.stack([b for a, b in KV]) # [pos + 1][2][256]
    y = np.zeros((QH, HD))
    for hh in range(QH):
        q = rope(rms(qg[hh * 512:hh * 512 + HD], W['qn']), pos)
        s = Kc[:, hh // (QH // KVH)] @ q / 16
        p = np.exp(s - s.max()); p /= p.sum()
        y[hh] = (p @ Vc[:, hh // (QH // KVH)]) * sig(qg[hh * 512 + HD:hh * 512 + 512])
    out = W['o'] @ y.reshape(-1)
    x2, R1, iff = hc(R, 'f', out, ia)
    rl = W['r'] @ x2
    top = np.argsort(-rl, kind='stable')[:TOPK]
    wt = np.exp(rl[top] - rl[top].max()); wt /= wt.sum()
    out2 = sig(W['sgw'] @ x2) * (W['sd'] @ (silu(W['sg'] @ x2) * (W['su'] @ x2)))
    for kk, ex in enumerate(top):
        Wg, Wu_, Wd_ = expert(int(ex))
        out2 = out2 + wt[kk] * (Wd_ @ (silu(Wg @ x2) * (Wu_ @ x2)))
    R2 = R1 + out2[None, :] * (2 * sig(iff.sum(0) / HC))[:, None]
    xm, _, _ = hc(R2, 'm')
    return R2, out_w @ xm

for p in range(NP - 1): layer(H[p], ids[p + 1], p, False)
print('mtp_ref（權重 %s）：prompt %d 個、first %d、K %d、draft head %d 列' % (A.w, NP, FIRST, K, N))
h, tok, allok = H[NP - 1], FIRST, True
for k in range(K):
    R2, lg = layer(h, tok, NP - 1 + k, True)
    ge = LG[k]
    ra, ga = int(np.argmax(lg)), int(np.argmax(ge))
    srt = np.sort(lg)[::-1]
    lp = lg - lg.max(); lp -= np.log(np.exp(lp).sum())
    lq = ge - ge.max(); lq -= np.log(np.exp(lq).sum())
    kl = float((np.exp(lp) * (lp - lq)).sum())
    t5r, t5g = set(np.argsort(-lg)[:5].tolist()), set(np.argsort(-ge)[:5].tolist())
    rel = np.abs(ge - lg).max() / np.abs(lg).max()
    rrm = np.linalg.norm(RM[k] - R2.reshape(-1)) / np.linalg.norm(R2)
    print('  第 %d 步（位置 %d、token %d）：logits max|Δ|/max|ref| %.3e、KL(ref‖引擎) %.3e、top-1 ref %d / 引擎 %d（%s，ref top-2 差 %.4f）、'
          'top-5 重疊 %d/5、殘差流相對 L2 %.3e' % (k, NP - 1 + k, tok, rel, kl, ra, ga, '同' if ra == ga else '不同', srt[0] - srt[1], len(t5r & t5g), rrm))
    allok &= ra == ga or srt[0] - srt[1] < 1e-2 * abs(srt[0])
    h, tok = R2.reshape(-1), int(DT[k]) # 連續猜：參考自己的殘差流、引擎的猜測（兩邊同一個 token，才比得下去）
print('== %s' % ('PASS（每步 top-1 相同，或參考的 top-2 差 < 1%）' if allok else 'FAIL'))

# eh_proj 拆半的位元組（只在 GGUF 模式、有 fce.bin 時）
fce = os.path.join(A.dump, 'fce.bin')
if A.w == 'gguf' and os.path.exists(fce):
    raw, rb = g.raw(B + 'nextn.eh_proj.weight')
    raw = raw.reshape(D, rb); hb = rb // 2
    ok_e = np.array_equal(np.fromfile(fce, np.uint8).reshape(D, hb), raw[:, :hb])
    ok_h = np.array_equal(np.fromfile(os.path.join(A.dump, 'fch.bin'), np.uint8).reshape(D, hb), raw[:, hb:])
    print('eh_proj 拆半（GPU 上的 fc_embedding / fc_hidden 對 GGUF 每列的前 / 後 %d B）：%s / %s' % (hb, '逐位元相同' if ok_e else '不同', '逐位元相同' if ok_h else '不同'))
