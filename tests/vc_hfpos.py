# vision：引擎每列的 rope 位置（build/run 的 SALMON_VIS_TEST=pos 寫的 <名稱>.pos，int32 [n + 16][3]）對 HF transformers 的
# Qwen4MoeModel.get_rope_index / get_vision_position_ids（同一份 prompt 版面）逐值比，decode 的列對 HF 的 cache 位置 + rope_deltas，
# 每對頻率用 (t, h, w) 的哪一個對 HF 的 Qwen4MoeTextRotaryEmbedding.recomposition_frequencies。
# 用法：python vc_hfpos.py <案例檔> <pos 目錄>（要裝了 qwen4_moe 的 transformers，例如 VA 的 venv）
import sys, types
import numpy as np, torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

cases, pdir = sys.argv[1], sys.argv[2]
stub = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2)))
stub.get_vision_position_ids = types.MethodType(M.Qwen4MoeModel.get_vision_position_ids, stub)
rot = types.SimpleNamespace(mrope_section=[11, 11, 10])
recomp = types.MethodType(M.Qwen4MoeTextRotaryEmbedding.recomposition_frequencies, rot)

def engine_sel(p):  # 引擎（src/cuda/kops/attn.cu 的 rope_sh3）：第 d 對用 h 若 d % 3 == 1、w 若 d % 3 == 2 且 d < 30，其餘 t
    out = np.empty((p.shape[0], 32), np.int64)
    for d in range(32):
        out[:, d] = p[:, 1] if d % 3 == 1 else p[:, 2] if d % 3 == 2 and d < 30 else p[:, 0]
    return out

bad = 0
for ln in open(cases):
    f = ln.split()
    if not f or f[0].startswith('#'): continue
    name, ids = f[0], [int(x) for x in open(f[1]).read().strip().split(',')]
    n = len(ids)
    typ = np.zeros(n, np.int64)
    grids = []
    imgs = []
    for sp in f[2:]:
        if sp.startswith('degen'):
            a, b = map(int, sp.split(':')[1:])
            imgs += [(p, 1, 1) for p in range(a, b)]
        else:
            r0, gh, gw = map(int, sp.split(',')[:3])
            imgs.append((r0, gh, gw))
    imgs.sort()
    for r0, gh, gw in imgs:
        typ[r0:r0 + gh * gw] = 1
        grids.append([1, 2 * gh, 2 * gw])  # HF 的 image_grid_thw 是 merge 之前的 patch 格數
    adjacent = any(imgs[i][0] + imgs[i][1] * imgs[i][2] == imgs[i + 1][0] for i in range(len(imgs) - 1))
    eng = np.fromfile(f'{pdir}/{name}.pos', np.int32).reshape(-1, 3).astype(np.int64)
    if adjacent:  # HF 的 get_rope_index 以連續段分組會把相鄰的圖合成一段（只取一個 grid）：照它的迴圈逐張做，每張用 HF 的 get_vision_position_ids
        cur, parts, k = 0, [], 0
        for r0, gh, gw in imgs:
            if r0 > k: parts.append(np.repeat((np.arange(r0 - k) + cur)[:, None], 3, 1)); cur += r0 - k
            v = stub.get_vision_position_ids(cur, torch.tensor([1, 2 * gh, 2 * gw]), 1, 2).T.numpy()
            parts.append(v); cur = int(v.max()) + 1; k = r0 + gh * gw
        if n > k: parts.append(np.repeat((np.arange(n - k) + cur)[:, None], 3, 1)); cur += n - k
        hf = np.concatenate(parts).astype(np.int64)
        delta = cur - n
        note = '（相鄰的圖：照 HF 的迴圈逐張呼叫 get_vision_position_ids）'
    else:
        pid, dl = M.Qwen4MoeModel.get_rope_index(stub, torch.tensor([ids]), torch.tensor([typ]),
                                                  image_grid_thw=torch.tensor(grids) if grids else None)
        hf = pid[:, 0, :].T.numpy().astype(np.int64)
        delta = int(dl[0, 0])
        note = ''
    # decode：HF 的 position_ids = cache 位置（列號）+ rope_deltas，t = h = w
    dec = np.repeat((np.arange(n, n + eng.shape[0] - n) + delta)[:, None], 3, 1)
    want = np.concatenate([hf, dec])
    d_pos = int((eng != want).any(1).sum())
    # 每對頻率的 (t, h, w) 分配：HF 的 recomposition_frequencies 作用在位置本身（只是索引，不看數值）
    P = torch.tensor(want.T[:, None, :, None].repeat(32, -1))  # [3, 1, L, 32]
    hsel = recomp(P.clone())[0, :, :32].numpy()
    d_sel = int((engine_sel(eng) != hsel).any(1).sum())
    ok = d_pos == 0 and d_sel == 0
    bad += not ok
    print(f'{name}：{n} 列 + decode {eng.shape[0] - n} 列，{len(imgs)} 張圖，HF rope_deltas {delta}：位置不同 {d_pos} 列、頻率分配不同 {d_sel} 列 → {"PASS" if ok else "FAIL"}{note}')
    if d_pos:
        r = int(np.nonzero((eng != want).any(1))[0][0])
        print(f'  第一個不同的列 {r}：引擎 {eng[r].tolist()}、HF {want[r].tolist()}')
print('HF 位置比對：' + ('PASS' if not bad else f'FAIL（{bad} 個案例）'))
sys.exit(1 if bad else 0)
