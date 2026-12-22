#!/usr/bin/env python3
"""vision 的引擎完整路徑（bytes → vis_pre → kvis → set_images → prefill）對 HF 傾印（VA 的 ~/salmon-engine-va/ref/<圖>/）的檢查。

  mk    REF IMGDIR OUT          每張有 HF input_ids 的圖：<OUT>/ids/<圖>.ids（HF input_ids 把 <|image_pad|> 的連續段縮成一個 = chat template 展開前），
                                <OUT>/hf.cases（build/run SALMON_VIS 的案例：「圖 ids img:<IMGDIR>/<圖>」）
  vb    REF RUN VIS IMG OUT     VB 單獨測試的路徑（kvis_run enc：HF 的 pixel_values → kvis_encode）的 merger 輸出 → <OUT>/<圖>.f32
  check REF CASEDIR RUNOUT VBOUT   對 build/run（SALMON_VIS_TEST=alone,pos,emb、SALMON_VIS_OUT=RUNOUT）的輸出：
        - 展開後的 ids（<圖>.ids）= HF input_ids（0 差異）
        - 每列 rope 位置（<圖>.pos 的前 n 列）= HF rope_pos_thw；之後 16 列（decode）= 列號 + rope_delta
        - embedding（<圖>.e0.f32）與 VB 路徑逐位元相同；對 HF merger_f64 的 rel_l2 與 HF f32 的比（VB 的門檻：≤ 10×）；
          沒有 f64 的圖（big）對 HF f32，並列 HF bf16 對 f32 當尺度
"""
import json, os, subprocess, sys
import numpy as np

IMG_PAD = 248056


def metas(ref):  # HF 有跑 tower 的圖（有 merger_f32；16-bit PNG、WebP、長寬比 201 的 HF 也拒絕或沒跑）
    for d in sorted(os.listdir(ref)):
        p = os.path.join(ref, d, "meta.json")
        if os.path.isfile(p) and os.path.isfile(os.path.join(ref, d, "merger_f32")):
            m = json.load(open(p))
            if "input_ids" in m:
                yield d, m


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


cmd = sys.argv[1]
if cmd == "mk":
    ref, imgdir, out = sys.argv[2:5]
    os.makedirs(os.path.join(out, "ids"), exist_ok=True)
    lines = []
    for d, m in metas(ref):
        col = []
        for t in m["input_ids"]:
            if not (t == IMG_PAD and col and col[-1] == IMG_PAD):
                col.append(t)
        p = os.path.join(out, "ids", d + ".ids")
        open(p, "w").write(",".join(map(str, col)) + "\n")
        lines.append(f"{d} {p} img:{os.path.join(imgdir, d)}")
    open(os.path.join(out, "hf.cases"), "w").write("\n".join(lines) + "\n")
    print(f"{len(lines)} 個案例 → {out}/hf.cases")
elif cmd == "vb":
    ref, run, vis, img, out = sys.argv[2:7]
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    for d, m in metas(ref):
        _, GH, GW = m["grid_thw"]
        Np = GH * GW
        pv = np.fromfile(os.path.join(ref, d, "pixel_values_f32"), np.float32).reshape(Np, 3, 2, 256)
        np.ascontiguousarray(pv[:, :, 0]).reshape(Np, 768).tofile(os.path.join(tmp, "pix.f32"))
        r = subprocess.run([run, "enc", tmp, vis, img, str(GH), str(GW), "27", "0"], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{d}：kvis_run enc 失敗：{r.stderr}")
        os.replace(os.path.join(tmp, "out.f32"), os.path.join(out, d + ".f32"))
        print(f"{d}：{Np // 4} token")
elif cmd == "check":
    ref, casedir, runout, vbout = sys.argv[2:6]
    bad = 0
    for d, m in metas(ref):
        ids = [int(x) for x in open(os.path.join(runout, d + ".ids")).read().strip().split(",")]
        hf = m["input_ids"]
        n = len(hf)
        ok_ids = ids == hf
        pos = np.fromfile(os.path.join(runout, d + ".pos"), np.int32).reshape(-1, 3)
        hp = np.array(m["rope_pos_thw"], np.int64).T  # [n][3]
        ok_pos = pos.shape[0] == n + 16 and np.array_equal(pos[:n], hp)
        dec = np.arange(n, n + 16) + m["rope_delta"]
        ok_dec = ok_pos and np.array_equal(pos[n:], np.stack([dec] * 3, 1))
        _, GH, GW = m["grid_thw"]
        N = GH * GW // 4
        e = np.fromfile(os.path.join(runout, d + ".e0.f32"), np.float32)
        vb = np.fromfile(os.path.join(vbout, d + ".f32"), np.float32)
        ok_vb = e.size == N * 2048 and np.array_equal(e.view(np.uint32), vb.view(np.uint32))
        e = e.reshape(N, 2048)
        r64 = os.path.join(ref, d, "merger_f64")
        m32 = np.fromfile(os.path.join(ref, d, "merger_f32"), np.float32).reshape(N, 2048)
        if os.path.isfile(r64):
            m64 = np.fromfile(r64, np.float64).reshape(N, 2048)
            eg, eb = rel(e, m64), rel(m32, m64)
            acc = f"對 HF f64 rel_l2 {eg:.3e}（HF f32 {eb:.3e}，{eg / eb:.2f}×）"
            ok_acc = eg <= 10 * eb
        else:
            mb = np.fromfile(os.path.join(ref, d, "merger_bf16"), np.uint16).astype(np.uint32) << 16
            bf = mb.view(np.float32).reshape(N, 2048)
            eg, eb = rel(e, m32), rel(bf, m32)
            acc = f"對 HF f32 rel_l2 {eg:.3e}（無 f64；HF bf16 對 f32 {eb:.3e}）"
            ok_acc = eg <= eb
        ok = ok_ids and ok_pos and ok_dec and ok_vb and ok_acc
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {d}：{N} token，ids {'=' if ok_ids else '≠'} HF（{n}），位置 {'=' if ok_pos else '≠'}，decode 位置 {'=' if ok_dec else '≠'}，"
              f"embedding {'與 VB 逐位元相同' if ok_vb else '與 VB 不同'}，{acc}")
    print("全部 PASS" if not bad else f"FAIL {bad} 個")
    sys.exit(1 if bad else 0)
