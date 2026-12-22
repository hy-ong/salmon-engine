# tests/q4_vs_strata.sh 的比對工具（要 numpy）。
#   jobs  DIR NAME...  ：由 DIR/NAME.ids（prompt）與 DIR/NAME.strata.log（Strata greedy）寫 DIR/NAME.full.ids 與 DIR/jobs.jsonl
#   cmp   DIR NAME     ：greedy 前 64 個 token、teacher-forced（Strata 的前 256 個 logits）KL(strata||salmon-engine)，印一行並判 PASS / FAIL
# 判定只算到 Strata greedy 的第一個 EOS（<|im_end|> / <|endoftext|>，含預測 EOS 的那一列）：EOS 之後的分布很平，
# 微小的數值差就讓 KL 亂跳、top-1 互換，沒有意義。全 64 列的數字照印、不判定。
# 門檻（同 tests/q4_vs_strata.sh）：範圍內 greedy 全同，或第一個不同處 Strata 的 top-2 差 < 0.05；範圍內 KL 平均 < 0.01
import json, re, sys
import numpy as np

V = 248320
GEN = 64
EOS = (248044, 248046)  # <|endoftext|>、<|im_end|>


def ids(path):
    return [int(x) for x in open(path).read().strip().split(',') if x.strip()]


def strata_ids(path):
    m = re.search(r'^ids:(.*)$', open(path).read(), re.M)
    if not m:
        sys.exit(f'{path}：找不到 ids: 行')
    return [int(x) for x in m.group(1).split()]


def jobs(d, names):
    with open(f'{d}/jobs.jsonl', 'w') as jf:
        for n in names:
            p = ids(f'{d}/{n}.ids')
            f = p + strata_ids(f'{d}/{n}.strata.log')[:GEN]
            open(f'{d}/{n}.full.ids', 'w').write(','.join(map(str, f)))
            jf.write(json.dumps({'id': n, 'full_ids': f, 'cont_offset': len(p) - 1, 'rows': GEN}) + '\n')


def cmp(d, n):
    p = ids(f'{d}/{n}.ids')
    s = strata_ids(f'{d}/{n}.strata.log')[:GEN]
    m = re.search(r'生成：(.*)$', open(f'{d}/{n}.run.log').read(), re.M)
    if not m:
        sys.exit(f'{d}/{n}.run.log：找不到「生成：」行')
    q = [int(x) for x in m.group(1).split(',')]
    same = 0
    while same < min(len(s), len(q)) and s[same] == q[same]:
        same += 1
    b = np.fromfile(f'{d}/{n}.tf.bin', dtype=np.uint8)
    R, K = np.frombuffer(b[:8], dtype=np.int32)
    tid = np.frombuffer(b[8:8 + R * K * 4], dtype=np.int32).reshape(R, K)
    tlg = np.frombuffer(b[8 + R * K * 4:8 + 2 * R * K * 4], dtype=np.float32).reshape(R, K)
    lse = np.frombuffer(b[8 + 2 * R * K * 4:], dtype=np.float32)
    L = np.fromfile(f'{d}/{n}.ppl.lg', dtype=np.float32).reshape(-1, V)[len(p) - 1:len(p) - 1 + R]  # 第 r 列：位置 len(p)-1+r 之後的 logits
    kls, t1 = [], 0
    for r in range(R):
        lp = tlg[r].astype(np.float64) - lse[r]
        x = L[r].astype(np.float64)
        mx = x.max()
        lq = x - mx - np.log(np.exp(x - mx).sum())
        kls.append(float((np.exp(lp) * (lp - lq[tid[r]])).sum()))
        t1 += int(tid[r, 0] == int(np.argmax(L[r])))
    kls = np.array(kls)
    E = next((i + 1 for i, t in enumerate(s[:R]) if t in EOS), R)  # 判定的列數：到第一個 EOS（含）
    k = kls[:E]
    t1e = sum(int(tid[r, 0] == int(np.argmax(L[r]))) for r in range(E))
    ok = k.mean() < 0.01
    msg = (f'{n}: 判定 {E} 列（{"到第一個 EOS" if E < R else "沒有 EOS"}）greedy 相同 {min(same, E)}/{E}、top-1 相同 {t1e}/{E}、'
           f'KL mean {k.mean():.5f} max {k.max():.5f}｜全 {R} 列 greedy {same}/{GEN}、top-1 {t1}/{R}、KL mean {kls.mean():.5f} max {kls.max():.5f}')
    if same < GEN:
        r = same
        gs = float(tlg[r, 0] - tlg[r, 1])
        s2 = np.sort(L[r])[-2:]
        qr = q[r] if r < len(q) else None
        msg += f'；第一個不同在第 {r} 個（strata {s[r]} / salmon-engine {qr}，top-2 差 strata {gs:.4f}、salmon-engine {float(s2[1] - s2[0]):.4f}）'
        if r < E:
            ok = ok and gs < 0.05
    print(('PASS ' if ok else 'FAIL ') + msg)
    return ok


if __name__ == '__main__':
    if sys.argv[1] == 'jobs':
        jobs(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == 'cmp':
        sys.exit(0 if cmp(sys.argv[2], sys.argv[3]) else 1)
    else:
        sys.exit('用法：q4_cmp.py jobs DIR NAME... | cmp DIR NAME')
