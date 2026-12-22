# GGUF 張量清單（除錯用）：python -I gglist.py <GGUF 目錄> [名稱子字串…]
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggidx import GG
g = GG(sys.argv[1])
pat = sys.argv[2:]
for k, v in g.kv.items():
    if not isinstance(v, list) or len(v) < 40: print('KV', k, v if not isinstance(v, str) or len(v) < 200 else v[:200])
for name, (fn, dims, t, off) in g.t.items():
    if pat and not any(p in name for p in pat): continue
    print(name, t, list(dims))
