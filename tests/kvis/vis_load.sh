#!/bin/bash
# vision 權重載入（V1）的驗收：
#   1. Ultra 目錄（*Vision.strata）與 GGUF 目錄（mmproj）讀出的裝置映像逐位元相同（strataload --vis-dump，sha256 + cmp），
#      而且各自等於 CPU 照計畫組出的映像（strataload 內全量比對）
#   2. 負對照：mkbad.py 做的壞檔（白名單 / metadata / 值的檢查）都被拒絕；同一支腳本做的「好」sparse 檔被接受
# 用法（Spark，repo 根目錄）：tests/kvis/vis_load.sh <Ultra 目錄> <GGUF 目錄> <暫存目錄>
#   GPU 工作自己經過 ~/salmon-engine-gpu/gpu_run.sh（lo）；暫存目錄放兩份 0.9 GB 的映像與 sparse 的壞檔，跑完刪掉
set -u
U=$1 G=$2 T=$3
B=${BUILD:-build}
GPU="$HOME/salmon-engine-gpu/gpu_run.sh lo vb"
mkdir -p "$T"
fail=0
make -s "$B/strataload" || exit 1

echo "== 1. 兩種目錄的裝置映像"
$GPU bash -c "$B/strataload --no-check --vis-dump '$T/u.bin' '$U' > '$T/u.log' 2>&1; echo \$? > '$T/u.rc'; $B/strataload --no-check --vis-dump '$T/g.bin' '$G' > '$T/g.log' 2>&1; echo \$? > '$T/g.rc'"
grep -E "vision|載入|全量" "$T/u.log" "$T/g.log" | sed 's/^/  /'
if [ "$(cat "$T/u.rc")" = 0 ] && [ "$(cat "$T/g.rc")" = 0 ] && cmp -s "$T/u.bin" "$T/g.bin"; then
  echo "  PASS：逐位元相同 sha256 $(sha256sum < "$T/u.bin" | cut -c1-16)…"
else
  echo "  FAIL：rc $(cat "$T/u.rc") / $(cat "$T/g.rc")，cmp：$(cmp "$T/u.bin" "$T/g.bin" 2>&1 | head -1)"; fail=1
fi
rm -f "$T/u.bin" "$T/g.bin"

echo "== 2. 壞檔"
VS=$(ls "$U"/*Vision.strata) MP=$(ls "$G"/mmproj*.gguf)
python3 "$(dirname "$0")/mkbad.py" "$MP" "$VS" "$T/bad" || exit 1
run_case() { # 檔案 → 放進模型目錄（只含 symlink）跑 strataload；印 rc 與第一行錯誤
  local f=$1 base kind d
  base=$(basename "$f"); kind=${base%%_*}
  d="$T/dir_$base"; rm -rf "$d"; mkdir -p "$d"
  if [ "$kind" = gguf ]; then
    for x in "$G"/*.gguf; do case "$(basename "$x")" in mmproj*) ;; *) ln -s "$(readlink -f "$x")" "$d/";; esac; done
    ln -s "$f" "$d/mmproj-test.gguf"
  else
    for x in "$U"/*; do case "$(basename "$x")" in *Vision.strata) ;; *) ln -s "$(readlink -f "$x")" "$d/";; esac; done
    ln -s "$f" "$d/Test-Vision.strata"
  fi
  local opt=""; case "$base" in *_load.*|*_ok.*) opt=--vis-load;; esac
  $B/strataload --no-check $opt "$d" > "$d.log" 2>&1
  echo $? > "$d.rc"
}
for f in "$T"/bad/*; do
  base=$(basename "$f")
  case "$base" in *_load.*|*_ok.*) $GPU bash -c "$(declare -f run_case); T='$T' G='$G' U='$U' B='$B' run_case '$f'";; *) run_case "$f";; esac
  rc=$(cat "$T/dir_$base.rc"); msg=$(grep -m1 -E "vision|模型對應失敗" "$T/dir_$base.log" | cut -c1-150)
  case "$base" in
    *_ok.*) if [ "$rc" = 0 ]; then echo "  PASS 接受 $base"; else echo "  FAIL 沒接受 $base：$msg"; fail=1; fi;;
    *) if [ "$rc" != 0 ] && grep -q "vision" "$T/dir_$base.log"; then echo "  PASS 拒絕 $base：$msg"; else echo "  FAIL 沒拒絕 $base（rc $rc）：$msg"; fail=1; fi;;
  esac
  rm -rf "$T/dir_$base" "$T/dir_$base.log" "$T/dir_$base.rc"
done
rm -rf "$T/bad"
[ $fail = 0 ] && echo "vis_load：全部 PASS" || echo "vis_load：有 FAIL"
exit $fail
