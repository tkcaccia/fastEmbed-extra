#!/usr/bin/env bash
# Runs only inside an existing allocation. No remote API calls or new KNN.
set -euo pipefail
umask 077
if (( $# < 8 || $# > 9 )); then
  echo "usage: $0 SRC_OR_DRIVER LIB GRAPH INIT FBIN RAW_PREFIX_SHA DEST ALLOCATED [all|1|2|4]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
lib=$(realpath "$2")
graph=$(realpath "$3")
init=$(realpath "$4")
fbin=$(realpath "$5")
hash=$6
out=$(realpath -m "$7")
allocated=$8
selected=${9:-all}
py=${QUALITY_PYTHON:-python3}
read -r -a seeds <<< "${LOCAL_SEEDS:-42 43 44}"
[[ ${#seeds[@]} -gt 0 ]]
[[ $hash =~ ^[0-9a-f]{64}$ && $allocated =~ ^(1|2|4)$ && ! -e $out ]]
[[ $(stat -c %s "$init") == 8000000 && -s $lib ]]
case "$selected" in
  all) cards=(1); if (( allocated >= 2 )); then cards+=(2); fi
       if (( allocated == 4 )); then cards+=(4); fi ;;
  1|2|4) (( selected <= allocated )); cards=("$selected") ;;
  *) exit 2 ;;
esac
mkdir "$out"
work=$(mktemp -d "${TMPDIR:-/tmp}/local-updates.XXXXXXXX")
# Keep small failure receipts. The publisher must never receive raw layouts.
preserve() {
  code=$?
  trap - EXIT
  set +e
  for f in "$work"/fits/{inputs,complete,verified}.json; do
    if [[ -f $f ]]; then cp "$f" "$out/" || code=1; fi
  done
  for d in "$work"/fits/owner-*; do
    [[ -d $d ]] || continue
    target="$out/${d##*/}"
    mkdir "$target" || code=1
    for f in "$d"/{watch,inputs.json,scores.json,source.sha256}; do
      if [[ -e $f ]]; then cp -r "$f" "$target/" || code=1; fi
    done
  done
  if (( code == 0 )); then
    (cd "$out" && "$py" -IB - <<'PY'
import hashlib, json
from pathlib import Path
for name, digest in json.loads(Path("verified.json").read_text()).items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
        raise RuntimeError("invalid published receipt " + name)
PY
    ) || code=1
  fi
  printf '%s\n' "$code" > "$out/status"
  # Delete only our private working directory, including the checked layouts.
  if [[ ${work##*/} == local-updates.???????? ]]; then rm -rf -- "$work"; fi
  exit "$code"
}
trap preserve EXIT
if [[ -d $src ]]; then
  driver=$work/local-step
  CUDA_VISIBLE_DEVICES='' bash "$here/build.sh" "$src" "$lib" "$driver" > "$out/build.log" 2>&1
else
  driver=$src
fi
[[ -x $driver && -s $driver.source.sha256 ]]
verify() {
  digest=$(awk -v key="$2" '$2 == key {print $1}' "$3")
  if [[ ! $digest =~ ^[0-9a-f]{64}$ || $digest != "$(sha256sum "$1" | cut -d' ' -f1)" ]]; then
    echo "Wrong or missing SHA-256 for $2 in $3" >&2
    exit 2
  fi
}
verify "$driver" "${driver##*/}" "$driver.source.sha256"
verify "$lib" "${lib##*/}" "$driver.source.sha256"
LD_LIBRARY_PATH=${LOCAL_RUNTIME_PATH:-${LD_LIBRARY_PATH:-}} ldd -r "$driver" > "$out/linkage.txt"
if grep -E 'not found|undefined symbol|libfaiss[._-]' "$out/linkage.txt"; then exit 2; fi
grep -q 'libnccl.so.2 =>' "$out/linkage.txt"
grep -Fq "$lib (" "$out/linkage.txt" || { echo "Different linked fastEmbedR.so" >&2; exit 2; }
cp "$driver.source.sha256" "$out/source.sha256"
if [[ -e $here/pair-score.py ]]; then
  tools=("$here"/{quality.py,monitor.py,pair-score.py})
else
  tools=("$here"/../quality.py "$here"/../../compute-qualification/{monitor.py,blocks/score.py})
fi
sha256sum "$0" "$here/"{run.py,check.py} "${tools[@]}" | awk '{n=split($2,x,"/"); print $1"  "x[n]}' >> "$out/source.sha256"
extra=()
ref=${PAIR_RECORDS:-records/pair}
if [[ -s $ref/inputs.sha256 ]]; then
  verify "$init" start.f32 "$ref/inputs.sha256"
  for name in graph.{pairs,offsets,tiles}.u64; do
    verify "$graph/$name" "pair-graph/$name" "$ref/inputs.sha256"
  done
  [[ -s $ref/complete.json && -s $ref/1/scores.json ]]
  extra+=(--one-card "$ref/1/scores.json")
elif (( cards[0] != 1 )); then
  echo "A split multi-card arm requires the verified one-card pair receipts" >&2
  exit 2
fi
if [[ -s pair-reference.f32 ]]; then extra+=(--csr pair-reference.f32); fi
if [[ -n ${LOCAL_RUNTIME_PATH:-} ]]; then extra+=(--runtime-path "$LOCAL_RUNTIME_PATH"); fi
"$py" -Bs "$here/run.py" "$driver" "$graph" "$init" "$fbin" "$work/fits" \
  --n 1000000 --allocated "$allocated" --cards "${cards[@]}" --placement owner \
  --prefix-sha256 "$hash" --source-manifest "$out/source.sha256" \
  --seed "${seeds[@]}" --timeout 240 "${extra[@]}"
