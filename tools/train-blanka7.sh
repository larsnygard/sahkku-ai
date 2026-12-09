#!/usr/bin/env bash
# BLANKA.7 — fyrste økt etter at side-augmenteringa fekk rett verdimål.
#
# BLANKA.4 vart trena med --side-aug medan dei spegla prøvene hadde verdimål
# med FEIL forteikn (halve datasettet sa «du vann» om partiet sida tapte).
# Difor startar BLANKA.7 frå BLANKA.3, ikkje frå BLANKA.4.
#
#   --side-aug                 no med rett utfall (tests/test_side_flip.py)
#   --roll-samples             verdimål for stillingar FØR kastet: det er dei
#                              tursøket i JS-motoren (TurnSearch) verdset
#   --explore-plies 16         trekk frå π i opninga i staden for argmax
#   --window 4                 dobbelt so mykje data i kvar trening som før
#   resten som BLANKA.4: blanda reglar, halvparten mot FLOKK L3, z-blend/clip
#
#   tools/train-blanka7.sh                    # 6 syklusar à 300 parti
#   tools/train-blanka7.sh --cycles 2 --games 100
#
# Når treninga er ferdig: eksport til engines/blanka7-nn.* (namn «BLANKA.7»)
# og benk mot FLOKK L3 (klassisk + Nesseby), med og utan TurnSearch →
# runs/blanka7_bench.txt. Ingenting vert commita eller pusha.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=python3
CYCLES=6
GAMES=300
WORKERS=${WORKERS:-10}
DEVICE=${DEVICE:-cpu}
# Treningssteget på Apple-GPU-en når ho finst (M2 Pro: 51 ms mot 601 ms per
# steg à 256). Sjølvspelet blir på CPU: batchar på 8 blad er raskare der.
if [ -z "${TRAIN_DEVICE:-}" ]; then
  TRAIN_DEVICE=$DEVICE
  "$PY" -c 'import sys,torch; sys.exit(0 if torch.backends.mps.is_available() else 1)' \
    2>/dev/null && TRAIN_DEVICE=mps
fi
BENCH=40
INIT=engines/blanka3-nn.pt

while [ $# -gt 0 ]; do
  case "$1" in
    --cycles)  CYCLES="$2"; shift 2 ;;
    --games)   GAMES="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --bench)   BENCH="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\033[36m▸\033[0m %s\n' "$*"; }

say "side symmetry + value targets (tests/test_side_flip.py)"
"$PY" tests/test_side_flip.py

# Éin tråd per arbeidar: med fleire kjempar dei om kjernane (målt på M2 Pro:
# 0.3 → 2.9 parti/min totalt med 10 arbeidarar).
export OMP_NUM_THREADS=1
say "training blanka7: $CYCLES cycles × $GAMES games, $WORKERS workers, self-play $DEVICE, training $TRAIN_DEVICE"
"$PY" -m sahkku_ai.pipeline --run blanka7 --cycles "$CYCLES" --games "$GAMES" \
  --workers "$WORKERS" --sims 45 --leaf-batch 8 \
  --steps 900 --batch 256 --lr 3e-4 --warmup 100 --window 4 \
  --ch 64 --blocks 6 --fc 128 --device "$DEVICE" --train-device "$TRAIN_DEVICE" --init "$INIT" \
  --nesseby --nesseby-fraction 0.5 \
  --train-opponent classic3 --train-opponent-level 3 --opponent-fraction 0.5 \
  --z-blend 0.75 --z-clip 0.9 --side-aug --explore-plies 16 --roll-samples \
  --max-plies 600 --out runs/blanka7/engine --eval-games 0 \
  --log-every 300 --save-every 450
unset OMP_NUM_THREADS

CK="checkpoints/blanka7/c${CYCLES}.pt"
say "export $CK -> engines/blanka7-nn (BLANKA.7)"
"$PY" -m sahkku_ai.export --net "$CK" --out engines/blanka7-nn --name BLANKA.7
"$PY" tests/test_net_parity.py engines/blanka7-nn.pt --js engines/blanka7-nn.js | tail -1

OUT=runs/blanka7_bench.txt
: > "$OUT"
bench() {   # tag nesseby setopt_a
  say "bench $1"
  local res
  res=$(EVAL_NESSBY="$2" EVAL_SETOPT_A="$3" EVAL_SETOPT_B=Level=3 \
        node tools/eval_match.js "node engines/blanka7-nn.js" \
        "node vendor/sahkku-ref.js" "$BENCH" 31337 | tail -4)
  printf '=== BLANKA.7 %s vs FLOKK L3 ===\n%s\n\n' "$1" "$res" | tee -a "$OUT"
}
bench "classic"            0 ""
bench "classic+TurnSearch" 0 "TurnSearch=true"
bench "nesseby"            1 ""
bench "nesseby+TurnSearch" 1 "TurnSearch=true"
say "done — $OUT"
