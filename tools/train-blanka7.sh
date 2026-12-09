#!/usr/bin/env bash
#SBATCH --job-name=blanka7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=runs/blanka7_slurm_%j.log
# (#SBATCH-linjene er vanlege kommentarar når skriptet vert køyrt direkte.
#  Legg til t.d. --partition/--account på kommandolinja: sbatch -p gpu ...)
#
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
# Bruk:
#   tools/train-blanka7.sh                       # 6 syklusar à 300 parti
#   tools/train-blanka7.sh --cycles 2 --games 100
#   tools/train-blanka7.sh --hours 8             # stopp mellom syklusar i tide
#   tools/train-blanka7.sh --cycles 100 --hours 10   # «til i morgon»: så mange
#                                                # syklusar som rekk, så eksport + benk
#   DEVICE=cpu tools/train-blanka7.sh            # tving CPU
#   tools/train-blanka7.sh --dry                 # vis eining/arbeidarar/budsjett, ikkje tren
#   sbatch tools/train-blanka7.sh                # Slurm (frå repo-rota)
#   sbatch tools/train-blanka7.sh --resubmit     # send seg sjølv inn att til alt er ferdig
#
# Eininga vert vald automatisk:
#   Nvidia (CUDA)  sjølvspel + trening på kortet; arbeidarar etter VRAM
#                  (~0,45 GB CUDA-kontekst kvar) og kjernar; TF32 på cc ≥ 8
#   Apple (MPS)    sjølvspel på CPU (8-bladsbatchar er raskare der),
#                  treninga på GPU-en
#   elles          alt på CPU
#
# Avbrot er trygt: pipelinen hoppar over ferdige syklusar og held fram frå
# siste sjekkpunkt, so same kommando kan køyrast (eller sendast inn) att.
# Under Slurm vert tidsbudsjettet rekna frå tida jobben har att, minus
# reserve til eksport og benk; han stoppar MELLOM syklusar, aldri midt i ein.
#
# Når alle syklusane er ferdige — eller tida er ute (utan --resubmit) —
# vert SISTE FERDIGE syklus eksportert til engines/blanka7-nn.* (namn
# «BLANKA.7») og benk mot FLOKK L3 (klassisk + Nesseby), med og utan
# TurnSearch → runs/blanka7_bench.txt. Ingenting vert commita eller pusha.
set -euo pipefail

# Slurm køyrer ein KOPI av skriptet frå spool-katalogen, so $0 peikar ikkje
# inn i repoet; der er innsendingskatalogen rett.
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/sahkku_ai" ]; then
  ROOT="$SLURM_SUBMIT_DIR"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/../sahkku_ai" ]; then
  ROOT="$SLURM_SUBMIT_DIR/.."
else
  ROOT="$(cd "$(dirname "$0")/.." && pwd)"
fi
cd "$ROOT"
[ -d sahkku_ai ] || { echo "cannot find the sahkku-ai repo (looked in $ROOT)" >&2; exit 2; }
mkdir -p runs

if [ -z "${PY:-}" ]; then
  for c in .venv/bin/python python3 python; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then PY="$c"; break; fi
  done
fi
[ -n "${PY:-}" ] || { echo "no python found (set PY=...)" >&2; exit 2; }

CYCLES=6
GAMES=300
HOURS=""
BENCH=40
RESUBMIT=0
DRY=0
WORKERS=${WORKERS:-}
DEVICE=${DEVICE:-}
TRAIN_DEVICE=${TRAIN_DEVICE:-}
INIT=engines/blanka3-nn.pt
ARGS=("$@")

while [ $# -gt 0 ]; do
  case "$1" in
    --cycles)   CYCLES="$2"; shift 2 ;;
    --games)    GAMES="$2"; shift 2 ;;
    --workers)  WORKERS="$2"; shift 2 ;;
    --device)   DEVICE="$2"; shift 2 ;;
    --hours)    HOURS="$2"; shift 2 ;;
    --bench)    BENCH="$2"; shift 2 ;;
    --resubmit) RESUBMIT=1; shift ;;
    --dry)      DRY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\033[36m▸\033[0m %s\n' "$*"; }
die() { printf '\033[31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[ -f "$INIT" ] || die "start weights $INIT missing"

# -- eining og arbeidarar ----------------------------------------------------
# HW = "cuda|<namn>|<VRAM GB>|<cc major>", "mps" eller "cpu"
HW=$("$PY" - <<'EOF'
import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"cuda|{p.name}|{p.total_memory / 1024**3:.1f}|{p.major}")
elif torch.backends.mps.is_available():
    print("mps")
else:
    print("cpu")
EOF
) || die "python/torch does not start ($PY)"
# Under Slurm er kjernane avgrensa av jobben, ikkje av noden.
CORES=${SLURM_CPUS_PER_TASK:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
case "$HW" in
  cuda*)
    DEVICE=${DEVICE:-cuda}
    TRAIN_DEVICE=${TRAIN_DEVICE:-$DEVICE}
    VRAM_GB=$(echo "$HW" | cut -d'|' -f3)
    CC_MAJOR=$(echo "$HW" | cut -d'|' -f4)
    say "gpu: $(echo "$HW" | cut -d'|' -f2), ${VRAM_GB} GB, cc ${CC_MAJOR}.x"
    if [ "$DEVICE" = "cuda" ] && [ -z "$WORKERS" ]; then
      # VRAM er grensa: kvar arbeidar held sin eigen CUDA-kontekst (~0,45 GB).
      MAXW=$("$PY" -c "print(max(2, int((float('$VRAM_GB') * 0.8 - 1.0) / 0.45)))")
      WORKERS=$(( CORES - 1 < MAXW ? CORES - 1 : MAXW ))
    fi
    if [ "$CC_MAJOR" -ge 8 ] 2>/dev/null; then
      export NVIDIA_TF32_OVERRIDE=1
      say "cc >= 8: TF32 on (faster training; exported weights unchanged)"
    fi
    ;;
  mps)
    # M2 Pro: treningssteg à 256 tek 51 ms på mps mot 601 ms på CPU, men
    # sjølvspelet sine 8-bladsbatchar er raskare på CPU (5.8 mot 9.1 ms).
    DEVICE=${DEVICE:-cpu}
    TRAIN_DEVICE=${TRAIN_DEVICE:-mps}
    ;;
  *)
    DEVICE=${DEVICE:-cpu}
    TRAIN_DEVICE=${TRAIN_DEVICE:-$DEVICE}
    ;;
esac
[ -n "$WORKERS" ] || WORKERS=$(( CORES > 3 ? CORES - 2 : 1 ))
[ "$WORKERS" -ge 1 ] || WORKERS=1

# -- tidsbudsjett ------------------------------------------------------------
HAVE_NODE=0
command -v node >/dev/null 2>&1 && HAVE_NODE=1
[ "$HAVE_NODE" = 1 ] || { [ "$BENCH" = 0 ] || say "node not found: export only, no bench"; BENCH=0; }
RESERVE_S=$(( BENCH > 0 ? 3600 : 600 ))     # eksport + paritet (+ benk)
MAXSEC=0
if [ -n "$HOURS" ]; then
  MAXSEC=$("$PY" -c "print(max(60, int(float('$HOURS') * 3600) - $RESERVE_S))")
elif [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null 2>&1; then
  LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)
  MAXSEC=$("$PY" - "$LEFT" "$RESERVE_S" <<'EOF'
import sys
s, reserve = sys.argv[1].strip(), int(sys.argv[2])
if not s or s.upper() in ("UNLIMITED", "NOT_SET", "INVALID"):
    print(0); raise SystemExit
days, _, hms = s.rpartition("-")
parts = [int(x) for x in hms.split(":")]
while len(parts) < 3:
    parts.insert(0, 0)
sec = int(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
print(max(60, sec - reserve))
EOF
)
  say "slurm job $SLURM_JOB_ID: ${LEFT:-?} left -> training budget ${MAXSEC}s"
fi

if [ "$DRY" = 1 ]; then
  say "dry: root=$ROOT python=$PY hw=${HW%%|*} self-play=$DEVICE training=$TRAIN_DEVICE"
  say "dry: workers=$WORKERS cores=$CORES cycles=$CYCLES games=$GAMES max-seconds=$MAXSEC bench=$BENCH resubmit=$RESUBMIT"
  exit 0
fi

say "side symmetry + value targets (tests/test_side_flip.py)"
"$PY" tests/test_side_flip.py

# Éin tråd per arbeidar: med fleire kjempar dei om kjernane (målt på M2 Pro:
# 0.3 → 2.9 parti/min totalt med 10 arbeidarar). Gjeld CPU-delen òg på CUDA.
export OMP_NUM_THREADS=1
say "training blanka7: $CYCLES cycles × $GAMES games, $WORKERS workers ($CORES cores), self-play $DEVICE, training $TRAIN_DEVICE"
"$PY" -m sahkku_ai.pipeline --run blanka7 --cycles "$CYCLES" --games "$GAMES" \
  --workers "$WORKERS" --sims 45 --leaf-batch 8 \
  --steps 900 --batch 256 --lr 3e-4 --warmup 100 --window 4 \
  --ch 64 --blocks 6 --fc 128 --device "$DEVICE" --train-device "$TRAIN_DEVICE" --init "$INIT" \
  --nesseby --nesseby-fraction 0.5 \
  --train-opponent classic3 --train-opponent-level 3 --opponent-fraction 0.5 \
  --z-blend 0.75 --z-clip 0.9 --side-aug --explore-plies 16 --roll-samples \
  --max-plies 600 --out runs/blanka7/engine --eval-games 0 --max-seconds "$MAXSEC" \
  --log-every 300 --save-every 450
unset OMP_NUM_THREADS

LAST=$(ls checkpoints/blanka7/c*.pt 2>/dev/null | sed 's/.*\/c\([0-9]*\)\.pt/\1/' | sort -n | tail -1 || true)
[ -n "$LAST" ] || die "no completed cycle in checkpoints/blanka7/"
CK="checkpoints/blanka7/c${LAST}.pt"
if [ "$LAST" -lt "$CYCLES" ]; then
  say "stopped after cycle $LAST of $CYCLES (time budget)"
  if [ "$RESUBMIT" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    # Slurm har kopiert skriptet: send inn originalen frå repoet att. Den
    # siste jobben (alle syklusar ferdige) eksporterer og benkar.
    NEXT=$(sbatch --parsable "$ROOT/tools/train-blanka7.sh" "${ARGS[@]}")
    say "resubmitted as slurm job $NEXT"
    exit 0
  fi
  # Utan --resubmit er tidsgrensa slutten: eksporter det vi har. Ei ny
  # køyring held fram frå c$LAST og eksporterer på nytt når ho er ferdig.
fi

say "export $CK -> engines/blanka7-nn (BLANKA.7)"
"$PY" -m sahkku_ai.export --net "$CK" --out engines/blanka7-nn --name BLANKA.7
if [ "$HAVE_NODE" = 1 ]; then
  "$PY" tests/test_net_parity.py engines/blanka7-nn.pt --js engines/blanka7-nn.js | tail -1
fi

[ "$BENCH" -gt 0 ] || { say "done (no bench)"; exit 0; }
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
