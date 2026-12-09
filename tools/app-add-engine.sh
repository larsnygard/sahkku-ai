#!/usr/bin/env bash
# app-add-engine.sh — legg ein trena motor inn i app-repoet på ei EIGA GREIN.
#
# Til skilnad frå tools/gate-publish.sh (Lars sin port: commit på main,
# versjonsbump, deploy) gjer dette berre det som trengst for å prøve motoren
# i appen utan å røre andre utviklarar sitt arbeid:
#
#   1. eksporterer engines/<run>-nn.pt rett inn i <app>/engines/<run>.js
#      (+ .weights.json) — same mal og reglar som i sahkku-ai
#   2. køyrer app-en sin eigen S-UCI-test (tests/suci.test.js) mot motoren
#   3. legg motoren i engines/engines.json — IKKJE som standardmotor
#   4. commitar på den greina app-repoet står på (nektar på main/master)
#
# Ingen push, ingen versjonsbump, ingen deploy: det høyrer til samanslåinga.
#
#   tools/app-add-engine.sh blanka7
#   tools/app-add-engine.sh blanka7 --turn-search --note "…"
#   SAHKKU_APP=~/src/snart-sahkku tools/app-add-engine.sh blanka7
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

die() { printf '\033[31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
say() { printf '\033[36m▸\033[0m %s\n' "$*"; }

[ $# -ge 1 ] || die "usage: tools/app-add-engine.sh <run> [--name NAME] [--turn-search] [--note TEXT] [--app DIR]"
RUN="$1"; shift
NAME=$(echo "$RUN" | sed -E 's/^([a-z]+)([0-9]+)$/\1.\2/' | tr '[:lower:]' '[:upper:]')   # blanka7 -> BLANKA.7
TS=""
NOTE=""
APP="${SAHKKU_APP:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --name)        NAME="$2"; shift 2 ;;
    --turn-search) TS="--turn-search"; shift ;;
    --note)        NOTE="$2"; shift 2 ;;
    --app)         APP="$2"; shift 2 ;;
    *) die "unknown argument: $1" ;;
  esac
done
if [ -z "$APP" ]; then
  for d in ../snart-sahkku ../SnartSahkku; do [ -f "$d/engines/engines.json" ] && { APP="$d"; break; }; done
fi
[ -n "$APP" ] && [ -f "$APP/engines/engines.json" ] || die "cannot find the app repo (set SAHKKU_APP or --app)"
APP=$(cd "$APP" && pwd)

PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
CK="engines/${RUN}-nn.pt"
[ -f "$CK" ] || die "$CK missing — train/export the run first (or git pull)"

BR=$(git -C "$APP" rev-parse --abbrev-ref HEAD)
case "$BR" in
  main|master|HEAD) die "the app repo is on '$BR' — switch to your own branch first (git -C $APP switch -c <branch>)" ;;
esac
if [ -n "$(git -C "$APP" status --porcelain)" ]; then
  die "the app repo has uncommitted changes — commit or stash them first"
fi
say "app: $APP (branch $BR)"

say "export $CK -> $APP/engines/$RUN.js ($NAME${TS:+, TurnSearch on})"
"$PY" -m sahkku_ai.export --net "$CK" --out "$APP/engines/$RUN" --name "$NAME" $TS >/dev/null
rm -f "$APP/engines/$RUN.pt"      # sjekkpunktet høyrer til sahkku-ai, ikkje appen

say "S-UCI test (the app's own tests/suci.test.js)"
( cd "$APP" && SAHKKU_ENGINE="node engines/$RUN.js" node tests/suci.test.js ) | tail -1

if [ -z "$NOTE" ] && [ -f "runs/${RUN}_bench.txt" ]; then
  NOTE=$(grep -E "^===|A-poengsum" "runs/${RUN}_bench.txt" \
         | sed -E 's/^=== [^ ]+ (.*) vs FLOKK L3 ===$/\1:/; s/^ *A-poengsum: ([0-9.]+ %).*/\1;/' \
         | tr '\n' ' ' | sed 's/; *$//')
  NOTE="Mot klassisk CPU nivå 3 (n=40 per linje): $NOTE"
fi
"$PY" - "$APP/engines/engines.json" "$RUN" "$NAME" "$NOTE" "$TS" <<'PY'
import datetime, json, pathlib, sys
p, eid, name, note, ts = pathlib.Path(sys.argv[1]), *sys.argv[2:6]
m = json.loads(p.read_text())
lagd = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
entry = {"id": eid, "name": name, "type": "nn", "script": f"engines/{eid}.js",
         "weights": f"engines/{eid}.weights.json", "lookahead": 4, "lagd": lagd,
         "note": f"Leggje ut {lagd} · Trena {eid} (sahkku-ai)"
                 + (", tursøk på" if ts else "") + (f" — {note}" if note else "")
                 + ". Ikkje standardmotor."}
m["engines"] = [e for e in m["engines"] if e["id"] != eid] + [entry]
p.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n")
PY

git -C "$APP" add "engines/$RUN.js" "engines/$RUN.weights.json" engines/engines.json
git -C "$APP" commit -q -m "Legg til $NAME (ikkje standardmotor)

Eksportert frå sahkku-ai $CK ($(git rev-parse --short HEAD))${TS:+ med tursøk på}.
${NOTE}"
say "committed on $BR: $(git -C "$APP" log --oneline -1)"
say "not pushed, no version bump, no deploy"
