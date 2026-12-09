# sáhkku-ai — nevral S-UCI-motor og treningsramverk for sáhkku

Et treningsramverk for **Lágesvuotna-sáhkku** (AlphaZero-aktig: sjølvspel →
policy/value-nett → eksport) og den ferdige motoren det gir:
`engines/sahkku-nn.js`, en **S-UCI 1.0**-motor som kjører på rein JavaScript
(Node 18+ *og* i nettleseren) uten npm-avhengigheter.

Motoren dømmer etter **nøyaktig samme regler som SnartSáhkku-PWA-en**:
regelfilene `js/engine.js` + `js/fen.js` blir *injisert* i motoren ved eksport
(`vendor/` er verbatim-kopier). Ingen avskrevet regelkopi, ingen drift.

**Repoet er sjølvforsynt:** trenings- og benkedrift treng IKKJE ein
SnartSahkku-checkout — alt appen har av reglar, FLOKK-CPU (via
`vendor/sahkku-ref.js`), SPG-skriveren og den ekte S-UCI-GUI-testen
(`vendor/tests/suci.test.js`) ligg synka i `vendor/`
(`./scripts/sync_vendor.sh` oppdaterer etter regelendringar i appen).
Den einaste koplinga som står att er *publiseringa*: å legge ein motor i
PWA-en sin `engines.json` og deploye (porten gjer det) — det høyrer appen til.

- Protokoll: [`docs/SAHKKU-UCI.md`](../SnartSahkku/docs/SAHKKU-UCI.md) i SnartSahkku
- Spilleregler: [sahkku.no/docs](https://sahkku.no/docs)

**Verifisert** (kjørt, ikke påstått — `./tests/run_all.sh`):

| test | resultat |
|---|---|
| terningreglane (`tests/test_rules.py`) | **33 sjekkar**: X vekkjer berre, omkast berre når X er ubrukeleg, X > III > II, resten tapt |
| regelparitet Python ↔ JS (`tests/fuzz_parity.py`, 300 parti) | **14 483 trekkpunkt, 0 avvik** (pool + FEN + trekkutførelse) |
| nettparitet PyTorch ↔ rein JS (`tests/test_net_parity.py`) | **25 posisjoner**, Δpolicy/Δvalue < 1e-2 |
| nettlesar-stien (`tests/test_browser_path.js`) | modulen laster uten Node-globaler, Δ ≤ 5e-6 |
| S-UCI/GUI-testen til SnartSahkku (heilt parti) | **31 pass, 0 fail** |
| GPU-trening på Tesla P100 (cc 6.0) | sjølvspel + trening + eksport + styrkemåling, fleire syklusar (sjå «Resultater») |

```
         .spg-samlinger ─┐
                         ├─→ .npz-shards ─→ PyTorch-nett (GPU) ─→ checkpoint .pt
  sjølvspel (GPU) ───────┘                                          │
                                                                    ▼
                                        engines/sahkku-nn.js  ◀── eksport
                                        (+ vekter, + injiserte regler)
                                                    │
                                                    ▼
                                       S-UCI-GUI / SnartSahkku-testkit
```

## Spillereglene (terningane)

Kortversjonen som motoren implementerer — og som er køyrbar som test i
`tests/test_rules.py` (58 sjekkar):

1. **X er eit 1-tal.** Ho vekkjer éi inaktiv brikke (soldat eller dronning —
   flyttet er ein del av vekkinga) **og** flyttar ei utløyst brikke eitt steg:
   soldat framover i tallsyklusen, dronning og konge eitt steg langs syklusen.
2. **X kan alltid kastast om** — bortsett frå når aktivering er det einaste du
   kan gjere (inga brikker er utløyste). Elles kunne ein spelar som aldri
   aktiverer noko blokkere spelet for alltid. Etter eit omkast gjeld vanlege
   reglar, òg om det nye fjeset òg er ein X.
3. **Rekkjefylgja er X > III > II.** Blanke fjes er brukte med ein gong.
4. **Kan du ikkje flytte den aktive terningen, mistar du resten.** Får du III
   og II og ikkje kan flytte III, vert II ikkje spelt — turen sluttar.
5. **Konge og dronning går langs tallsyklusen** (åttetalet), begge vegar, og
   kan hoppe over brikker. **Kongen slår ut** fiendtlege soldatar og dronninga
   (tek han dronninga, vinn han), men landar aldri på eigne eller uutløyste
   brikker.
6. **Nesseby** (valfri): kongen kan ikkje kaprast ved landing før nokon har
   nådd motstandarens heimrad; den fyrste soldaten som når dit kaprar kongen.

X, III og II er elles 1, 3 og 2 steg. Vinst: fiendens dronning er slått ut,
eller alle fiendens soldatar er borte.

## Innhold

| fil | innhold |
|---|---|
| `sahkku_ai/engine.py` | ren Python-port av regelmotoren (paritetsverifisert) |
| `sahkku_ai/fen.py` | S-UCI-FEN: `to_fen` / `from_fen` |
| `sahkku_ai/spg.py` | SPG 1.0-leser → avspilling på motoren |
| `sahkku_ai/features.py` | 16 plan à 3×15 + 10 globale tall; aksjonsrom 8282 |
| `sahkku_ai/model.py` | PyTorch-nett (conv-trunk + resblokker, policy-/value-hode) |
| `sahkku_ai/selfplay.py` | sjølvspel på GPU med batcha utspillinger |
| `sahkku_ai/train.py` | treningsløkka (policy-CE + value-MSE, cosine LR, checkpointing) |
| `sahkku_ai/data.py` | SPG/sjølvspel → trening-shards |
| `sahkku_ai/export.py` | checkpoint → `engines/sahkku-nn.js` + vekter (JSON) |
| `sahkku_ai/pipeline.py` | heile løkka i én kommando |
| `engines/sahkku-nn.js` | den ferdige S-UCI-motoren (regler + nett, rein JS) |
| `engines/sahkku-nn.pt` | checkpointet motoren vart eksportert frå (same nett som vektene) |
| `engines/runner_template.js` | malen eksporten fyller inn regler/vekter i |
| `tools/eval_match.js` | styrkemåling: to motorer mot hverandre, JS-dommer |
| `tools/parity_probe.js` | JS-siden av regelpariteten |
| `tests/` | `run_all.sh` + de fem testsuitene |

## Krav

- **Python 3.10+** med PyTorch (CUDA-bygg hvis du vil trene på GPU) og numpy
- **Node 18+** (motoren, testene og styrkemålingen)

```sh
git clone git@github.com:larsnygard/sahkku-ai.git && cd sahkku-ai
python -m venv .venv
.venv/bin/pip install --upgrade pip
# GPU (CUDA 12.x; P100/cc 6.0 er dekket av cu126-hjulet):
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
# eller CPU-berre:
# .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy
```

`vendor/` er allereie synka og ligg i git — treningsboksen treng berre
`git clone + .venv`. Vill du oppdatere reglane frå ein app-checkout:

```sh
./scripts/sync_vendor.sh ../SnartSahkku    # reglar + FLOKK + SPG + suci.test
```

## Kjør alt i én kommando

```sh
.venv/bin/python -m sahkku_ai.pipeline \
    --run r1 --cycles 4 --games 600 --workers 4 --rollouts 8 \
    --steps 600 --batch 256 --lr 1.5e-3 \
    --ch 64 --blocks 6 --fc 128 \
    --device cuda --eval-games 20
```

Hver syklus gjør: **sjølvspel → trening (gjenopptak) → eksport → styrkemåling**,
og skriver `runs/r1/training_log.jsonl` + `runs/r1/eval_c<N>.txt`. Sykluser som
alt er kjørt hoppes over, så kommandoen kan avbrytes og startes igjen:

```sh
# hald fram der du slapp (startar frå checkpoints/r1/c<N-1>.pt)
.venv/bin/python -m sahkku_ai.pipeline --run r1 --start-cycle 5 --cycles 8 ...
```

Ferdig produkt: `engines/sahkku-nn.js` + `.weights.json` + `.pt` (same nett, tre deler).
Vil du ha det steg for steg (lettere å feilsøke), er det de fem avsnittene under.

---

## 1. Treningsdata fra SPG (valgfritt, men anbefalt)

SPG er notasjonsformatet til SnartSahkku (`docs/SPG.md`). Hver spilte brikke blir
ett treningspunkt: stilling → menneskets trekk (soft policy-mål: 0.9 på trekket,
0.1 fordelt på resten av den lovlige poolen) + partresultatet som value-mål.

```sh
.venv/bin/python -c "
from sahkku_ai.data import dataset_from_spg
dataset_from_spg('sti/til/spg-samling', 'data/spg_shard.npz')"
# SPG-filer: 1 fila, 0 hoppa over, 22 prøver
# SPG -> data/spg_shard.npz: 22 prøver
```

Partier som ikke kan spilles opp igjen på motoren (`strict=True`) hoppes over —
det skal ikke skje, siden motoren er paritetsverifisert mot JS.

## 2. Sjølvspel

Nettet spiller mot seg selv; hver beslutning blir ett treningspunkt.

```sh
.venv/bin/python -m sahkku_ai.selfplay \
    --net checkpoints/r1/init.pt --outdir runs/r1/cycle1 \
    --games 600 --workers 4 --rollouts 8 --device cuda
```

- **`--workers`** = parallelle prosesser, hver med eget nett på GPU (~330 MB).
  Bruker *spawn*, ikke fork (CUDA kan ikke re-initialiseres etter fork).
- **`--rollouts`** = antall utspillinger per beslutning. Hver utspilling er et
  helt parti fra den ene rotaksjonen, batcha over GPU-en (én forward per ply
  for alle utspillingene samtidig).
- Policy-målet er **utfallsvektet**, ikke bare netttes egen prior:
  `π[a] ∝ (n[a] + prior_eps·N·prior[a]) · exp(q[a]/tau_q)`, der `q[a]` er
  middelutfall (rotspillerens syn) for aksjon `a` i utspillingene. Uten denne
  vektingen blir målet bare netttes egen prior renormalisert (selvdistillasjon
  som aldri kan bli sterkere). Skru med `--prior-eps` og `--tau-q`.
- Aksjoner som **avgjør partiet** (dronning/kongekapring, utryddelse) får
  utfall ±1 direkte — de er de skarpeste målene i datasettet.

Målt på P100 med 64×6-nettet: **~13 parti/minutt per arbeider**, ~24 prøver per
parti, ~330 MB VRAM per arbeider.

## 3. Trening

```sh
.venv/bin/python -m sahkku_ai.train \
    --run r1_c1 --shards 'runs/r1/cycle1/*.npz data/spg_shard.npz' \
    --steps 600 --batch 256 --lr 1.5e-3 --device cuda
# device: Tesla P100-PCIE-16GB (cc 6.0, torch 2.14.1+cu126, fp32)
# steg 300/600  tap 2.28 (pol 1.70 verd 0.57)  lr 1.00e-03  8s
#   VAL: policy-xent 1.9036  verd-MSE 0.6271
# trening ferdig på 15s → checkpoints/r1_c1/latest.pt
```

- **Tap:** maskert policy-kryssentropi mot `π` (kun lovlige aksjoner) +
  MSE på value.
- **Gjenopptak:** `--init checkpoints/r1/latest.pt` laster vektene og
  fortsetter (meta følger med: `step`, `samples`, `best_val`, `history`).
- **Ingen AMP.** P100 er compute capability 6.0; fp16-konvolusjoner er
  halvferdige der, og fp32 holder treningen numerisk i takt med JS-eksporten
  (som også regner fp32).
- Sjekkpunkter: `checkpoints/<run>/step<N>.pt`, `latest.pt`, `best.pt`.

Sjekk at læringa faktisk når parametrane (overfit-test på 22 SPG-prøver — tapet
skal lande på entropien til målet, ~0.37, ikke over):

```sh
.venv/bin/python -m sahkku_ai.train --run overfit --shards data/spg_shard.npz \
    --steps 800 --batch 22 --lr 3e-3 --device cuda
# steg 800/800  tap 0.3726 (pol 0.3726 verd 0.0000)   <- H(π) ≈ 0.37
```

## 4. Eksport til S-UCI-motoren

```sh
.venv/bin/python -m sahkku_ai.export \
    --net checkpoints/ail01/c9.pt --out engines/sahkku-nn
# eksport: engines/sahkku-nn.js + engines/sahkku-nn.weights.json + engines/sahkku-nn.pt
```

Eksporten gjør fire ting:

0. kopierer checkpointet til `engines/sahkku-nn.pt`, så JS-kode, vekter og
   kjeldenett alltid hører sammen (og en fersk klone kan kjøre nettparitetstesten);
1. alle tensorer → **base64 float32** (én per tensor, med shapes) i `.weights.json`;
2. `engines/runner_template.js` får `vendor/engine.js` + `vendor/fen.js`
   **injisert** (§RULES§/§FEN§-markørene) — samme regler som PWA-en;
3. den ferdige fila skriver nettets graf i rein JS (conv, batchnorm, relu,
   linear, tanh — samme rekkefølge som `model.py`).

Motoren kan kjøres med en gang:

```sh
printf 'uci\nisready\nposition startpos\ndiceroll X 2 _\ngo\nquit\n' | node engines/sahkku-nn.js
# id name SahkkuNN 1.0
# id author sahkku-ai (PyTorch -> JS export)
# option name Debug type check default false
# option name Lookahead type spin default 4 min 0 max 12
# uciok
# readyok
# info movepool O1-O2
# info movepool L2-M2
# info movepool L2-K2
# bestmove L2-K2
```

### Søkefeil som gjorde netta slag-blinde (retta 2026-10-27)

`mcts.py` krediterte ikkje avgjorte løv. Eit trekk som vinn med ein gong —
konge- eller dronningkapsel — fekk verdien sett, men vart aldri ført oppover,
so forelderen sin `N`/`W` stod på 0; og eit ferdig born vart hoppa over i
seleksjonen, so søket gjekk attende til eit roleg trekk. Følgja: policy-måla
AIL0.3–0.5 vart trena på lærte netta å **unngå** slag. Målt i eit verkeleg
parti: 197 lovlege slag, 30 spela (2 av 20 konge-, 4 av 53 dronningkapslar).
Med eit heilt nøytralt stub-nett tek søket no kapselen (π 0,76–0,88);
`tests/test_mcts_capture.py` pinnar det over alle tre terningverdiane.

Motoren i nettlesaren er òg retta: kandidatane i lookaheaden var berre dei
k beste etter policy, so eit vinnande slag kunne hamne utanfor. No vert alle
lovlege slag alltid vurderte (målt 32,5 % → 42,5 % slag tekne på 40
stillingar frå det uavgjorte partiet).

### AIL0.7: doktrinen som inndata — kva som virka og kva som ikkje gjorde det

Fem nye globale trekk (N_GLOBAL 10 → 15): `king_mine`, `king_theirs`,
`king_exposure` (1 − avstand/14 til næraste fiende), `queen_risk` (dronninga
kan takast no) og `opp_usable` (P(motstandaren får nytte noko i neste kast),
frå ein tabell over dei 64 kasta: 1 fjes 57.8 %, 2 fjes 87.5 %, 3 fjes 98.4 %).

Sidan dei globale tala ligg SIST i inngangsvektoren, vart AIL0.6-vektene
*utvida* med nullkolonnar (`tools/expand_net.py`) — det nye nettet er
matematisk identisk med AIL0.6 ved steg 0, so alt som endrar seg er lært.

Målt, 6–8 sjølvspelparti før og etter:

| mål | AIL0.6 | AIL0.7 | dom |
|---|---|---|---|
| styrke mot AIL0.6 | — | **77.5 %** (31–9) | klart sterkare |
| styrke mot klassisk L3 | 85.0 % | 82.5 % (33–7) | innanfor feilmarginen (±11 pp ved n=40) |
| tvungne pass UTAN konge, per parti | 7.7 | **5.0** | betra: bufferen vert halden |
| kongens avstand til næraste fiende | 1.9 | **1.6** | **ikkje nådd** — han går framleis fram |
| dronningar utløyste ved slutt | 2 | 2 | uendra (alt konservativt) |

Så: nettet lærte *følgja* av doktrinen (ikkje verte sett i tvang), men ikkje
*sjølve regelen* (hald kongen attende). Det er ein ærleg delvis siger, og
kongetala er små (6–8 parti) — sjå `docs/AIL07-PLAN.md` for akseptansekriteria.

### NAIS.1: Nesseby kan trenast, og kva det kosta/kjøpte

Nesseby fanst berre i JS-dommaren; Python-motoren hadde ingen regel. No er han
portert (State.nesseby, can_land nektar landing på uaktivert konge, fyrste
soldat på motstandarens heimrad kaprar han), og `g[15]` i trekka seier kva
regelmodus stillinga er i — so EITT nett kan spele båe variantane.

Målt på NAIS.1 (50 % Nesseby-parti, éi side aggressiv, 4 timar):

| | |
|---|---|
| mot AIL0.10, vanlege reglar (n=40) | **62.5 %** |
| mot klassisk nivå 3 (n=40) | 92.5 % (AIL0.10: 96.7 % — innanfor feilmarginen) |
| mot AIL0.10, **Nesseby** (n=30) | 50.0 % — ingen målt vinst av varianttreninga |

**Sideasymmetri under Nesseby:** Giera-setet vann 22 av 30 parti, medan
tilfeldig spel under same regel gjev Menn 57 %. Regelen er altso ikkje skeiv
(båe sider treng 16–30 steg til motstandarens heimrad, median 23), men netta
spelar Menn-sida dårleg i varianten.

**NAIS.2 (100 % Nesseby) svara på det:** asymmetrien forsvann (10–5 / 9–6 mot
NAIS.1, og kongen vart kapra av Menn i 47,1 % av 983 treningsparti mot 0 av 4
før), og vinsten kom: **63,3 % mot NAIS.1** i varianten — mot 50 % då berre
halve dietten var Nesseby. Standardstyrken steig òg (95,0 % mot L3 mot 92,5 %),
so specialisering kosta ingenting her. Sluttspela skil seg: 9 av 30 parti enda
på utryddelse, 21 på dronning.

Nesseby endrar òg sluttspela: i 5 sjølvspelparti enda **3 av 5 på utryddelse**
(mot nesten alltid dronningkapsel i vanleg spel), og kongen vart kapra i alle 5.

### NAIS.3: kva to menneskeparti lærte — og kva dei kosta

Dei to partia der Lars slo NAIS.2 vart blanda inn som treningsgrunnlag:
`--human-games … --human-weight 0.12`. Policy-målet kom berre frå vinnaren
sine trekk; taparsida sine stillingar fekk jamn fordeling og verdi −1, so
nettet skulle lære kvar det var tapt utan å lære dei tapande trekka.

**Det konkrete stupet vart lært.** På stillinga der NAIS.2 hengde dronninga
(parti 1, trekk 196) gjekk sannsynet for det tapande trekket frå **0,648 til
0,325**, og verdien nettet gav stillinga frå −0,62 til **−0,96**. Målt med
`tools/human_probe.py`, som er tre sekundars arbeid mot benken sine to timar.

**Men nettet vart svakare.** 26,7 % mot NAIS.2 i Nesseby (8–22, n=30) og
90,0 % mot klassisk nivå 3 (NAIS.2: 95,0 %). Doseringa var feil, ikkje idéen:
339 stillingar frå to tapte parti, halvparten med verdi −1, i 12 % av KVAR
minibatch i 1400 steg lærte nettet «Koner i midtspelet er tapt» som ein
generell prior. Signatur å kjenne att: proben viser at leksa sit, medan
benken fell. Difor står NAIS.3 i menyen som «NAIS.3 (eksperiment)» med tala
sine, og NAIS.2 er framleis standard. Neste forsøk skal ha vekt ≤0,05 og
anten berre verdimål eller spegla parti so verdihovudet ikkje får skakke.

### Loddrett gang er nytt — eldre nett kann ikkje bruke det

Konge og dronning fekk rett opp/ned-gang 2026-10-27. AIL0.5 og eldre er
trena **før** det, so policyen deira legg nesten null vekt på loddrette
trekk (målt: 746 lovlege, 2 spela i eitt parti). Fyrst eit nett trena etter
regelendringa kan bruke dei — søket utforskar alle lovlege trekk, so måla
for eit nytt nett inneheld dei.

### Motorvalg

| option | type | default | betydning |
|---|---|---|---|
| `Debug` | check | false | `info string` med verdi per trekk |
| `Lookahead` | spin 0–12 | **4** | 1-ply verdilookahead over de k+1 beste policy-trekkene |
| `Deep` | spin 0–4 | 0 | 2-ply: hvert kandidattrekk scores med det **verste** motstanderen kan gjøre mot oss blant hans m beste svar. Koster ~2× per trekk (målt 1,05 s → 1,68 s med m=2). **Målt dårligere: 20 % (6–24) mot samme vekter uten Deep**, så den er av som standard — verdinettet er for svakt til å bære minimax, og pessimismen gjør spillet passivt. Beholdt som option for forsøk med sterkere verdinett. |
| `TurnSearch` | check | false (`export --turn-search` gjer det til true) | søk over **heile turen** (X + III + II): alle trekkfølgjer, policy-ordna med breidd `TurnWidth`, slag alltid med; sluttstillinga (motstandaren skal kaste) vert verdsett av verdinettet. Krev eit nett trena med `--roll-samples` — med eldre nett (BLANKA.3) gav det ingen gevinst (1/40 mot 3/40 mot FLOKK L3 klassisk) |
| `TurnWidth` | string | `8,4,3` | breidd per trekk i turen |
| `TurnNodes` | spin 20–20000 | 400 | tak på nett-evalueringar per trekk |
| `TurnOpp` | spin 0–12 | 0 | for dei N beste turane: snitt over motstandaren sine 20 kastklassar (grådig svar). Dyrt (~80 evalueringar per kandidat) |

Forward-passet i JS fald BatchNorm inn i konvolusjonane ved lasting og køyrer
ei greinlaus indre løkke: **66 → 13 ms** per evaluering for 64×6 (M2 Pro,
Node), Δpolicy < 1e-5 mot den gamle koden.

`Lookahead` er ikke pynt: verdinettet blir trent, men policy-hodet alene bruker
det ikke. Med `k=4` spilles de fem beste policy-trekkene på en klon av den ekte
tilstanden, og barnestillingen verdsettes av verdinettet (med fortegn for hvem
som trekker) — motoren velger aksjonen med best *verdi* i stedet for best
*logit*. Målt med **samme vekter**:

```
node tools/eval_match.js "node engines/sahkku-nn.js" "node engines/sahkku-nn.js" 30 77
  (EVAL_SETOPT_A=Lookahead=4, EVAL_SETOPT_B=Lookahead=0)
SUM: A=25  B=5   A-poengsum: 83.3 %
```

`k=0` gir momentmotoren (rein policy), `k=8` ga samme styrke som `k=4` men dobbel
tid. Kostnad per trekk i rein JS (Node, 11 lovlige trekk i stillinga):

| Lookahead | ms/trekk |
|---|---|
| 0 (rein policy) | 117 |
| **4 (levert)** | **623** |
| 8 | 1030 |

Uten lookahead er nettet selv begrensningen (15 ms for 32×2, 76 ms for 64×4,
109 ms for 64×6, 238 ms for 96×6).

## 5. Styrkemåling

`tools/eval_match.js` spiller to S-UCI-motorer mot hverandre med **JS-dommeren
som referent**: den kaster terningene, kontrollerer hvert `bestmove` mot den
lovlige poolen, bruker `reroll`/`pass` etter reglene og bytter side på A hvert
parti (sáhkku er asymmetrisk).

```sh
node tools/eval_match.js "node engines/sahkku-nn.js" \
                         "node vendor/sahkku-ref.js" 20 41
# parti 1 [A=Menn]: B (Giera) 33 halvtrekk {dronning}
# ...
# SUM: A=7  B=13  uavgjort=0  av 20  (82 s)
#   A som Menn: 1-9
#   A som Giera: 6-4
#   A-poengsum: 35.0 %  (seier=1, uavgjort=0,5)
```

Motorvalg settes med miljøvariabler (standard: begge motorer):

```sh
EVAL_SETOPT="Level=1"  node tools/eval_match.js …     # begge
EVAL_SETOPT_A="Lookahead=0" node tools/eval_match.js … # berre A
```

### Resultater (målt, ikke ønsketenkning)

Motstander: referansemotoren `engines/sahkku-ref.js`. Nivå 2 = grådig med ±125
støy (hver kjøring er derfor et nytt utvalg), nivå 3 = deterministisk grådig.
Kalibrering mot nivå 1 (uniformt tilfeldig), 20 parti hver: **L2 85 %**,
**L3 95 %** — altså ligger et tilfeldig nett på ~15 % mot L2.

| modell | data | val-xent | mot ref L2 | mot sin forgjengar |
|---|---|---|---|---|
| **AIL0.1** (`ail01/c9.pt`) | 9 sykl. / 120 093 prøver | 0.957 | 26.7 % (8–22, n=30) | — |
| **AIL0.2** (`ail02/c12.pt`) | 12 sykl. / 152 351 prøver | **0.840** | 16.7 % (5–25, n=30) | 46.7 % (14–16, n=30) |
| **AIL0.3** (`ail03/c3.pt`, MCTS-mål 25 sims) | 3 sykl. / 156 632 prøver | 1.441\* | **30.0 %** (9–21, n=30) · **22.5 % mot L3** (9–31, n=40) | 40.0 % (12–18) mot AIL0.2 |
| **AIL0.4** (`ail04/c8.pt`, trena MOT klassisk L3, MCTS-mål, nye globale trekk) | 8 sykl. / 91 934 prøver | 0.772 | **27.5 % mot L3** (11–29, n=40) · 25 % som Menn / 30 % som Giera | — |
| **AIL0.5 blokk 1** (`ail05/c6.pt`, held fram mot L3) | 6 sykl. til | 0.842 | **42.5 % mot L3** (17–23, n=40) · 30 % Menn / **55 % Giera** | — |
| **AIL0.5** (`ail05/c12.pt`, 12 sykl. mot L3, lr 4e-4 + vindauge 3) | 12 sykl. / 219 312 prøver | **0.7705** | **50.0 % mot L3** (20–20, n=40) · 11–9 Menn / 9–11 Giera | — |
| **AIL0.6** (`ail06/c6.pt`, sjølvspel med «sein dronning»-handikap, 2 t, retta søk) | 6 sykl. / 255 735 prøver | 1.221 | **85.0 % mot L3** (34–6, n=40) · **80.0 % mot AIL0.5** (32–8) | 17–3 / 17–3 mot L3 |
| **AIL0.7** (`ail07/c6.pt`, kongedoktrine + terningtrekk som inndata, 4 t, 45 sims) | 6 sykl. / 228 024 prøver | 1.195 | **77.5 % mot AIL0.6** (31–9) · 82.5 % mot L3 (33–7) | 17–3 / 16–4 mot L3 |
| **AIL0.8** (`ail08/c1.pt`, materialklausa i sjølvspelet, 1 syklus) | 1 sykl. / 47 878 prøver | 1.157 | **70.0 % mot AIL0.7** (21–9) · 90.0 % mot L3 (27–3, n=30) | 14–1 / 13–2 mot L3 |
| **AIL0.9** (`ail09/c3.pt`, 3 syklusar oppå AIL0.8) | 3 sykl. / 147 963 prøver | **1.085** | **55.0 % mot AIL0.8** (22–18, n=40) · **97.5 % mot L3** (39–1) | 20–0 / 19–1 mot L3 |
| **AIL0.10** (`ail10/latest.pt`, 1 syklus på RTX 3070) | 1 sykl. / 200 parti | — | **60.0 % mot AIL0.9** (18–12, n=30) · 96.7 % mot L3 (29–1, n=30) | 15–0 / 14–1 mot L3 |
| **NAIS.1** (`nais1/c4.pt`, ny serie: 50 % Nesseby + aggressiv side, 4 t) | 4 sykl. / 247 409 prøver | **0.992** | **62.5 % mot AIL0.10** (25–15, n=40) · 92.5 % mot L3 (37–3) · 50 % mot AIL0.10 under Nesseby (15–15) | 13–7 / 12–8 mot AIL0.10 |
| **NAIS.2** (`nais2/c4.pt`, Nesseby 100 %, 4 t) | 4 sykl. / 253 737 prøver | **0.9705** | **63.3 % mot NAIS.1 under Nesseby** (19–11, n=30) · 95.0 % mot L3 (38–2) | 10–5 / 9–6 mot NAIS.1 (Nesseby) |
| **NAIS.3** (`nais3/c2.pt`, 1 t: NAIS.2 + 2 menneskeparti, 12 % av kvar batch) | 2 sykl. / 102 697 prøver | 0.9802 | **26.7 % mot NAIS.2 under Nesseby** (8–22, n=30) · 90.0 % mot L3 | ikkje tilrådd — sjå nedanfor |
| **NAIS.4** (`nais4/c2.pt`, 2 sykl. à 400 parti på RTX 3070 Ti, Nesseby 100 % + aggressiv side) | 2 sykl. / 214 994 prøver | — | **63.3 % mot NAIS.2 under Nesseby** (19–11, n=30) · **100 % mot L3** (40–0) | 10–5 / 9–6 mot NAIS.2 |
| **NAIS.5** (`nais5/c11.pt`, 11 sykl. à ~80 parti oppå NAIS.4, 235 190 prøver, 3070 Ti) | 11 sykl. | — | **76.7 % mot NAIS.4 under Nesseby** (23–7, n=30) · 97.5 % mot L3 (39–1) | 14–1 / 9–6 mot NAIS.4 (skeiv) |
| referanse: `Lookahead=4` mot `Lookahead=0`, same vekter | — | — | — | 85 % (17–3) |

\* AIL0.3 sitt tap er ikkje samanliknbart: MCTS-π er mjukare (vitjingstal
fordelt på fleire trekk), so kryssentropien *må* bli høgre. Verdi-MSE (0.06) er
heller ikkje samanliknbar — 88 % av partia når ply-taket, so målet er då
søkets eige anslag. Berre hovud-mot-hovud-tal er meiningsfulle her.

**AIL0.4 — endeleg eit grep som monnar, men ikkje nok.** Ho er trena *mot*
klassisk CPU nivå 3 (ikkje mot seg sjølv), med MCTS-mål, og med dei globale
tala endra: `g[3]/g[4]` tel **utløyste** soldatar (ei brikke som står heime er
trygg og gjev ingen mobilitet) og alle globale tal er POV-relative. Målt mot
same benk som AIL0.3: **27,5 % mot 22,5 %** — og sideskeivheita er borte
(25 % som Menn / 30 % som Giera, mot 15/30 før). Framleis tapande mot L3,
men den eine av to kjende veikskapar (sideskeivheita) er retta, og tapet er
no mindre enn feilmarginen på benken.

**Tre modellar, ~430 000 prøver, ingen målbar styrkeauke.** AIL0.3 får 30 %
mot referansen (AIL0.1: 26.7 %, AIL0.2: 16.7 %) men taper 40–60 mot AIL0.2
innbyrdes. Alle tala ligg i eit band der n=30 gjev ±11 prosentpoeng, so
skilnadene er ikkje avgjorde — men *ingen* av dei tre skil seg klart ut.
Det som faktisk ville avgjere det er fleire parti per benk (n≥100), ikkje
fleire treningsrundar.

**To timar meir av same metode gav betre tap og *inga* styrke.** AIL0.2 spår
si eiga spelargrein betre (0.957 → 0.840) men taper mot AIL0.1 (46,7 %) og
gjer det dårlegare mot den grådige referansen (16,7 % mot 26,7 %). Det er
den same diagnosen som tidlegare: måla kjem frå 8 tilfeldige utspelingar av
nettet sjølv, so meir trening finpussar vanane i staden for å lære noko nytt.
Betre mål — søk, ikkje fleire timar — er vegen vidare; AIL0.3 er det forsøket.

Treningskurva: val policy-xent **1.144 → 0.957** (value-MSE 0.83 → 0.57) over
ni syklusar — jamn framgang, ingen kollisjon. Styrken mot den grådige
referansemotoren er derimot *flat* (~27 %) samanlikna med den førre modellen,
så auken i tap ligg i kalibrering, ikkje i spelestyrke enno.

Dronning-aktivering (60 parti med AIL0.1): median utløyst **trekk 3** for båe
sider, og den som utløyser fyrst vinn 54 % — altså aktiverer nettet så tidleg
det kan og vinn ingenting målbart på å vere fyrst. No kan det i det minste
*sjå* skilnaden (før var flagget konstant).

Sideskillet er tydelig: som Menn 13 % (2–13), som Giera 40 % (6–9). Nettet ser
absolutte posisjoner (ingen speiling), så det må lære hver side for seg — med
halvparten av dataene til hver.

Treningsløkka per syklus (500 parti, 8 arbeidere, 800 steg):

| syklus | nye prøver | policy-xent (val) | value-MSE (val) |
|---|---|---|---|
| 1 | 12 799 | 0.971 | 0.696 |
| 2 | 13 748 | 0.962 | 0.615 |
| 3 | 12 416 | 0.965 | 0.680 |

**Les dette riktig:** rammeverket lærer og spiller gjenkjennelig sáhkku — det
tar dronninger, slår referansen av og til, og vinner 85 % mot sin egen
policy-only-tvilling — men det er ikke *sterkt*: 27 % mot en grådig heuristikk
er et stykke under «god motstander». Lookahead er den enkeltendringen som gir
mest (85 % mot seg selv uten), og den koster ~0,5 s per trekk. Se
«Begrensninger» nederst.

## MCTS (`--sims N`)

`sahkku_ai/mcts.py` er eit bladbunta PUCT-søk som erstattar utspelingane når
`--sims N` er sett (0 = dagens løype).

**Designet, og kvifor:**

* **Terningane er ikkje sjansjenodar i treet.** Turen sine terningar er kjende,
  og eit trekk som avsluttar turen er eit *løv* som verdsettast av verdinettet —
  det ukjende neste kastet ligg dermed implisitt i verdien, og treet slepp
  expectimax over 4³ terningar.
* **Verdi, ikkje utspelingar.** Løv vert skorne av verdinettet, so eit 25-sims
  søk kostar ~25 forward i staden for 8 utspelingar à ~52 ply.
* **Bladbunta løv med PUCT** (`c_puct`, Dirichlet-støy ved rot), og forteiknet
  vert snutt når *sida* skiftar — ikkje for kvar ply, sidan same spelar gjer
  opptil tre trekk i ein tur.
* **Verdimålet er partiresultatet** (AlphaZero-konvensjonen), ikkje søkets eige
  verdianslag. Er partiet ikkje avgjort (ply-taket), vert søkeverdien brukt.

**Tre ting som kosta ein køyring kvar:**

1. **Å søkje på `reroll` er meiningslaust** — ho er ei null-handling som kastar
   terningane på nytt utanfor treet, og ho fekk 86 % av vitjingane då ho var
   med (partia sto på 300-ply-taket). Ho er no ute av søkjesettet, men framleis
   lovleg når ho er det einaste ein kan gjere.
2. **Kostnaden er Python per node**, ikkje forwarden: 366 sims/s ved 100 sims,
   og `--leaf-batch` 8/16/32 gjer ingen skilnad. `State.clone()` (0,09 ms) og
   `legal_ids` per utviding er det som dominerer.
3. **Sterkare spel gjev lange parti.** Med AIL0.1-nettet gav 25 sims korte,
   avgjorte parti (3 s/parti); med AIL0.2-nettet gjev same setting 182
   prøver/parti og 88 % av partia når taket. Partilengda styrast av
   nettstyrken, ikkje av sims-talet.

## 6. Publisere en ny motor til SnartSahkku

Motorene appen kan velge mellom står i `engines/engines.json` i SnartSahkku
(én rad per motor: `id`, `name`, `type`, `script`, `weights`). Å publisere en
ny trent modell er tre steg:

```sh
# 1. eksporter med motornavnet som skal vises i S-UCI-handshaken
.venv/bin/python -m sahkku_ai.export --net checkpoints/ail01/c7.pt \
    --out ../SnartSahkku/engines/ail0.1 --name "AIL0.1"

# 2. legg raden i engines/engines.json (eller lag en ny id, t.d. ail0.2)

# 3. deploy
cd ../SnartSahkku && ./sendsahkku.sh
```

Motoren lastes lazy — klassisk CPU er standard, og en NN-modell hentes først
når spilleren velger den. Flere NN-modeller kan ligge side om side; hver modul
holder vektene sine for seg selv, så de kan være lastet samtidig.

## 6b. Køyre ei treningsøkt: syklusar eller timar

`./badass-trainer.sh` finn sjølv ut av kjernar, GPU og sykluslengd. To knappar
styrer kor lenge ho varer, og begge er no eksplisitte:

```bash
./badass-trainer.sh --cycles 2                    # nøyaktig to syklusar
./badass-trainer.sh --cycles 3 --hours 0          # berre syklusar, inga tidsgrense
./badass-trainer.sh --hours 1 --games 200 --sims 40   # éin time, éin syklus
./badass-trainer.sh --threads 8 --cycles 1        # tving arbeidartalet
```

- **`--cycles N`** er talet på syklusar. **`--hours H`** er eit tak som vert
  sjekka *mellom* syklusar; `--hours 0` slår taket av, so berre `--cycles`
  gjeld. Er begge sette, vinn den som slår inn fyrst — og skriptet seier kven
  det er på førehand.
- Skriptet reknar ut syklustida på førehand (målt ~0,6 parti/min per arbeidar
  ved 45 sims) og åtvarar om syklusen ikkje passar i budsjettet, eller om
  syklustalet ikkje gjer det. Det er billigare enn å oppdage det to timar
  seinare.
- Avbroten syklus: **slett** `runs/<run>/cycleN` før du held fram. Drivaren
  reknar «det finst shard-filer» som «syklusen er ferdig», so delvise shardar
  elles vert trena på i staden for å verte genererte på nytt.

## 6c. Det eine trenings-skriptet: `tools/train.py` (TUI)

`tools/train.py` er felles inngang for treningsøkter på boksen — TUIen samlar
parametra (spill per syklus, varigheit i syklusar/timar, push-every, benk,
kjerner, GPU-vent, diett) og startar same løkka som `--go`-flagga gjer
hovudlaus. Den erstattar `tools/train-push.sh` og `tools/train-forever.sh`.

```bash
tmux new -s train './tools/train.py'          # TUI — F5 startar
./tools/train.py --go --run nais10 --init engines/nais9-nn.pt \
    --games 200 --cycles 40 --push-every 2 --hours 10 \
    --bench-list "base:30,classic3:40,nais8:20"
./tools/train.py --go --dry ...               # vis planen, køyr ikkje
./tools/train.py --list-weights               # kva init-vekter som finst
./tools/train.py --go --preset blanka-lang    # namngjeven mal
./tools/train.py --go --params runs/blanka3_params.json   # start frå forrige økt
```

- **Init-vekta er ei valbar liste:** TUI-en blafrer med `←→` gjennom
  `engines/*-nn.pt` (nyaste først); `--list-weights` viser dei nummerte.
  Standarden er `blanka2-nn.pt` — blanka er familien vi trenar på no.
- **Parametra vert skrivne til fil:** kvar økt lagar `runs/<run>_params.json`
  med nøyaktig det ho køyrde. Ny økt med same oppsett:
  `--go --params runs/<run>_params.json` — ingen flagg å huske.
- **Presettar med namn** i `tools/train_presets.json` (git): TUI `s` lagrar,
  TUI `p` lastar; CLI `--save-preset namn` / `--preset namn`. Rekkjefølgja er
  standardar < `--params`-fil < `--preset` < flagg på kommandolinja.

- **Éin syklus om gongene:** tren → eksporter → paritet + S-UCI → (valfri
  lokal benk) → sykluslogg → commit + push kvar N-te. Ei krasj kostar éin
  syklus, ikkje natta. `--cycles` er slutt-nummeret; løkka held fram frå
  siste fullførte syklus av seg.
- **`--hours`** er tidssjekk *mellom* syklusar (0 = ingen grense).
- **`--bench-list "motstandar:spel,…"`** vel kven motoren bench-ar mot og kor
  mange parti: `base` = noverande standardmotor (porten løysir han),
  `classic3` = klassisk CPU nivå 3, ellers eit motor-id (`nais8`, `blanka2`,
  `kaiser1`, …). Lista vert lagd i `runs/<run>_bench.txt` og pusha med
  kvart syklus — **porten på Nox-sida bench-ar nøyaktig den same lista** før
  han publisierer (utan fil: standard `base:30,classic3:40`; «0» = berre
  portens benk). Berre ei full `base`-benk ≥55 % gjer motoren til standard.
- **`--gpu-wait-mb`** ventar på ledig VRAM før kvar syklus (Strata m.m.) i
  staden for å krasje på CUDA-OOM.
- TUIen skriv ut den headless-kommandoen som tilsvarar skjemaet — kopier han
  for å starte økter utan skjerm (cron, ssh, styrt frå Nox).

## 7. Kjøre motoren som HTTP-tenar (fjernmotor med API-nøklar)

`python -m sahkku_ai.server` legg ein S-UCI-motor bak HTTP, so appen kan bruke
ein motor som køyrer på ei anna maskin — utan at vektene vert delte.

```bash
# nøkkel: lag ein, eller fleire i ei fil («nøkkel # namn» per linje)
python -m sahkku_ai.server --engine engines/nais2-nn.js --port 8734 \
    --key "$(openssl rand -hex 24)" --allow-origin https://snart.com \
    --rate 120
```

| endepunkt | auth | svar |
|---|---|---|
| `GET /health` | nei | `{"ok":true}` (til uptime-sjekk) |
| `GET /v1/info` | ja | `{"name":"NAIS.2","protocol":1}` |
| `POST /v1/move` | ja | `{"move":"O1-O2","ms":412}` — kropp `{"fen":"<S-UCI-FEN>"}` |

- **Auth:** `Authorization: Bearer <nøkkel>` eller `X-API-Key: <nøkkel>`, samanlikna
  i konstant tid. Nøkkelen vert aldri logga — berre merkelappen hans.
  Utan nøklar startar tenaren OPEN og seier frå om det på stderr.
- **Rasjoneering:** `--rate N` førespurnader per minutt per nøkkel (429 + `Retry-After`).
- **CORS:** `--allow-origin` (standard `*`); preflight tillèt `Authorization`.
- **TLS:** tenaren talar rein HTTP — set han bak Caddy/nginx for https.
- **Tryggleik:** appen er dommar. Trekket som kjem tilbake vert matcha mot appen
  sin eigen lovlege pool, so ein tenar (eller ein mann i midten) kan ikkje dytte
  inn eit ulovleg trekk.
- Motoren vert brukt éin førespurnad om gongen (ein S-UCI-prosess), so
  samtidige spelarar står i kø — køyr fleire tenarar på ulike portar om det trengst.

Test: `python -m tests.test_engine_server` (26 sjekkar: auth, 401/429, CORS,
protokoll, at svaret er lovleg i appen, og at nøkkelen ikkje hamnar i loggen).

## 7b. Koble motoren på et GUI

Motoren er en vanlig S-UCI 1.0-motor (nivå A + `info movepool` + `debug` +
`setoption`):

- **SnartSahkku sitt testkit** (kjører et heilt parti som et ekte GUI):

  ```sh
  cd ../SnartSahkku
  SAHKKU_ENGINE="node ../sahkku-ai/engines/sahkku-nn.js" node tests/suci.test.js
  # kast: 4 · trekk: 8 · pass: 0 · omkast: 0 · resign: 0 · info-linjer: 28
  # 31 pass, 0 fail
  ```

- **Motorveljar i SnartSahkku** (fra v1.0.4): menyen har `CPU: Klassisk /
  Nevral (NN)`. Nevral lastar `engines/sahkku-nn.js` + vektene lazy (først når
  du vel han), og spelar gjennom appens eige `SS.applyMove` — altså same
  dommar, same reglar. Tenkjer ~0,5 s per trekk. Klassisk CPU (1–3) er
  standard og fungerer offline utan ekstra nedlasting.

  Bundling = to filer inn i SnartSahkku (`engines/sahkku-nn.js` +
  `engines/sahkku-nn.weights.json`) pluss `js/nn-adapter.js`:

  ```sh
  .venv/bin/python -m sahkku_ai.export --net checkpoints/ail01/c9.pt \
      --out ../SnartSahkku/engines/sahkku-nn
  ```

- **I nettleseren** (ingen Node-globaler; samme fil, samme vekter):

  ```html
  <script src="engines/sahkku-nn.js"></script>
  <script>
    const w = await (await fetch('engines/sahkku-nn.weights.json')).json();
    NN.exported.loadWeights(w);                       // atob-basert, ingen deps
    const st  = NN.exported.SS.fromFEN(fen);
    const enc = NN.exported.encodeState(st);
    const r   = NN.exported.netForward(enc.planes, enc.glob);   // policy + value
    const ids = NN.exported.legalIds(st);                       // lovlege aksjons-ID-ar
  </script>
  ```

  `tests/test_browser_path.js` kjører nettopp denne stien i en VM-kontekst uten
  `require`/`module` og sammenligner med Node-stien.

## Testene

```sh
./tests/run_all.sh                      # alt, 40 fuzz-parti
FUZZ_GAMES=200 ./tests/run_all.sh       # full paritetskjøring
```

| test | hva den beviser |
|---|---|
| `tests.test_rules` | terningreglene som kjøyrbar spesifikasjon: X vekkjer, omkast berre når X er ubrukeleg, X > III > II, resten av terningane er tapt |
| `tests.test_features` | aksjons-ID-er entydige, `decode_id` runder, FEN runder, masker lekker ikke |
| `tests/fuzz_parity.py` | Python-motoren = JS-motoren: pool, FEN og trekkutførelse, 1:1 |
| `tests.test_net_parity` | PyTorch og rein JS regner samme nett (plan, policy, value) — mot checkpointet vektene kom fra |
| `tests/test_browser_path.js` | motoren laster uten Node-globaler og gir samme svar som i Node |
| `tests/suci.test.js` (i SnartSahkku) | protokollen: handshake, `diceroll`, `go`, lovlige `bestmove`, heile partiet |

## Datastrukturer

**Shard** (`.npz`, komprimert): `planes (N,720) f32` · `glob (N,10) f32` ·
`policy (N,8282) f32` · `value (N,) f32` (i `[-1,1]`, spilleren-som-skal-trekke
sitt syn).

**Aksjonsrom (8282, fast og tett):**

| område | ID-er | innhold |
|---|---|---|
| `REL_BASE` | 0–179 | løslating: side(2) × klasse(soldat/dronning) × målfelt(45) |
| `MOVE_BASE` | 180–8279 | trekk: klasse (M/K/Q/k) × fra(45) × til(45) |
| `SPEC_BASE` | 8280–8281 | `pass`, `reroll` |

En aksjon er identiteten `(bokstav, fra, til)` som paritetsproben bruker;
lovlighet maskeres ved beslutning. **16 plan** à 3×15: utløste soldater per side,
soldater på hjemrad, dronninger (utløst/hjemme), konge (nøytral/M/K), aktiv
terning, stakktelling, andre-pass-markør på midtrekka. De 10 globale tallene
inkluderer `g[6]/g[7]` = **dronninga er utløst** (ikke bare «finnes» — en
slått ut dronning avslutter partiet, så den gamle betydningen var konstant 1.0
og nettet kunne ikke lære noe om aktiveringstidspunkt).

## Ytelse og GPU-notater

### Kvar tida faktisk går (profilert, `cProfile`, 3 parti / 1 arbeidar)

| del | tid | merknad |
|---|---|---|
| nettet framover (conv/bn/relu) | **35 %** | 2,0 ms per forward — **same for batch 1, 8 og 64** |
| regelverket i Python (`occ`, `soldier_at`, `legal_moves`, `move_id`) | **~30 %** | `occ` åleine 11 % (70 000 kall), `soldier_at` 2,4 mill. kall |
| Python/torch-dispatch | ~15 % | 110 000 modulkall per 3 parti |
| treninga | ~4 % | 900 steg ≈ 25 s mot ~600 s per syklus |

**Hovudfunnet: GPU-en er ikkje berekningsbunden, han er *latens*bunden.**
Eit forward kostar 2,0 ms same om batchen er 1 eller 64 rad, fordi grafen er
~15 kjerner som kvar kostar ~0,13 ms i launch — P100-en sit og ventar.
Målt tak under produksjonslast: ~900–1000 forward/s, uansett kor mange
arbeidarar som spør.

Det forklarar òg at **flere arbeidarar gjer vondt verre**: 8 arbeidarar gav
63 parti/min, 12 gav 45 (kvar arbeidar vart 2× treigare av å stå i same
GPU-kø). `OMP_NUM_THREADS=1` endra ingenting — det er ikkje CPU-sult.

| grep | før | etter |
|---|---|---|
| `soldier_at` (memo-tabell i staden for `_mod` per kall) | 10 s / 3 parti | **7 s / 3 parti** |
| same, med 8 arbeidarar | 23 s / 24 parti | 23 s (GPU-køya er taket) |

### Vektorisert sjølvspel (`--k-games`, målt)

`sahkku_ai/fastplay.py` held K parti i lufta per arbeidar og sender alle
utspelingane deira i éin forward per ply, med CUDA-graph på fast batch:

```sh
.venv/bin/python -m sahkku_ai.selfplay --net checkpoints/ail01/c9.pt \
    --outdir runs/x --games 48 --workers 8 --k-games 8 --batch 64 --device cuda
```

| oppsett | parti/min |
|---|---|
| klassisk, 1 arbeidar | 20 |
| vektorisert k=8, 1 arbeidar | **51** (2,4×, `graph=ja`) |
| klassisk, 8 arbeidarar | 63 |
| vektorisert k=8, 8 arbeidarar | 64 |
| vektorisert k=8, 12 arbeidarar | 63 |

**Så: 1+2 gjer éin arbeidar 2,4× raskare, men produksjonskøyringa (8–12
arbeidarar) står på same ~64 parti/min.** Måling under køyring syner kvifor:
8 arbeidarar ligg på ~99 % CPU kvar (792 % totalt) medan GPU-en er 100 %
oppteken — når mange arbeidarar deler same GPU, er det Python-regelverket som
er veggen, ikkje forward-kostnaden. Skal produksjonsløkka verta raskare må
regelarbeidet ned (opptaksindeks, vektoriser `encode_state`, færre `legal_ids`
per ply), eller utspelingane kortast ned.

**Ikkje slått på som standard** (`--k-games 1` er klassisk løype). Grunn:
z-fordelinga i dei vektoriserte shardane er annleis — 20 % av avgjerdene har
|z| > 0,5 og 18 % er nøyaktig 0, mot 92 % / 2 % i den klassiske løypa. Det kan
vere rimeleg (meir blanda utfall når åtte born får kvar sine terningar), men
det er ikkje verifisert mot treningskvalitet enno, so løypa vert verken brukt
i pipeline-en eller påstått å vere ekvivalent før det er målt.

### Kva som faktisk ville gjort løkka raskare (målt/estimert)

1. **CUDA-graph per fast batch-storleik** — målt på denne P100-en:
   batch 8: 2,01 → **0,49 ms (4,1×)**; batch 64: 1,97 → 1,46 ms. Sidan nettet er
   65 % av tida, er dette den største einskildgevinsten (~2–2,5× på heile
   syklusen). Krev faste batchar (padding) og statiske innbuffera.
2. **Buntlegg fleire avgjerder per forward** (vektorisert sjølvspel): GPU-en tek
   same 2 ms for 8 som for 64 rader, so 8 avgjerder kan dele éin forward.
   ~2–3×, medium inngrep.
3. **Kutt utspelingane og bootstrap med verdinettet** (t.d. 25 ply i staden for
   heile partiet): kuttar både forwardar og regelarbeid ~3×. Endrar måla, so det
   må validerast på tap-kurva.
4. **Regel-mikrooptimalisering** (opptaksindeks per stilling, vektoriser
   `encode_state`): ~1,3×, låg risiko — `soldier_at`-memoet over er fyrste steg.

Med 1+2 (eller 3) er 9 syklusar ~2 timar → ~35–45 minutt. Med berre 8 arbeidarar
og dagens kode er taket rundt 600 s per syklus.

- P100 (16 GB, cc 6.0): 8 sjølvspel-arbeidarar gir ~63 parti/min; ~330 MB VRAM
  per arbeidar. Sjekk med
  `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`.
- Treningssteget er billig (900 steg på ~25 s); flaskehalsen er sjølvspelet.
- Er GPU-en opptatt: `--device cpu` fungerer (bare langsommere).
- Minne: shards holdes i RAM som tett f32 (`8282 × 4 B ≈ 33 kB` per prøve), så
  ~30 000 prøver ≈ 1 GB. `--window` i pipelinen begrenser hvor mange sykluser
  treningen ser samtidig.

## Feilsøking

| symptom | årsak / fiks |
|---|---|
| `error go utan terningar` | GUI-en må sende `diceroll` (eller replay med `roll`-token) før `go` |
| `error diceroll treng 3 terningar` | `diceroll` tar **tre** ord (`diceroll X 2 _`); i FEN er de samme fjesene **ett** token (`X2_`) |
| `pool=[]` / alle trekk «ulovlege» i en egen DOM | `SS.roll()` setter **ikke** `st.phase = 'move'`; GUI-en gjør det (`js/main.js`) — samme gjelder `SS.rerollX()` |
| `RuntimeError: Input type ... should be the same` | `Net.load(..., map_location='cuda')` flytter bare tensorene; bruk `Net.load(p).to(device)` |
| `Cannot re-initialize CUDA in forked subprocess` | bruk spawn (gjøres i `selfplay.run_selfplay`) |
| `ulovleg trekk «...»` i egen motor | ikke dikt opp trekk: returner alltid noe fra `legalMoves`-poolen (eller `pass`/`reroll`) |
| motoren «henger» | motoren skriver nøyaktig én `bestmove` per `go` og ingenting ellers |
| treg motor | `setoption name Lookahead value 0` (rein policy, 5× raskare) |

## Begrensninger og veien videre

Dette er et *komplett, testet og dokumentert rammeverk* — ikke et sterkt
sáhkku-nett. Ærlig status:

1. **Ingen tresøk.** Rotvalget er N policy-sampla utspillinger (ingen MCTS), og
   policy-målet er derfor støyende: π har i snitt bare ~2.8 aksjoner i støtta og
   entropi 0.74 nats. Standard AlphaZero bruker hundrevis av simuleringer per
   stilling og verdinettet som løvverdi.
2. **Skala.** 3 × 500 parti ≈ 39 000 stillinger; AlphaZero-klasse spill bruker
   millioner. `--games`, `--cycles` og flere arbeidere skalerer rett opp.
3. **Verdinettet er bare delvis utnytta.** Motoren bruker det via `Lookahead`
   (85 % mot seg selv uten), men treningsløkka bruker det ikke som løvverdi i
   utspillingene.
4. **Taket er målstøyen, ikke optimeringa.** 4000 treningssteg gir marginalt
   bedre val-tap og *dårligere* value-MSE (overfitting på støy) — se
   `runs/<run>/training_log.jsonl` og `history` i checkpoint-metaen.
5. **Ingen sidespegling.** Nettet ser absolutte posisjoner. Det gir en målbar
   Menn/Giera-skjevhet (13 % vs 40 % mot L2); speiling som augmentasjon ville
   doblet mengden trening per side.

Neste steg, i rekkefølge: (a) MCTS med verdinettet som løvverdi og
`--rollouts` som simuleringsbudsjett, (b) sjølvspel som *spiller* med
lookahead/1-ply verdisøk, (c) 10–50× flere parti per syklus, (d) større nett
(96×6 = 238 ms/trekk uten lookahead).

## Lisens

AGPL-3.0-or-later. Reglene i `vendor/` er hentet ordrett fra
[SnartSáhkku](https://github.com/larsnygard/SnartSahkku) (AGPL-3.0), og
`engines/sahkku-nn.js` inneholder dem, altså gjelder AGPL også for den fila.
