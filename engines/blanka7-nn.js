/* sahkku-nn — S-UCI 1.0 neural motor for sáhkku (spec: docs/SAHKKU-UCI.md).
 * Reglane er DEN EKAKTE JS-motoren: js/engine.js + js/fen.js frå SnartSahkku
 * blir INJISERTE under ved `python -m sahkku_ai.export` (§RULES§/§FEN§-markørar)
 * — ingen avskriven kopi, slik at reglane ALLTID er 1:1 med DOM-en.
 * Nettopp: blanka7-nn.weights.json (JSON, base64 float32), køyrd i rein JS her —
 * same lag som treningsramverket si PyTorch-modell (conv-trunk + res-blokker,
 * policy 8282 + value tanh). Ingen npm-avhengnader: Node 18+.
 */
'use strict';
var NN = (function () {
var M = {};
'use strict';

// ==================== RULES + FEN (injisert ved eksport) ==================
// engine.js/fen.js er IIFAr som legg seg på globalThis.SS — det er berre å
// plukke dei opp att etter injeksjonen.
// SnartSáhkku — Kjerne: Lágesvuotna-sáhkku (ren logikk, ingen DOM)
//
// Brett: 3 rekker (ráđat) x 15 linjer (sárgát). Indes: rad0(nede)=0..14,
// rad1(midten)=15..29, rad2(øverst)=30..44.
// Soldatenes ferd er en 75-punkters syklus (tallsyklusen):
//   P1: rad0 A->O, rad1 O->A, rad2 A->O, rad1 O->A  ...
//   P2: rad2 O->A, rad1 A->O, rad0 O->A, rad1 A->O  ...
// Kongen/dronninga går i *rette linjer*: langs tallsyklusen (begge veier)
// eller loddrett (opp/ned, samme kolonne), uten å snu underveis.
// Slottet H2=22. X-merker L2=18, D2=26.
(function (global) {
  'use strict';

  var N = 45, W = 15;
  var DICE = ['X', 'II', 'III', '_'];
  var RANK = { X: 0, III: 1, II: 2, '_': 3 };
  var CASTLE = 22;

  function pt(i) {
    if (i < 15) return { col: i, row: 0 };
    if (i < 30) return { col: 29 - i, row: 1 };
    return { col: i - 30, row: 2 };
  }
  function idx(col, row) { return row === 0 ? col : row === 1 ? 29 - col : 30 + col; }
  function name(i) { var p = pt(i); return String.fromCharCode(65 + p.col) + (p.row + 1); }
  function rowLine(row) { var o = []; for (var c = 0; c < 15; c++) o.push(idx(c, row)); return o; }
  // felt som «A1»..«O3» (kolonne A–O, rekkje 1–3; rekkje 2 speilt frå P1-venstre)
  function sqName(i, flip) {
    var c, r;
    if (i < 15) { c = i; r = 1; }
    else if (i < 30) { c = 29 - i; r = 2; }
    else { c = i - 30; r = 3; }
    if (flip) c = 14 - c;
    return String.fromCharCode(65 + c) + r;
  }
  function mod(i, m) { i = i % m; return i < 0 ? i + m : i; }

  // tallsyklusen: t(0..74) -> brettindeks, per spiller
  var TOUR1 = (function () {
    var t = [], i;
    for (i = 0; i < 15; i++) t.push(idx(i, 0));        // rad0 A->O
    for (i = 0; i < 15; i++) t.push(idx(14 - i, 1));   // rad1 O->A
    for (i = 0; i < 15; i++) t.push(idx(i, 2));        // rad2 A->O
    for (i = 0; i < 15; i++) t.push(idx(14 - i, 1));   // rad1 O->A
    return t;                                          // lengde 75
  })();
  function tour2Of(t) { var i = pt(TOUR1[t]); return idx(14 - i.col, 2 - i.row); }
  function soldierAt(pl, t) { return pl === 0 ? TOUR1[mod(t, 60)] : tour2Of(mod(t, 60)); }
  // startposisjoner: P1-soldat på kol c (A1..O1) står på t=c (tallsyklus 0..14
  // = A1..O1); P2-soldat på kol c (O3..A3) står på t=14-c (syklusens speiling:
  // t=0 => O3, t=14 => A3). «Framst i rekka» = høyest t.
  function startT(pl, col) { return pl === 0 ? col : 14 - col; }

  // ---------- konge/dronning: rette bevegninger i fire retninger ----------
  // Dokumentet: kongen går «til høyre og venstre, og opp og ned», «ikke snu
  // underveis» — et trekk med verdi v = v steg i SAMME retning. Retningene
  // (sett fra P1, A1 nede til venstre):
  //   R: col+1;  O1->O2 og O2->O3 (hjørnene fortsetter «rett fram»)
  //   L: col-1;  A2->A3 (dokumentets eksempel: B2 -II-> A3)
  //   F: rad0->rad1->rad2, samme kolonne (stopper på rad 2)
  //   B: rad2->rad1->rad0, samme kolonne (stopper på rad 0)
  // Alle stegene i ett kast må ha samme retning (dir = 'R','L','F','B').
  var DIRS = ['R', 'L', 'F', 'B'];
  function stepDir(i, dir) {
    var p = pt(i), c = p.col, r = p.row;
    if (dir === 'R') {
      if (r === 0) return c < 14 ? idx(c + 1, 0) : idx(14, 1);   // O1 -> O2
      if (r === 1) return c < 14 ? idx(c + 1, 1) : idx(14, 2);   // O2 -> O3
      return c < 14 ? idx(c + 1, 2) : null;                       // stopper ved O3
    }
    if (dir === 'L') {
      if (r === 1) return c > 0 ? idx(c - 1, 1) : idx(0, 2);      // A2 -> A3 (dok. B2-II->A3)
      return c > 0 ? idx(c - 1, r) : null;                        // A1/A3: stopper
    }
    if (dir === 'F') {
      if (r === 0) return idx(c, 1);                              // opp: A1 -> A2, O1 -> O2
      if (r === 1) return idx(c, 2);                              // opp: B2 -> B3 (dok: kongen kan «rett opp»), A2 -> A3 (loddrett)
      return null;
    }
    if (dir === 'B') {
      if (r === 2) return idx(c, 1);                               // opp: A3->A2 … O3->O2 (fremst høgre hjørnet: nedstigen på ruta)
      if (r === 1) return idx(c, 0);
      return null;
    }
    return null;
  }
  // banen for v steg i dir; null hvis veggen stopper før v steg
  function pathFor(st, p, dir, v) {
    var path = [], cur = p.at, i, q;
    for (i = 0; i < v; i++) {
      q = stepDir(cur, dir);
      if (q == null) return { path: [], legal: false };
      path.push(q); cur = q;
    }
    return { path: path, legal: true };
  }
  // retninger tilgjengelig fra felt i med verdi v (vegg sjekkes her)
  function freeDirsAt(i, v) {
    var out = [];
    for (var d = 0; d < DIRS.length; d++) {
      var cur = i, okDir = true;
      for (var k = 0; k < v; k++) {
        var q = stepDir(cur, DIRS[d]);
        if (q == null) { okDir = false; break; }
        cur = q;
      }
      if (okDir) out.push(DIRS[d]);
    }
    return out;
  }
  // landingsbetingelser (kanLand): sant om p kan lande på land.
  // Dokumentet: hjemmestående brikker er passive — landing på linje med
  // uutløste brikker er forbudt (soldierLandingOk). PASSENDE brikker på
  // banen er fri: «linjene ... kan du overhodet ikke flytte INN PÅ» —
  // bare landing er regulated, gjennomfart fri.
  function canLand(st, p, land) {
    var on = occ(st, land), i, q;
    // KONGEN FYRST, UAVHENGIG AV REKKJEFØLGJA I occ (Lars 2026-10-28):
    // kapslar ein kongen, står kongen og soldaten saman på feltet — og det er
    // den einaste gongen. Difor kan ingen egne brikker (soldat eller dronning)
    // lande på EIGEN konge. Utan denne førehandssjekken kunne eit tredje
    // stykke kome inn berre fordi ein eigen soldat låg fyrst i occ og løkka
    // under returnerte true før ho nådde kongen.
    if (p.t !== 'k') {
      for (i = 0; i < on.length; i++) {
        q = on[i];
        if (q !== p && q.t === 'k' && q.o != null && q.o === p.o) return false;
      }
    }
    for (i = 0; i < on.length; i++) {
      q = on[i];
      if (q === p) continue;
      if (p.t === 's') {
        if (q.t === 'k') {
          if (q.o === p.o) return false;
          if (st.nesseby && q.o == null) return false;   // Nesseby: ikkje aktivert enno
          continue;
        }
        if (q.t === 'q' && q.o !== p.o) continue;      // slå fiendtlig dronning
        if (q.t === 'q' && q.o === p.o) return false;  // egen dronning: nektet
        // soldater: egne tillatt (stable), fiender slås, hjemmebrikker:
        if (isHome(q) && q.o === p.o) return true;     // egen hjemrad: se soldatLandingOk
        if (isHome(q)) return false;                   // inn på fiendes hjemrad: nektet
        return true;
      }
      if (p.t === 'k') {
        // Kongen KAPRAR som andre brikker (Lars 2026-10-26): han kan lande på
        // og slå ut fiendtlege soldatar og dronninga (og dermed vinne), men
        // ikkje på eigne brikker eller på uutløyste (heimeståande) brikker.
        if (q.t === 'k') return false;          // berre éin konge — han kan ikkje lande på seg sjølv
        if (q.o === p.o) return false;          // eigne brikker: nei
        if (isHome(q)) return false;            // uutløyst brikke på heimrad: nei
        return true;                            // fiende: kaprast
      }
      if (p.t === 'q') {
        if (q.t === 's' && q.o === p.o) return false;  // deler ikke felt med egne
        if (q.t === 'q' && q.o === p.o) return false;
        if (q.t === 'k') {
          if (st.nesseby && q.o == null) return false;  // Nesseby: ikkje aktivert enno
          continue;                                     // kapre kongen
        }
        if (isHome(q)) return false;                   // hjemmestående: kan ikke flyttes inn på
        return true;                                   // slår fiendesoldat / fiendedronning
      }
    }
    return true;
  }
  // soldat kan aldri lande der NOEN(uutløst) står (hjemraden er blokkert
  // for alle — dokumentasjonen: «linjene der det står brikker som ikke er
  // løsgjort kan du overhodet ikke flytte inn på»)
  function soldierLandingOk(st, p, land) {
    var on = occ(st, land), i;
    for (i = 0; i < on.length; i++) if (isHome(on[i])) return false;
    if (p.t === 's' && p.o === 0 && land === 0 && p.released === false) {}
    return true;
  }

  // ---------- tilstand ----------
  // Nesseby-regelen (valfri): kongen er IKKJE kaprbar ved landing før nokon
  // har nådd motstandarens heimrad. Den fyrste soldaten som når dit kaprar
  // kongen for si side; etter det gjeld vanlege landingskapringar.
  // (Konge utan eigar = ikkje aktivert, so me treng ingen eigen «aktivert»-flagg.)
  function newGame(opts) {
    opts = opts || {};
    var pieces = [], id = 0, pl, col;
    for (pl = 0; pl < 2; pl++) {
      for (col = 0; col < 15; col++) {
        pieces.push({
          id: id++, t: 's', o: pl, seq: col,
          at: startT(pl, col), t0: startT(pl, col), released: false, captured: false
        });
      }
      pieces.push({
        id: id++, t: 'q', o: pl, seq: -1,
        at: pl === 0 ? 18 : 26, t0: pl === 0 ? 18 : 26, released: false, captured: false
      });
    }
    pieces.push({ id: id++, t: 'k', o: null, seq: -1, at: CASTLE, t0: CASTLE, released: true, captured: false });
    return {
      v: 1, pieces: pieces, turn: opts.first != null ? opts.first : 0,
      phase: 'roll', dice: [], used: [], diceBy: null, log: [],
      winner: null, winReason: '', lastMove: null,
      kings: 0, kills: [0, 0], moves: 0,
      queenMode: opts.queenMode !== false,
      nesseby: opts.nesseby === true        // valfri regel, sjå newGame()
    };
  }
  // soldaters plassering: lagre tallsyklus-posisjon i .at for soldater,
  // brettindeks for konge/dronning. Hjelpefunksjoner:
  function satAt(st, p, land) { p.at = land; }
  function occBrett(st, i) {
    var out = [], k, p, a;
    for (k = 0; k < st.pieces.length; k++) {
      p = st.pieces[k];
      if (p.captured) continue;
      a = p.t === 's' ? soldierAt(p.o, p.at) : p.at;
      if (a === i) out.push(p);
    }
    return out;
  }
  function occ(st, i) { return occBrett(st, i); }
  function piece(st, pid) {
    for (var k = 0; k < st.pieces.length; k++) if (st.pieces[k].id === pid) return st.pieces[k];
    return null;
  }
  function soldiers(st, o) {
    return st.pieces.filter(function (p) { return p.t === 's' && p.o === o; });
  }
  function queen(st, o) {
    for (var k = 0; k < st.pieces.length; k++) {
      var p = st.pieces[k];
      if (p.t === 'q' && p.o === o && !p.captured) return p;
    }
    return null;
  }
  function king(st) {
    for (var k = 0; k < st.pieces.length; k++) if (st.pieces[k].t === 'k') return st.pieces[k];
    return null;
  }
  function isHome(p) { return (p.t === 's' || p.t === 'q') && !p.released && !p.captured; }
  function atIdx(st, p) { return p.t === 's' ? soldierAt(p.o, p.at) : p.at; }

  // Kvar landar eit trekk? Soldat: +v i syklusen (eller +1 ved løysing).
  // Konge/dronning: trekket ber landingsfeltet i `to` (tallsyklusen snor seg);
  // dronninga si X-løysing er ei rett line og vert rekna med pathFor.
  function moveDest(st, mv) {
    var p = piece(st, mv.pid);
    if (p.t === 's') return soldierAt(p.o, p.at + (mv.kind === 'rel' ? 1 : mv.v));
    if (mv.to !== undefined && mv.to !== null) return mv.to;
    var r = pathFor(st, p, mv.dir, mv.v);
    return r.path[r.path.length - 1];
  }

  // ---------- terninger ----------
  function rollDice(rnd) {
    var d = [], i;
    for (i = 0; i < 3; i++) d.push(DICE[Math.floor((rnd || Math.random)() * 4)]);
    return d;
  }
  function roll(st, rnd) {
    if (st.phase !== 'roll') return null;
    st.dice = rollDice(rnd);
    st.used = st.dice.map(function (d) { return d === '_'; }); // blank = ingenting å gjøre
    st.diceBy = st.turn;
    logPly(st).roll = (logPly(st).roll || []).concat([st.dice.slice()]);
    return st.dice.slice();
  }
  // ---------- spellog (for notasjon + gjenopptak) ----------
  // Eitt «ply» per kast: {t: side, roll: [terningkast...], mv: [hendings-objekt...]}
  function logPly(st) {
    if (!st.log) st.log = [];
    var last = st.log[st.log.length - 1];
    if (last && last.t === st.turn && last.closed !== true) return last;
    var ply = { t: st.turn, roll: [], mv: [], closed: false };
    st.log.push(ply);
    return ply;
  }
  function closePly(st) {
    var last = st.log && st.log[st.log.length - 1];
    if (last) last.closed = true;
  }
  function logReroll(st) {
    var ply = logPly(st);
    ply.roll.push(st.dice.slice());
    ply.rerolls = (ply.rerolls || 0) + 1;
  }
  function openingRoll(st, rnd) {
    var ev = [];
    for (;;) {
      var a = rollDice(rnd), b = rollDice(rnd);
      var xa = a.filter(function (d) { return d === 'X'; }).length;
      var xb = b.filter(function (d) { return d === 'X'; }).length;
      ev.push({ p0: a, p1: b });
      if (xa !== xb) {
        st.log = [{ t: 'open', rolls: ev, first: xa > xb ? 0 : 1 }];
        return { rolls: ev, first: xa > xb ? 0 : 1 };
      }
    }
  }
  function activeRank(st) {
    // Blank ('_') er eit dødt fjes: ho gjev ingen trekk og skal aldri verte
    // vald som aktiv terning (diceLeft hoppar òg over henne). Utan dette
    // kunne eit ubrukt blankt fjes verte lese som «II» (v=2) — t.d. rett
    // etter eit omkast som gav blank.
    var best = 4, i;
    for (i = 0; i < 3; i++) {
      if (st.used[i] || st.dice[i] === '_') continue;
      if (RANK[st.dice[i]] < best) best = RANK[st.dice[i]];
    }
    return best === 4 ? null : best;
  }
  function activeValue(st) {
    var rk = activeRank(st);
    if (rk == null) return 0;
    return rk === RANK.X ? 1 : rk === RANK.III ? 3 : 2;
  }
  function diceLeft(st) {
    var n = 0;
    for (var i = 0; i < 3; i++) if (!st.used[i] && st.dice[i] !== '_') n++;
    return n;
  }
  // Kvar X-terning er si EIGA handling (Lars 2026-10-27): «Xs can be
  // rerolled individually». Slår ein to X, kan ein halde på den eine og
  // kaste om den andre. Utan `slot` kastar vi om den fyrste ubrukte X-en —
  // det er kva protokollen (S-UCI `reroll`) og CPU-en gjer.
  function rerollX(st, rnd, slot) {
    if (!canRerollX(st)) return null;
    var i = (slot === undefined || slot === null) ? -1 : slot | 0;
    if (i >= 0) {
      if (st.dice[i] !== 'X' || st.used[i]) return null;   // berre ein ubrukt X
    } else {
      for (var k = 0; k < 3; k++) if (st.dice[k] === 'X' && !st.used[k]) { i = k; break; }
      if (i < 0) return null;
    }
    var nf = rollDice(rnd)[0];
    st.dice[i] = nf;
    st.used[i] = (nf === '_');     // eit nytt blankt fjes er brukt med ein gong
    logReroll(st);
    return st.dice.slice();
  }
  // X-OMKAST — sahkku.no-reglen, ordrett: «kan du velge om du vil bruke
  // X-ene eller kaste terningene med X om igjen inntil du får noe anna,
  // GITT AT DU IKKE KAN FLYTTE NOE ANNA». Dvs. frivillig valg, men
  // avgrensa til tilfelle der X (og resten av kastet) ikkje kan brukast.
  // (Lokale variantar — Wikipedia/Berg-Nordlie — har fritt omkast; vi
  // følgjer dokumentet.) II/III/blank er faste og kan ikkje kastast om.
  function canRerollX(st) {
    // Lars 2026-10-26: «Du kan alltid kaste om X, unntatt hvis aktivering av
    // en brikke er det eneste du kan gjøre.» Ein spelar som aldri aktiverer
    // noko ville elles kunne blokkere spelet for alltid — difor er omkast
    // forbode berre når sida ikkje har éi einaste aktiv (utløyst) brikke.
    if (st.winner != null || st.phase !== 'move') return false;
    if (activeRank(st) !== RANK.X) return false;
    var me = st.turn, i, p, hasActive = false;
    for (i = 0; i < st.pieces.length; i++) {
      p = st.pieces[i];
      if (p.captured) continue;
      if (p.t === 'k' ? p.o === me : (p.o === me && p.released)) { hasActive = true; break; }
    }
    if (hasActive) return true;                       // alltid lov
    return legalMoves(st, me).length === 0;           // utan aktive: berre om inga vekking finst
  }

  // konge/dronning: alle lovlige trekk med verdi v: v steg i SAMME
  // retning (ingen snuing underveis — dokumentets regel).
  // Fritt pass gjennom alt (soldater, hjemmestående, kongen) — landing er
  // det som reguleres av canLand.
  // ---- tallsyklusen (åttetalet): konge og dronning går LANGS ho ----
  // Brikka går v steg framover eller bakover i sin eigen side sin syklus, kan
  // hoppe over brikker (berre landingsfeltet er regulert) og må lande på eit
  // felt ho kan lande på (canLand). Fyrste-syklus-konvensjonen: ei brikke på
  // midtrekka tel som fyrste pass — same felt ligg på to syklusposisjonar.
  var CYC = [];
  function cycleIndexOf(pl, sq) {
    var m = CYC[pl];
    if (!m) { m = CYC[pl] = {}; for (var t = 0; t < 60; t++) { var s = soldierAt(pl, t); if (m[s] === undefined) m[s] = t; } }
    return m[sq] === undefined ? -1 : m[sq];
  }
  // Loddrett: konge og dronning går rett OPP eller rett NED i same kolonne
  // (Lars 2026-10-27: «kongen flyttar seg som dronninga, men opp/ned var
  // blokkert»). stepDir('F'/'B') fanst alt, men vart aldri kalla for konge
  // og dronning — difor var berre syklusvegen (åttetalet) tilgjengeleg.
  // Banen kan passere brikker; berre landinga er regulert (canLand).
  function genVerticalMoves(st, p, v) {
    var res = [], dirs = ['F', 'B'], k, r2, land;
    for (k = 0; k < dirs.length; k++) {
      r2 = pathFor(st, p, dirs[k], v);
      if (!r2.legal) continue;
      land = r2.path[r2.path.length - 1];
      if (!canLand(st, p, land)) continue;
      res.push({ pid: p.id, dir: dirs[k], v: v, kind: 'mv' });
    }
    return res;
  }

  function genCycleMoves(st, p, v) {
    var res = [], sq = p.at, t0 = cycleIndexOf(p.o, sq), s, land;
    if (t0 < 0) return res;
    for (s = -1; s <= 1; s += 2) {
      land = soldierAt(p.o, t0 + s * v);
      if (land === sq) continue;              // heil runde attende til same felt
      if (!canLand(st, p, land)) continue;
      res.push({ pid: p.id, dir: s > 0 ? 'F' : 'B', v: v, kind: 'mv', to: land, cyc: s });
    }
    return res;
  }
  // ---------- lovlige trekk ----------
  // Trekk: {pid, dir, v, kind}. Soldater: dir +1 (fremover), v = verdi.
  // Løsning: kind 'rel' v=1.
  function legalMoves(st, me) {
    if (st.phase !== 'move' || st.winner != null) return [];
    var out = [], rk = activeRank(st), v = activeValue(st);
    if (rk == null) return out;
    var i, p, land, res, l;
    if (rk === RANK.X) {
      // løsne soldat: den fremste i rekka (høyest syklusposisjon)
      var home = soldiers(st, me).filter(function (s) { return !s.released && !s.captured; });
      if (home.length) {
        var front = null;
        for (i = 0; i < home.length; i++) if (!front || home[i].at > front.at) front = home[i];
        land = soldierAt(me, front.at + 1);
        if (soldierLandingOk(st, front, land) && canLand(st, front, land))
          out.push({ pid: front.id, dir: +1, v: 1, kind: 'rel' });
      }
      // løsne dronninga: 1 steg fritt i en av de fire retningene
      var q = queen(st, me);
      if (q && !q.released && st.queenMode) {
        var dirsQ = DIRS;
        for (i = 0; i < dirsQ.length; i++) {
          res = pathFor(st, q, dirsQ[i], 1);
          if (res.legal && soldierLandingOk(st, q, res.path[0]) && canLand(st, q, res.path[0]))
            out.push({ pid: q.id, dir: dirsQ[i], v: 1, kind: 'rel' });
        }
      }
    }
    // X er eit 1-TAL (Lars 2026-10-26): ho kan vekkje ei inaktiv brikke
    // (soldat/dronning — flyttet er ein del av vekkinga) OG flytte ei
    // utløyst brikke eitt steg: soldat framover i tallsyklusen, dronning og
    // konge eitt steg langs syklusen. Vekkinga er alt lagd til ovanfor; den
    // generelle løkka nedanfor gjev 1-stegstrekka (v = activeValue = 1).
    for (i = 0; i < st.pieces.length; i++) {
      p = st.pieces[i];
      if (p.captured) continue;
      if (p.t === 's') {
        if (p.o !== me || !p.released) continue;
        // Tallsyklusen: kun FRAMOVER v steg (dir +1). Banen er FRI:
        // man kan PASSE alle brikker (soldater, konge, dronning — også
        // dronninga når hun står hjemmestående); det er bare LANDING
        // som er regulert (canLand + soldierLandingOk: inn på linje med
        // uutløste brikker kan man «overhodet ikke flytte inn på»).
        var destS = soldierAt(me, p.at + v);
        if (!soldierLandingOk(st, p, destS) || !canLand(st, p, destS)) continue;
        out.push({ pid: p.id, dir: +1, v: v, kind: 'mv' });
      } else if (p.t === 'q') {
        if (!st.queenMode || p.o !== me || !p.released) continue;
        var qm = genCycleMoves(st, p, v);
        for (var z = 0; z < qm.length; z++) out.push(qm[z]);
        var qv = genVerticalMoves(st, p, v);
        for (var zv = 0; zv < qv.length; zv++) out.push(qv[zv]);
      } else if (p.t === 'k') {
        if (p.o !== me) continue;
        var km2 = genCycleMoves(st, p, v);
        for (var z2 = 0; z2 < km2.length; z2++) out.push(km2[z2]);
        var kv = genVerticalMoves(st, p, v);
        for (var zk = 0; zk < kv.length; zk++) out.push(kv[zk]);
      }
    }
    return out;
  }

  // ---------- utfør ----------
  function useDie(st, v) {
    var face = v === 1 ? 'X' : v === 2 ? 'II' : 'III';
    for (var i = 0; i < 3; i++) if (!st.used[i] && st.dice[i] === face) { st.used[i] = true; return i; }
    return -1;
  }
  function applyMove(st, mv) {
    var ev = [], p = piece(st, mv.pid), me = st.turn;
    useDie(st, mv.v);
    var fromIdx, land;
    if (p.t === 's') {
      fromIdx = soldierAt(p.o, p.at);
      land = mv.kind === 'rel' ? soldierAt(p.o, p.at + 1) : soldierAt(p.o, p.at + mv.v);
      p.at = mv.kind === 'rel' ? p.at + 1 : p.at + mv.v;
    } else {
      fromIdx = p.at;
      if (mv.to !== undefined && mv.to !== null) {
        // konge/dronning langs tallsyklusen: landingsfeltet er rekna ut på
        // førehand (syklusen snor seg, so dir/v åleine gjev ikkje feltet)
        land = mv.to;
      } else {
        var res = pathFor(st, p, mv.dir, mv.v);   // dronninga sin X-løysing
        land = res.path[res.path.length - 1];
      }
      p.at = land;
    }
    if (mv.kind === 'rel') p.released = true;
    ev.push({ type: 'mv', pid: p.id, from: fromIdx, to: land, by: me, v: mv.v, dir: mv.dir, rel: mv.kind === 'rel' });
    var lg = { pid: p.id, t: p.t, o: p.o, from: fromIdx, to: land, v: mv.v, dir: mv.dir, rel: mv.kind === 'rel', k: 0, kg: false };
    logPly(st).mv.push(lg);
    st.lastMove = { pid: p.id, from: fromIdx, to: land, by: me };
    st.moves++;
    // landingseffekter
    var on = occ(st, land), i, q;
    for (i = 0; i < on.length; i++) {
      q = on[i];
      if (q === p) continue;
      if (q.t === 'k') {
        q.o = me; st.kings++;
        lg.kg = true;
        ev.push({ type: 'king', by: me, at: land });
        continue;
      }
      if (q.o === me) continue;                       // egne soldater: stable
      if (q.t === 's') {
        q.captured = true; q.released = true;
        st.kills[me]++;
        lg.k++; lg.cap = (lg.cap || []).concat([sqName(land) + (q.o === 0 ? 'M' : 'K')]);
        ev.push({ type: 'kill', pid: q.id, at: land, by: me });
      } else if (q.t === 'q') {
        q.captured = true;
        st.kills[me]++;
        lg.k++; lg.cap = (lg.cap || []).concat(['Q']);
        ev.push({ type: 'kill', pid: q.id, at: land, by: me });
        st.winner = me; st.winReason = 'dronning';
      }
    }
    // Nesseby: fyrste soldat som når MOTSTANDARENS heimrad kaprar kongen.
    // (Kongen har då ingen eigar enno — landingskapring var stengd.)
    if (st.nesseby && p.t === 's') {
      var kk = king(st);
      if (kk && kk.o == null) {
        var lr = pt(land), enemyHome = (me === 0 ? 2 : 0);   // menn -> rad 3, koner -> rad 1
        if (lr.row === enemyHome) {
          kk.o = me;
          st.kings += 1;
          ev.push({ type: 'king', by: me, at: land, nesseby: true });
        }
      }
    }
    // seier: utryddelse. Lágesvuotna-reglene kjenner BARE to vinnings-
    // vilkår: (1) motstanderen har ingen soldater igjen (uansett konge),
    // (2) motstanderens dronning er slått ut. Ikke kongeritt på hjemrad.
    var foe = 1 - me;
    if (st.winner == null) {
      if (!aliveSoldiers(st, foe).length) { st.winner = me; st.winReason = 'utryddelse'; }
    }
    if (st.winner != null) { st.phase = 'over'; return ev; }
    if (diceLeft(st) === 0) endTurn(st, ev);
    return ev;
  }
  function aliveSoldiers(st, o) {
    return soldiers(st, o).filter(function (s) { return !s.captured; });
  }
  function endTurn(st, ev) {
    st.dice = []; st.used = []; st.diceBy = null;
    closePly(st);
    st.turn = 1 - st.turn;
    st.phase = 'roll';
    ev.push({ type: 'turn', next: st.turn });
  }
  function passRemaining(st) {
    var ev = [];
    endTurn(st, ev);
    return ev;
  }
  // Kjøretur etter hvert trekk: kast om X? tapt tur? slutt?
  // returnerer { over, reroll, moves, turnEnded, events }
  function settle(st) {
    if (st.winner != null) return { over: true };
    // Viktig: applyMove kallar allereie endTurn når siste terning er brukt
    // (turn snudd, phase='roll'). Da må NOT settle passere ein gong til —
    // det ville snudd turen tilbake og ete motspelaren sin tur (CPU-en
    // kasta i det uendelege). Fasen seier oss alt: ikkje 'move' = turen
    // er allereie avslutta; berre meld frå om det.
    if (st.phase !== 'move') return { turnEnded: true, events: [] };
    var rk = activeRank(st);
    if (rk == null) return { turnEnded: true, events: passRemaining(st) };
    var lm = legalMoves(st, st.turn);
    if (lm.length === 0) {
      if (rk === RANK.X) return { reroll: true, moves: [] };
      return { turnEnded: true, events: passRemaining(st) };
    }
    return { moves: lm };
  }

  // ---------- serialisering ----------
  function serialize(st) {
    return JSON.stringify({
      v: st.v, turn: st.turn, phase: st.phase, dice: st.dice, used: st.used,
      diceBy: st.diceBy, log: st.log || [],
      winner: st.winner, winReason: st.winReason, queenMode: st.queenMode,
      kings: st.kings, kills: st.kills, moves: st.moves, lastMove: st.lastMove,
      pieces: st.pieces.map(function (p) {
        return { id: p.id, t: p.t, o: p.o, seq: p.seq, at: p.at, released: !!p.released, captured: !!p.captured };
      })
    });
  }
  function deserialize(s) {
    var o = typeof s === 'string' ? JSON.parse(s) : s;
    return {
      v: o.v, turn: o.turn, phase: o.phase, dice: o.dice, used: o.used,
      diceBy: o.diceBy != null ? o.diceBy : o.turn, log: o.log || [],
      winner: o.winner, winReason: o.winReason, queenMode: o.queenMode,
      kings: o.kings, kills: o.kills, moves: o.moves, lastMove: o.lastMove || null,
      pieces: o.pieces.map(function (p) { return { id: p.id, t: p.t, o: p.o, seq: p.seq, at: p.at, released: p.released, captured: p.captured }; })
    };
  }

  var SS = {
    N: N, DICE: DICE, RANK: RANK, CASTLE: CASTLE, TOUR1: TOUR1,
    pt: pt, idx: idx, name: name, rowLine: rowLine, mod: mod,
    tour2Of: tour2Of, soldierAt: soldierAt, startT: startT,
    pathFor: pathFor, moveDest: moveDest, canLand: canLand, soldierLandingOk: soldierLandingOk,
    newGame: newGame, occ: occ, piece: piece, soldiers: soldiers, queen: queen,
    king: king, isHome: isHome, atIdx: atIdx, aliveSoldiers: aliveSoldiers,
    sqName: sqName,
    rollDice: rollDice, openingRoll: openingRoll, roll: roll,
    logPly: logPly, closePly: closePly, logReroll: logReroll,
    activeRank: activeRank, activeValue: activeValue, diceLeft: diceLeft,
    rerollX: rerollX, canRerollX: canRerollX, legalMoves: legalMoves,
    applyMove: applyMove, settle: settle, passRemaining: passRemaining,
    serialize: serialize, deserialize: deserialize
  };
  global.SS = SS;
  if (typeof module !== 'undefined' && module.exports) module.exports = SS;
})(typeof globalThis !== 'undefined' ? globalThis : this);

/* S-UCI FEN — one-line encoding of a full sáhkku state (spec: docs/SAHKKU-UCI.md §6)
 * Attached to SS as SS.toFEN / SS.fromFEN / SS.sqOfName.
 *
 * FEN = "<board> <side> <phase> <dice> <used> <kingSq> <kills> <moves> <result>"
 *
 * board: 3 rows top-to-bottom (row3 = giera home, row1 = menn home), 15 squares
 *        each A..O left-to-right; rows joined '/', squares '-', stacks '+',
 *        empty '.'.
 * tokens: M/m released/home menn soldier · G/g released/home giera soldier
 *         Q/q released/home (L2) menn queen · D/d released/home (D2) giera queen
 *         N king (neutral)
 * dice:   X, 2 (=II), 3 (=III), _ (blank), '-' when not rolled
 * used:   three 0/1 chars marking dice already spent
 */
(function (global) {
  'use strict';
  var SS = global.SS;
  var ENC = { X: 'X', II: '2', III: '3', '_': '_' };
  var DEC = { X: 'X', '2': 'II', '3': 'III', '_': '_' };

  // square -> 60-cycle position per side (row-2 squares sit on TWO passes:
  // first pass = plain, second pass = prime), and home square -> column seq
  var SQ2T = [], SQ2T2 = [], HOME2SEQ = [];
  (function () {
    for (var pl = 0; pl < 2; pl++) {
      var m = [], m2 = [], h = [], t, c, sq, i;
      for (i = 0; i < SS.N; i++) { m.push(-1); m2.push(-1); h.push(-1); }
      for (t = 0; t < 60; t++) {
        sq = SS.soldierAt(pl, t);
        if (m[sq] === -1) m[sq] = t; else if (m2[sq] === -1) m2[sq] = t;
      }
      for (c = 0; c < 15; c++) { sq = SS.soldierAt(pl, SS.startT(pl, c)); h[sq] = c; }
      SQ2T.push(m); SQ2T2.push(m2); HOME2SEQ.push(h);
    }
  })();

  function sqOfName(n) {
    n = String(n).toUpperCase();
    for (var i = 0; i < SS.N; i++) if (SS.name(i) === n) return i;
    return -1;
  }

  function tokenFor(p) {
    if (p.t === 's') {
      if (!p.released) return p.o === 0 ? 'm' : 'g';
      var sq = SS.soldierAt(p.o, p.at);
      // row-2 squares sit on two cycle passes: second pass gets a prime
      var prime = (SQ2T2[p.o][sq] === SS.mod(p.at, 60));
      var base = p.o === 0 ? 'M' : 'G';
      return base + (prime ? "'" : '');
    }
    if (p.t === 'q') return p.o === 0 ? (p.released ? 'Q' : 'q') : (p.released ? 'D' : 'd');
    // king: N neutral · NM seized by menn · NK seized by giera
    return p.o === 0 ? 'NM' : p.o === 1 ? 'NK' : 'N';
  }

  function toFEN(st) {
    var rows = [[], [], []], c, row, k, i;
    for (row = 0; row < 3; row++) for (c = 0; c < 15; c++) rows[row].push([]);
    for (k = 0; k < st.pieces.length; k++) {
      var p = st.pieces[k];
      if (p.captured) continue;
      var pt = SS.pt(SS.atIdx(st, p));
      rows[pt.row][pt.col].push(tokenFor(p));
    }
    var board = [];
    for (row = 2; row >= 0; row--) {
      var cells = [];
      // Kanonisk stabelrekkjefylgje (same som den Python-sida): "'" sorterer
      // etter bokstav, so M < M' < N < NM < NK < Q. Utan dette gav same
      // stilling ulik FEN-string avhengig av kva rekkjefylgje brikkene låg i.
      for (c = 0; c < 15; c++) cells.push(rows[row][c].length
        ? rows[row][c].slice().sort(function (a, b) {
            var ka = a.replace(/'/g, '~'), kb = b.replace(/'/g, '~');
            return ka < kb ? -1 : (ka > kb ? 1 : 0);
          }).join('+')
        : '.');
      board.push(cells.join('-'));
    }
    var side = st.turn === 0 ? 'w' : 'b';
    var dice = (st.dice && st.dice.length === 3) ? st.dice.map(function (d) { return ENC[d]; }).join('') : '-';
    var used = (st.used && st.used.length === 3) ? st.used.map(function (u) { return u ? '1' : '0'; }).join('') : '000';
    return board.join('/') + ' ' + side + ' ' + st.phase + ' ' + dice + ' ' + used +
      ' ' + SS.name(SS.king(st).at) + ' ' + st.kills[0] + ':' + st.kills[1] +
      ' ' + st.moves + ' ' + (st.winner == null ? '*' : st.winner === 0 ? '1-0' : '0-1');
  }

  function parseToken(tok, st, sq, assigned) {
    var pl, rel, i, p;
    if (tok === 'N' || tok === 'NM' || tok === 'NK') {
      var k = SS.king(st);
      k.at = sq;
      k.o = tok === 'NM' ? 0 : tok === 'NK' ? 1 : null;
      return true;
    }
    if (tok === 'M' || tok === 'm' || tok === 'G' || tok === 'g' ||
        tok === "M'" || tok === "G'") {
      var prime = tok.length > 1;
      var baseTok = prime ? tok[0] : tok;
      pl = (baseTok === 'M' || baseTok === 'm') ? 0 : 1;
      rel = (baseTok === 'M' || baseTok === 'G') || prime;
      var t = rel ? (prime ? SQ2T2[pl][sq] : SQ2T[pl][sq]) : SS.startT(pl, HOME2SEQ[pl][sq]);
      if (rel && t === -1) throw new Error('fen: open soldat «' + tok + '» på ' + SS.name(sq) + ' står utanfor ' + (pl ? 'giera' : 'menn') + ' si tallsyklus' + (prime ? ' (andre pass)' : ''));
      if (!rel && HOME2SEQ[pl][sq] === -1) throw new Error('fen: heimemann «' + tok + '» står ikje på heimrekka (' + SS.name(sq) + ')');
      for (i = 0; i < st.pieces.length; i++) {
        p = st.pieces[i];
        if (p.t !== 's' || p.o !== pl || assigned[p.id]) continue;
        p.released = rel; p.at = t; p.captured = false;
        assigned[p.id] = true;
        return true;
      }
      throw new Error('fen: for mange soldatar for ' + (pl ? 'giera' : 'menn'));
    }
    if (tok === 'Q' || tok === 'q' || tok === 'D' || tok === 'd') {
      pl = (tok === 'Q' || tok === 'q') ? 0 : 1;
      rel = (tok === 'Q' || tok === 'D');
      for (i = 0; i < st.pieces.length; i++) {
        p = st.pieces[i];
        if (p.t === 'q' && p.o === pl) {
          p.captured = false; p.released = rel;
          if (rel) p.at = sq;   // home queen is encoded at her start square
          return true;
        }
      }
      throw new Error('fen: ukjend dronning-token «' + tok + '»');
    }
    throw new Error('fen: ukjend brikke «' + tok + '» på ' + SS.name(sq));
  }

  function fromFEN(fen) {
    var w = String(fen).trim().split(/\s+/);
    if (w.length < 9) throw new Error('fen: for få felt (' + w.length + '/9)');
    var st = SS.newGame({});
    var rows = w[0].split('/');
    if (rows.length !== 3) throw new Error('fen: board må ha 3 rekker');
    var assigned = {}, rowNames = [2, 1, 0], r, c;
    for (r = 0; r < 3; r++) {
      var cells = rows[r].split('-');
      if (cells.length !== 15) throw new Error('fen: rekkje ' + r + ' har ' + cells.length + ' felt (15 krävst)');
      for (c = 0; c < 15; c++) {
        if (cells[c] === '.') continue;
        cells[c].split('+').forEach(function (tok) { parseToken(tok, st, SS.idx(c, rowNames[r]), assigned); });
      }
    }
    st.pieces.forEach(function (p) {
      if (p.t === 's' && !assigned[p.id]) p.captured = true;
      if (p.t === 'q') {
        var seenTok = false;
        for (var i = 0; i < w[0].length; i++) {
          var ch = w[0][i];
          if ((p.o === 0 && (ch === 'Q' || ch === 'q')) || (p.o === 1 && (ch === 'D' || ch === 'd'))) { seenTok = true; break; }
        }
        if (!seenTok) p.captured = true;
      }
    });
    if (w[1] !== 'w' && w[1] !== 'b') throw new Error('fen: side «' + w[1] + '» (w/b)');
    st.turn = w[1] === 'w' ? 0 : 1;
    if (['roll', 'move', 'over'].indexOf(w[2]) < 0) throw new Error('fen: fase «' + w[2] + '»');
    st.phase = w[2];
    st.dice = w[3] === '-' ? [] : (function () {
      var d = w[3].split('');
      if (d.length !== 3) throw new Error('fen: terningar «' + w[3] + '»');
      return d.map(function (ch) {
        if (!DEC[ch]) throw new Error('fen: terning «' + ch + '»');
        return DEC[ch];
      });
    })();
    if (!/^[01]{3}$/.test(w[4])) throw new Error('fen: brukt-streng «' + w[4] + '»');
    st.used = st.dice.length ? w[4].split('').map(function (ch) { return ch === '1'; }) : [];
    var ks = sqOfName(w[5]);
    if (ks < 0) throw new Error('fen: konge-felt «' + w[5] + '»');
    SS.king(st).at = ks;
    var kl = w[6].split(':');
    if (kl.length !== 2 || !/^\d+$/.test(kl[0]) || !/^\d+$/.test(kl[1])) throw new Error('fen: slag «' + w[6] + '»');
    st.kills = [parseInt(kl[0], 10), parseInt(kl[1], 10)];
    st.moves = parseInt(w[7], 10) || 0;
    if (w[8] === '1-0') { st.winner = 0; st.phase = 'over'; }
    else if (w[8] === '0-1') { st.winner = 1; st.phase = 'over'; }
    else if (w[8] !== '*') throw new Error('fen: resultat «' + w[8] + '»');
    return st;
  }

  SS.toFEN = toFEN;
  SS.fromFEN = fromFEN;
  SS.sqOfName = sqOfName;
  global.SS = SS;
})(typeof globalThis !== 'undefined' ? globalThis : this);

var SS = (typeof globalThis !== 'undefined' ? globalThis : this).SS;

// ==================== FEATURES + ACTIONS (mirrors features.py) ============
var N_PLANES = 16, N_GLOBAL = 27;   // fylt inn av export.py
var REL_BASE = 0, MOVE_BASE = 180, SPEC_BASE = 180 + 8100;
var CLASSES = ['M', 'K', 'Q', 'k'];
var FIRST_PASS = [[], []];
function firstOf(pl, sq) {
  var m = FIRST_PASS[pl];
  if (!m.length) {
    for (var t = 0; t < 60; t++) {
      var s = SS.soldierAt(pl, t);
      if (m[s] === undefined) m[s] = t;
    }
  }
  return m[sq];
}
function encodeState(st) {
  var pl = new Float32Array(N_PLANES * 45);
  function S(i, r, c) { pl[i * 45 + r * 15 + c] = 1; }
  function addc(i, r, c, v) { pl[i * 45 + r * 15 + c] += v; }
  for (var i = 0; i < st.pieces.length; i++) {
    var p = st.pieces[i];
    if (p.captured) continue;
    var sq = p.t === 's' ? SS.soldierAt(p.o, p.at) : p.at;
    var q = SS.pt(sq), r = q.row, c = q.col;
    if (p.t === 's') {
      if (!p.released) S(2 + p.o, r, c);
      else {
        S(p.o, r, c);
        addc(12 + p.o, r, c, 1 / 15);
        if (r === 1) {
          var f = firstOf(p.o, sq);
          if (f !== undefined && p.at % 60 !== f) S(14 + p.o, r, c);
        }
      }
    } else if (p.t === 'q') {
      S(p.released ? (4 + p.o) : (6 + p.o), r, c);
    } else if (p.t === 'k') {
      S(p.o === 0 ? 8 : (p.o === 1 ? 9 : 10), r, c);
    }
  }
  var rk = SS.activeRank(st), v = SS.activeValue(st);
  if (st.phase === 'move' && rk !== null && rk !== undefined) {
    if (rk === SS.RANK.X) S(11, 0, 0);
    else if (rk === SS.RANK.III) S(11, 0, 1);
    else S(11, 0, 2);
  }
  var g = new Float32Array(N_GLOBAL);
  var me = st.turn, foe = 1 - me;
  g[0] = st.turn === 0 ? 1 : -1;
  g[1] = st.kills[me] / 15;                       // POV-relativt (mi side fyrst)
  g[2] = st.kills[foe] / 15;
  // UTLØYSTE soldatar, ikkje «i live»: heimebrikker er trygge og gjev ingen
  // mobilitet. Talet på heimebrikker er implisitt 15 − utløyste − slagtekne.
  g[3] = SS.aliveSoldiers(st, me).filter(function (p) { return p.released; }).length / 15;
  g[4] = SS.aliveSoldiers(st, foe).filter(function (p) { return p.released; }).length / 15;
  g[5] = Math.min(st.moves, 200) / 200;
  var qm = SS.queen(st, me), qf = SS.queen(st, foe);
  g[6] = (qm && qm.released) ? 1 : 0;   // UTLØYST og POV-relativ (jf. features.py)
  g[7] = (qf && qf.released) ? 1 : 0;
  g[8] = (st.dice ? st.dice.filter(function (d) { return d === 'X'; }).length : 0) / 3;
  g[9] = st.winner === null || st.winner === undefined ? 1 : (st.winner === st.turn ? 1 : -1);

  // ---- kongedoktrinen + terningane (spegl av features.py) --------------
  // NB: alt nedanfor må reknast UTAN å endre stillinga til kallaren.
  var k = SS.king(st);
  var mine = (k && k.o === me), theirs = (k && k.o === foe);
  g[10] = mine ? 1 : 0;
  g[11] = theirs ? 1 : 0;
  if (mine) {
    var foes = SS.aliveSoldiers(st, foe);
    var best = 99;
    for (var fi = 0; fi < foes.length; fi++) {
      var fs = SS.soldierAt(foes[fi].o, foes[fi].at);
      var d = cheb(k.at, fs);
      if (d < best) best = d;
    }
    if (best < 99) g[12] = 1 - Math.min(best, 14) / 14;
  }
  var us = usableAndCapture(st, foe);
  if (qm && qm.released && !qm.captured) {
    g[13] = us.caps[qm.at] ? 1 : 0;              // dronninga er takeleg NO
  }
  g[14] = DICE_USE_PROB[us.mask];                 // friheit i neste kast
  g[15] = st.nesseby ? 1 : 0;                     // regelmodus (Nesseby av/på)
  // g[16]/g[17] = bonderisiko: kor stor del av kvar side sine utløyste soldatar
  // som står der motstandaren kan slå dei i neste trekk. `caps` er alt rekna ut
  // for fienden; vi treng same tabell for mi eiga side.
  var usMe = usableAndCapture(st, me);
  var expMe = 0, expFoe = 0;
  for (var si = 0; si < st.pieces.length; si++) {
    var q = st.pieces[si];
    if (q.t !== 's' || !q.released || q.captured) continue;
    var sq = SS.soldierAt(q.o, q.at);
    if (q.o === me) { if (us.caps[sq]) expMe++; }
    else { if (usMe.caps[sq]) expFoe++; }
  }
  g[16] = expMe / 15;
  g[17] = expFoe / 15;

  // ---- KAISER-0: syklusposisjon, slott-avstand, terningar, Nesseby-port
  // (spegl av features.py g[18..26]; alt rekt ut frå stillingsdata åleine
  //  — pass-streak og andre felt utanfor referee-en høyrer ikkje heime.)
  // g[18]/g[19] = snitt syklusposisjon (p.at, 0..59) for utløyste soldatar.
  function meanPos(side) {
    var ps = SS.aliveSoldiers(st, side).filter(function (p) { return p.released; });
    if (!ps.length) return 0;
    var s = 0;
    for (var mi = 0; mi < ps.length; mi++) s += ps[mi].at / 60;
    return s / ps.length;
  }
  g[18] = meanPos(me);
  g[19] = meanPos(foe);
  // g[20] = kongen sin avstand frå slottet H2, snudd (1.0 = heime).
  if (k) g[20] = 1 - Math.min(cheb(k.at, 22), 14) / 14;
  // g[21] = dronninga mi sin avstand frå heimfeltet (L2=18 / D2=26), snudd.
  if (qm) g[21] = 1 - Math.min(cheb(qm.at, me === 0 ? 18 : 26), 14) / 14;
  // g[22] = ubrukte X-terningar i kastet /3.
  var xLeft = 0;
  for (var di = 0; di < Math.min(3, (st.dice || []).length); di++) {
    if (!st.used[di] && st.dice[di] === 'X') xLeft++;
  }
  g[22] = xLeft / 3;
  // g[23] = aktiv terningverdi /3.
  g[23] = (v || 0) / 3;
  // g[24] = brukbare terningar att i handa /3 (dice_left — same tal i
  //  begge refereear; pass-streak finst ikkje i JS og kan ikkje vere trekk).
  g[24] = (SS.diceLeft ? SS.diceLeft(st)
                       : (st.dice || []).filter(function (d, i2) { return !st.used[i2] && d !== '_'; }).length) / 3;
  // g[25]/g[26] = NESSEBY-NØKLELEN: porten for landingskap av kongen.
  //  g[25] = mine soldatar på FIENDEN sin heimrad; g[26] = fienden sine
  //  soldatar på MI heimrad. (rad: menn heime = 0, koner heime = 2.)
  var gateMe = 0, gateFoe = 0;
  var foeRow = (me === 0) ? 2 : 0;        // fienden sin heimrad
  var myRow = (me === 0) ? 0 : 2;         // mi heimrad
  for (var gi = 0; gi < st.pieces.length; gi++) {
    var qp = st.pieces[gi];
    if (qp.t !== 's' || !qp.released || qp.captured) continue;
    var gsq = SS.soldierAt(qp.o, qp.at), grow = SS.pt(gsq).row;
    if (qp.o === me) { if (grow === foeRow) gateMe++; }
    else { if (grow === myRow) gateFoe++; }
  }
  g[25] = gateMe / 15;
  g[26] = gateFoe / 15;
  return { planes: pl, glob: g };
}

function cheb(a, b) {
  var pa = SS.pt(a), pb = SS.pt(b);
  return Math.max(Math.abs(pa.col - pb.col), Math.abs(pa.row - pb.row));
}

// Sannsynet for at eit kast har minst éin terning sida kan nytte, gjeve
// kva fjes ho kan nytte i det heile (bit 0 = X, bit 1 = II, bit 2 = III).
var DICE_USE_PROB = [0.0, 0.5781, 0.5781, 0.8750, 0.5781, 0.8750, 0.8750, 0.9844];

// Kva terningverdiar kan `side` nytte, og kva felt kan ho slå på no?
// (same som _usable_mask/_capture_squares i features.py)
function usableAndCapture(st, side) {
  var save = { dice: st.dice ? st.dice.slice() : null,
               used: st.used ? st.used.slice() : null,
               phase: st.phase, turn: st.turn };
  var mask = 0, caps = {};
  try {
    st.turn = side; st.phase = 'move';
    var faces = [['X', 1], ['II', 2], ['III', 3]];
    for (var i = 0; i < 3; i++) {
      st.dice = [faces[i][0], '_', '_'];
      st.used = [false, true, true];
      var pool = SS.legalMoves(st, side);
      for (var j = 0; j < pool.length; j++) {
        var mv = pool[j];
        if (mv.v === faces[i][1]) mask |= (1 << (faces[i][1] - 1));
        var land = SS.moveDest(st, mv);
        var on = SS.occ(st, land);
        for (var oi = 0; oi < on.length; oi++) {
          var q = on[oi];
          if (q.o != null && q.o !== side && q.id !== mv.pid) {
            caps[land] = (caps[land] || []).concat([faces[i][1]]);
          }
        }
      }
    }
  } finally {
    st.dice = save.dice; st.used = save.used; st.phase = save.phase; st.turn = save.turn;
  }
  return { mask: mask, caps: caps };
}
function letterOf(p) {
  return p.t === 'q' ? 'Q' : (p.t === 'k' ? 'k' : (p.o === 0 ? 'M' : 'K'));
}
function moveId(st, mv) {
  var p = SS.piece(st, mv.pid);
  if (mv.kind === 'rel') {
    var cls = p.t === 's' ? 0 : 1;
    var target;
    if (p.t === 's') target = SS.soldierAt(p.o, p.at + 1);
    else {
      var r1 = SS.pathFor(st, p, mv.dir, 1);
      target = r1.path[r1.path.length - 1];
    }
    return (p.o === 0 ? 0 : 90) + cls * 45 + target;
  }
  var L = letterOf(p), frm, to;
  if (p.t === 's') {
    frm = SS.soldierAt(p.o, p.at);
    to = SS.soldierAt(p.o, p.at + mv.v);
  } else if (mv.to !== undefined && mv.to !== null) {
    frm = p.at; to = mv.to;
  } else {
    var r2 = SS.pathFor(st, p, mv.dir, mv.v);
    frm = p.at; to = r2.path[r2.path.length - 1];
  }
  return MOVE_BASE + CLASSES.indexOf(L) * 2025 + frm * 45 + to;
}
function legalIds(st) {
  if (st.winner !== null) return [];
  var out = [], seen = {};
  if (st.phase === 'roll') { out.push([SPEC_BASE, { kind: 'pass' }]); return out; }
  var lms = SS.legalMoves(st, st.turn);
  for (var i = 0; i < lms.length; i++) {
    var aid = moveId(st, lms[i]);
    if (!seen[aid]) { seen[aid] = 1; out.push([aid, lms[i]]); }
  }
  if (SS.canRerollX(st)) out.push([SPEC_BASE + 1, { kind: 'reroll' }]);
  if (!out.length) out.push([SPEC_BASE, { kind: 'pass' }]);
  return out;
}

// ==================== NET (pure-JS mirror of model.py forward) ============
function b64F32(b64) {
  var bin = atob(b64);
  var a = new Uint8Array(bin.length);
  for (var i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
  return new Float32Array(a.buffer);
}
var EPS = 1e-5, CFG = null, T = null, FOLD = null;
function loadWeights(w) {
  CFG = w.meta.cfg;
  T = {};
  Object.keys(w.tensors).forEach(function (k) { T[k] = b64F32(w.tensors[k]); });
  foldAll();
}
// BatchNorm (eval-modus) er ein affin transform per kanal, so han kan faldast
// inn i konvolusjonen føre: W' = W·sc, b' = b·sc + sh. Same matematikk, men
// éin pass over aktiveringane i staden for to.
function foldConv(wKey, bKey, bnPfx, inC, outC, k) {
  var W = T[wKey], b = bKey ? T[bKey] : null;
  var g = T[bnPfx + '.weight'], be = T[bnPfx + '.bias'];
  var mu = T[bnPfx + '.running_mean'], va = T[bnPfx + '.running_var'];
  var n = inC * k * k, W2 = new Float64Array(outC * n), b2 = new Float64Array(outC);
  for (var oc = 0; oc < outC; oc++) {
    var sc = g[oc] / Math.sqrt(va[oc] + EPS);
    for (var i = 0; i < n; i++) W2[oc * n + i] = W[oc * n + i] * sc;
    b2[oc] = (b ? b[oc] : 0) * sc + (be[oc] - mu[oc] * sc);
  }
  return { W: W2, b: b2, inC: inC, outC: outC, k: k };
}
function foldAll() {
  var ch = CFG.ch;
  FOLD = { inp: foldConv('inp.weight', null, 'inp_bn', N_PLANES, ch, 3), trunk: [] };
  for (var i = 0; i < CFG.blocks; i++) {
    var p = 'trunk.' + i;
    FOLD.trunk.push([foldConv(p + '.c1.weight', null, p + '.b1', ch, ch, 3),
                     foldConv(p + '.c2.weight', null, p + '.b2', ch, ch, 3)]);
  }
  FOLD.pol = foldConv('pol_conv.weight', 'pol_conv.bias', 'pol_bn', ch, 8, 1);
  FOLD.val = foldConv('val_conv.weight', 'val_conv.bias', 'val_bn', ch, 4, 1);
}
// 3×15-brett, padding 1 (k=3) eller 0 (k=1). Den indre løkka går over ei
// samanhengande rad utan greinsjekk; akkumulering i float64 som før.
var BH = 3, BW = 15, BHW = 45;
function convFast(x, F, out) {
  var W = F.W, inC = F.inC, outC = F.outC, k = F.k, kk = k * k, n = inC * kk;
  for (var oc = 0; oc < outC; oc++) {
    var ob = oc * BHW, bias = F.b[oc];
    for (var j = 0; j < BHW; j++) out[ob + j] = bias;
    var wb = oc * n;
    for (var ic = 0; ic < inC; ic++) {
      var xb = ic * BHW;
      if (k === 1) {
        var w0 = W[wb + ic];
        for (var j2 = 0; j2 < BHW; j2++) out[ob + j2] += w0 * x[xb + j2];
        continue;
      }
      var wi = wb + ic * 9;
      for (var a = 0; a < 3; a++) {
        for (var oh = 0; oh < BH; oh++) {
          var ih = oh + a - 1;
          if (ih < 0 || ih >= BH) continue;
          var orow = ob + oh * BW, irow = xb + ih * BW;
          var wl = W[wi + a * 3], wm = W[wi + a * 3 + 1], wr = W[wi + a * 3 + 2];
          // ow=0: berre midt+høgre; ow=14: berre venstre+midt
          out[orow] += wm * x[irow] + wr * x[irow + 1];
          for (var ow = 1; ow < BW - 1; ow++) {
            out[orow + ow] += wl * x[irow + ow - 1] + wm * x[irow + ow] + wr * x[irow + ow + 1];
          }
          out[orow + BW - 1] += wl * x[irow + BW - 2] + wm * x[irow + BW - 1];
        }
      }
    }
  }
  return out;
}
function reluInplace(t) { for (var i = 0; i < t.length; i++) if (t[i] < 0) t[i] = 0; return t; }
function linear(t, W, b, nIn, nOut) {
  var o = new Float32Array(nOut);
  for (var o2 = 0; o2 < nOut; o2++) {
    var s = b[o2], w = o2 * nIn;
    for (var i = 0; i < nIn; i++) s += W[w + i] * t[i];
    o[o2] = s;
  }
  return o;
}
var BUF = null;
function netForward(planes, glob, valueOnly) {
  var ch = CFG.ch, hw = BHW, n = ch * hw, k;
  if (!BUF || BUF.n !== n) {
    BUF = { n: n, x: new Float64Array(n), y: new Float64Array(n), y2: new Float64Array(n),
            p: new Float64Array(8 * hw), v: new Float64Array(4 * hw) };
  }
  var x = BUF.x, y = BUF.y, y2 = BUF.y2;
  convFast(planes, FOLD.inp, x);
  for (k = 0; k < n; k++) if (x[k] < 0) x[k] = 0;
  for (var i = 0; i < CFG.blocks; i++) {
    convFast(x, FOLD.trunk[i][0], y);
    for (k = 0; k < n; k++) if (y[k] < 0) y[k] = 0;
    convFast(y, FOLD.trunk[i][1], y2);
    for (k = 0; k < n; k++) { var s = y2[k] + x[k]; x[k] = s < 0 ? 0 : s; }
  }
  var policy = null;
  if (!valueOnly) {
    var ph = 8 * hw, pt2 = convFast(x, FOLD.pol, BUF.p);
    var pcat = new Float32Array(ph + N_GLOBAL);
    for (k = 0; k < ph; k++) pcat[k] = pt2[k] < 0 ? 0 : pt2[k];
    pcat.set(glob, ph);
    var p1 = reluInplace(linear(pcat, T['pol_fc.weight'], T['pol_fc.bias'], ph + N_GLOBAL, CFG.fc));
    policy = linear(p1, T['pol_out.weight'], T['pol_out.bias'], CFG.fc, SPEC_BASE + 2);
  }
  var vh = 4 * hw, vt = convFast(x, FOLD.val, BUF.v);
  var vcat = new Float32Array(vh + N_GLOBAL);
  for (k = 0; k < vh; k++) vcat[k] = vt[k] < 0 ? 0 : vt[k];
  vcat.set(glob, vh);
  var v1 = reluInplace(linear(vcat, T['val_fc1.weight'], T['val_fc1.bias'], vh + N_GLOBAL, CFG.fc));
  var vf = linear(v1, T['val_fc2.weight'], T['val_fc2.bias'], CFG.fc, 1);
  return { policy: policy, value: Math.tanh(vf[0]) };
}

// ==================== S-UCI LOOP (referee-checked, spec §4-5) =============
var START_FEN = 'g-g-g-g-g-g-g-g-g-g-g-g-g-g-g/.-.-.-d-.-.-.-N-.-.-.-q-.-.-./m-m-m-m-m-m-m-m-m-m-m-m-m-m-m w roll - 000 H2 0:0 0 *';
var ENGINE_NAME = 'BLANKA.7';   // settast ved eksport (--name)
var st = SS.fromFEN(START_FEN);
var dbg = false, ilStreak = 0;
var LA = 4;              // 0 = rein policy (moment); k = 1-ply verdilookahead på k+1 trekk
var DEEP = 0;            // 0 = av; m > 0 = 2-ply: motstandaren sine m beste svar vert rekna med
var CAP_MARGIN = 0.12;   // trygt slag innanfor denne verdimarginen av beste trekk vert valt
var NESSBY = false;      // regelmodus når stillinga kjem frå FEN (S-UCI/eval)
var REROLL_EVAL = 0;     // 0 = gamal oppførsel (reroll berre når tvungen)
                         // 1 = 64-rollsforventning samanlikna med trekka
                         // 2 = som 1, men krev REROLL_MARGIN over beste trekk
var REROLL_MARGIN = 0.0; // margin som krevst for å omkaste framfor beste trekk
var DEC = { X: 'X', '2': 'II', '3': 'III', '_': '_' };  // wire-faces -> interne fjes (som i ref)

function encode(st_, mv) {
  var p = SS.piece(st_, mv.pid);
  if (p.t === 's') {
    var from = SS.soldierAt(p.o, p.at);
    var to = SS.soldierAt(p.o, p.at + (mv.kind === 'rel' ? 1 : mv.v));
    return SS.name(from) + '-' + SS.name(to);
  }
  if (mv.to !== undefined && mv.to !== null) return SS.name(p.at) + '-' + SS.name(mv.to);
  var r = SS.pathFor(st_, p, mv.dir, mv.v);
  if (!r.legal || !r.path.length) return null;
  return SS.name(p.at) + '-' + SS.name(r.path[r.path.length - 1]);
}
function poolStrings(st_) {
  var seen = {}, o = [];
  SS.legalMoves(st_, st_.turn).forEach(function (mv) {
    var s = encode(st_, mv);
    if (s && !seen[s]) { seen[s] = 1; o.push(s); }
  });
  return o;
}
function decode(st_, s) {
  var parts = s.split('-');
  if (parts.length !== 2) return null;
  var from = SS.sqOfName(parts[0]), to = SS.sqOfName(parts[1]);
  if (from < 0 || to < 0) return null;
  var lms = SS.legalMoves(st_, st_.turn);
  for (var i = 0; i < lms.length; i++) if (encode(st_, lms[i]) === s) return lms[i];
  return null;
}
function applyToken(st_, tok, words, i) {
  if (tok === 'roll') {
    var faces = [words[i + 1], words[i + 2], words[i + 3]].map(function (f) {
      if (!DEC[f]) throw new Error('ulovleg terning «' + f + '»');
      return DEC[f];
    });
    st_.dice = faces;
    st_.used = faces.map(function (d) { return d === '_'; });
    st_.diceBy = st_.turn;
    st_.phase = 'move';
    return 4;
  }
  if (tok === 'pass') { SS.passRemaining(st_); SS.settle(st_); return 1; }
  if (tok === 'reroll') return 1;
  if (tok === 'resign') { st_.winner = 1 - st_.turn; st_.winReason = 'overgivelse'; st_.phase = 'over'; return 1; }
  if (/^[A-O][123]-[A-O][123]$/.test(tok)) {
    var mv = decode(st_, tok);
    if (!mv) throw new Error('ulovleg trekk «' + tok + '»');
    SS.applyMove(st_, mv); SS.settle(st_);
    return 1;
  }
  throw new Error('ukjend token «' + tok + '»');
}
function parsePosition(words) {
  var i = 1, s2;
  if (words[i] === 'startpos') { s2 = SS.fromFEN(START_FEN); i++; }
  else if (words[i] === 'fen') {
    var rest = words.slice(i + 1);
    var mIx = rest.indexOf('moves');
    var fen = mIx >= 0 ? rest.slice(0, mIx).join(' ') : rest.join(' ');
    s2 = SS.fromFEN(fen);
    i = mIx >= 0 ? i + 1 + mIx + 1 : words.length;
  } else throw new Error('position: startpos|fen');
  // Regelmodus: FEN-en ber ikkje Nesseby-flaget, so det kjem frå setoption.
  // (I appen vert motoren kalla med stillinga direkte, og då er st.nesseby alt sett.)
  if (NESSBY) s2.nesseby = true;
  if (words[i] === 'moves') i++;
  while (i < words.length) i += applyToken(s2, words[i], words, i);
  return s2;
}
function valueOf(st_) {
  // verd frå sida-som-skal-trekke sitt syn
  if (st_.winner !== null && st_.winner !== undefined) return st_.winner === st_.turn ? 1 : -1;
  var e = encodeState(st_);
  return netForward(e.planes, e.glob).value;
}
// Eitt trekk framover med verdinettet (valfritt, option Lookahead=k): dei k
// beste policy-trekka vert spela på ein KLON av den ekte tilstanden, og
// barnestillinga vert verdsett av verdinettet (med forteikn for kven som
// trekker). Politikk-hovudet er trena på utfallsvekta mål, men er svakt åleine;
// verdinettet ber informasjonen som ikkje hamnar i argument-maks.
// Kan motstandaren slå den brikka vi netto flytta, med ein av terningverdiane
// 1-3? (Bruka berre i materialsklausa; billig: éin trekk-generering per verdi.)
function opponentCanTakeBack(ch, mv) {
  var p = SS.piece(ch, mv.pid);
  if (!p || p.captured) return true;
  var sq = p.t === 's' ? SS.soldierAt(p.o, p.at) : p.at;
  var save = { dice: ch.dice ? ch.dice.slice() : null,
               used: ch.used ? ch.used.slice() : null, phase: ch.phase, turn: ch.turn };
  var taken = false;
  try {
    ch.phase = 'move';
    var faces = [['X', 1], ['II', 2], ['III', 3]];
    for (var i = 0; i < 3 && !taken; i++) {
      ch.dice = [faces[i][0], '_', '_'];
      ch.used = [false, true, true];
      var pool = SS.legalMoves(ch, 1 - p.o);        // p.o = sida som netto flytta
      for (var j = 0; j < pool.length; j++) {
        if (SS.moveDest(ch, pool[j]) === sq && pool[j].pid !== mv.pid) { taken = true; break; }
      }
    }
  } finally {
    ch.dice = save.dice; ch.used = save.used; ch.phase = save.phase; ch.turn = save.turn;
  }
  return taken;
}

function childValue(ch, rootTurn) {
  if (ch.winner !== null && ch.winner !== undefined) return ch.winner === rootTurn ? 1 : -1;
  var v = valueOf(ch);
  // Materialblending (KAISER.1): stillingsnettet pluss justerbart materiale.
  // Standard blend=0: NAIS.9-oppførselen er uendra; KAISER slår det på med
  // `setoption name Material value ...`. blend=0 gjev nøyaktig gamal kodeveg
  // (materiale reknast ikkje ein gong), so alt som er validert med NAIS.9
  // held seg til KAISER er godteken.
  if (MAT.blend !== 0) v = clamp1(v + MAT.blend * materialSum(ch));
  return ch.turn === rootTurn ? v : -v;
}
// ---- MATERIELLE VERDIAR (spegl av sahkku_ai/materials.py) ----------------
// Justerbare i sanntid: `setoption name Material value qActPerS=-0.05,...`
// POV-DELTT: våre brikker +, deira − (FORLELESGNAD, ikkje invent-list).
// Dronninga sin pris er SKALERT etters Lars sine reglar: fleire eigne
// soldatar, fleire brikker på brettet, og kongen borte frå slottet gjer
// aktiveringa stadig farlegare. FIENDEN sin utløyste dronning er GEVINST.
var MAT_DEFAULT = {
  sHome: 0.02, sAct: 0.05, qHome: 0.05,
  qActBase: -0.08, qActPerS: -0.035, qActDen: -0.005, qActNoKing: -0.12,
  qActEnemy: 0.14, king: 0.04, kFar: -0.03, blend: 0.30
};
var MAT = /*§MATERIAL§*/MAT_DEFAULT;
var KING_NEAR = 4;
function materialSum(st_) {
  var me = st_.turn, s = 0, mine = 0, n = 0, kp = null;
  var i, p;
  for (i = 0; i < st_.pieces.length; i++) {
    p = st_.pieces[i];
    if (p.captured) continue;
    n++;
    if (p.t === 's' && p.o === me) mine++;
    if (p.t === 'k' && p.o === me) kp = p;   // berre MIN konge vernar dronninga
  }
  // Lars: «viss du ikkje kontrollerer kongen, er det nesten umogleg å verne
  // dronninga» — ANTAN manglande eigen konge, eller kongen langt frå slottet
  var kingFar = !kp || Math.min(cheb(kp.at, SS.CASTLE), 14) > KING_NEAR;
  for (i = 0; i < st_.pieces.length; i++) {
    p = st_.pieces[i];
    if (p.captured || p.o === null) continue;   // nøytral konge tel ikkje
    var sign = p.o === me ? 1 : -1;
    if (p.t === 's') s += sign * (p.released ? MAT.sAct : MAT.sHome);
    else if (p.t === 'q') {
      if (!p.released) s += sign * MAT.qHome;
      else if (p.o === me) s += MAT.qActBase + MAT.qActPerS * mine + MAT.qActDen * n +
                             (kingFar ? MAT.qActNoKing : 0);
      else s += MAT.qActEnemy;
    }
    else if (p.t === 'k') s += sign * (MAT.king + MAT.kFar * (Math.min(cheb(p.at, SS.CASTLE), 14) / 14));
  }
  return s;
}
function clamp1(x) { return x < -1 ? -1 : (x > 1 ? 1 : x); }
function applyMatOption(oval) {
  var parts = oval.replace(/;/g, ',').split(',');
  for (var i = 0; i < parts.length; i++) {
    var kv = parts[i].split('=');
    if (kv.length !== 2) continue;
    var k = kv[0].trim();
    if (MAT[k] !== undefined) { var x = parseFloat(kv[1]); if (!isNaN(x)) MAT[k] = x; }
  }
}

function matStr() {
  return Object.keys(MAT_DEFAULT).map(function (k) { return k + '=' + MAT[k]; }).join(',');
}

// 2-ply: etter vårt trekk er motstandaren i tur. Verdistett vårt trekk som
// det VERSTE motstandaren kan gjere mot oss, blant dei m beste svara hans
// (etter policy). Det fangar t.d. «trekket mitt ser bra ut, men han tek
// dronninga mi neste gong» — noko 1-ply lookahead ikkje ser.
function deepScore(ch, rootTurn, m) {
  var ids = legalIds(ch);
  if (!ids.length) return childValue(ch, rootTurn);
  var real = [];
  for (var i = 0; i < ids.length; i++) if (ids[i][0] < SPEC_BASE) real.push(ids[i]);
  if (!real.length) return childValue(ch, rootTurn);   // berre pass/reroll
  var e = encodeState(ch), f = netForward(e.planes, e.glob);
  real.sort(function (a, b) { return f.policy[b[0]] - f.policy[a[0]]; });
  var worst = Infinity;
  for (var j = 0; j < Math.min(m, real.length); j++) {
    var tok = encode(ch, real[j][1]);
    if (!tok) continue;
    var g = SS.deserialize(SS.serialize(ch));
    var mv2 = decode(g, tok);
    if (!mv2) continue;
    SS.applyMove(g, mv2); SS.settle(g);
    var v = childValue(g, rootTurn);
    if (v < worst) worst = v;
  }
  return worst === Infinity ? childValue(ch, rootTurn) : worst;
}

// ---- REROLL-EVALUERING (KAISER.1): 64-rollsforventning ==================
// Ein omkast av eit X-terning er ein SANSLIGKnute: verdien er forventinga
// over det neste kastet. Terningane er 4-siders (X, II, III, blank) — 4^3 =
// 64 like sannsynlege utfall. For KVART utfall spelar vi det beste policy-
// svaret (djupt etter LA/DEEP) og tek verdien; gjennomsnittet er verdien av
// å omkaste. Sammenliknast med beste verkelege trekk i pick().
// 64 grunutfall dekkjer heile fordelinga (XII+XIII+XIII... er ikkje
// eigne utfall — kvar terning er X/II/III/blank), så dette er EKSAKT, ikkje
// sampling. Kostnad: 64 × (éin policy-evaluering + opp til LA barn) — berre
// på stillinger der X kan omkastast.
function rollFaces() {
  if (!rollFaces._f) {
    var f = [];
    for (var a = 0; a < 4; a++) for (var b = 0; b < 4; b++) for (var c = 0; c < 4; c++) {
      f.push([SS.DICE[a], SS.DICE[b], SS.DICE[c]]);
    }
    rollFaces._f = f;
  }
  return rollFaces._f;
}
function rerollValue(st_, root, depth) {
  // Verdi av å omkaste eit ubrukt X: 64 like sannsynlege fjes, beste
  // policy-svar eitt trekk djupt, memoert (utfalla går att på tvers av
  // heile treet). Utan røyr: omkasten er berre ein ny kastfase-forventning.
  var faces = rollFaces(), sum = 0;
  for (var i = 0; i < faces.length; i++) {
    var g = SS.deserialize(SS.serialize(st_));
    var slotIx = -1;
    for (var s = 0; s < 3; s++) if (g.dice[s] === 'X' && !g.used[s]) { slotIx = s; break; }
    if (slotIx < 0) return -Infinity;
    g.dice = g.dice.slice(); g.used = g.used.slice();
    g.dice[slotIx] = faces[i][0];
    g.used[slotIx] = (faces[i][0] === '_');
    // Dei andre terningane står URANDA (rerollX byter berre X-feltet), og
    // allereie brukte felt verer BLI brukte.
    g.phase = 'move';
    var ids = legalIds(g);
    var real = [];
    for (var j = 0; j < ids.length; j++) if (ids[j][0] < SPEC_BASE) real.push(ids[j]);
    var v;
    if (!real.length) {
      // inga røyr med dette fjeset: omkast = ny kastfase for same side
      var gr = SS.deserialize(SS.serialize(g));
      gr.dice = []; gr.used = []; gr.phase = 'roll';
      v = (depth <= 0 || gr.winner != null) ? leafRoot(gr, root)
                                            : rollPhaseValue(gr, root, depth, false);
    } else {
      var fr = memoEval(g);
      real.sort(function (a, b) { return fr.policy[b[0]] - fr.policy[a[0]]; });
      var top = real.slice(0, Math.min(3, real.length));
      var best = -Infinity;
      for (var t = 0; t < top.length; t++) {
        var tok = encode(g, top[t][1]);
        if (!tok) continue;
        var h = SS.deserialize(SS.serialize(g));
        var mv = decode(h, tok);
        if (!mv) continue;
        SS.applyMove(h, mv); SS.settle(h);
        var cv = (depth <= 1 || h.winner != null)
          ? leafRoot(h, root) : searchPos(h, root, depth - 1, -Infinity, Infinity);
        if (cv > best) best = cv;
      }
      v = best === -Infinity ? leafRoot(g, root) : best;
    }
    sum += v;
  }
  return sum / faces.length;
}
function evalReroll(st_, root, depth) {
  // spelarkommandoen (go) brukar depth=0; scorefen-søket tek med djupet sitt
  return rerollValue(st_, root, depth === undefined ? 0 : depth);
}

// ---- SCOREFEN-SØK (KAISER.1): alpha-beta med policy-ordning =============
// scoreSearch(st, root, depth, alfa, beta): verdi frå `root` si side.
//  * Blad (depth=0): netten (+materiale), forteikn for kven som søkjer.
//  * Trekkfase: verkelege trekk, policy-ordna, breidd W=6; alpha-beta-
//    klipping. Reroll av X er ein SANSLIGKnute med verdi = 64-forventning
//    (rerollValue) og tek del i MAX-leddet som alle andre trekk.
//  * Kastfase (ingen terning kasta): forventa verdi = gjennomsnitt over
//    64 kva-kast-utfall (same utfallsrom som terningane). Kvart utfall
//    searchast vidare med eitt trekk djupare.
//  * Pass (inga røyr): kasta vert avslutta, turden byter; verdien er
//    stillinga etter passet søkt med djupde-1.
// FART (KAISER.1): netForward er ~100 ms i rein JS (~22M MACs). Full breidd
//  av 64-utslaget ved kvar knute eksploderer (64² per trekkpar). Konvensjon:
//  i KASTFASEN er verdien = gjennomsnitt over 64 utslag av BESTE POLICY-SVAR
//  eitt trekk djupt (standard for terningspill: «best response»), ikkje
//  fullgjera søk under kvart utslag. Kvart utslag er memoert — dei same
//  stillingane går att på tvers av syskenknuter, så memoen gjer kastfasen
//  til ~64+64 netto-evalueringar PR SIDE-TUR (ikkje per trekk).
//  I TREKKFASA: policy-ordna breidd 6 med alpha-beta (EXACT/LOW/UPPER i TT).
//  NODE_TAK tel netto-evalueringar; ved takket vert bladet brukt og svaret
//  er ei grense (oppgitt som `cap=1` i info-linja).
var MEMO = new Map(), MEMO_CAP = 4000;
var TT = new Map(), TT_CAP = 60000;
var NODES = 0, NODE_TAK = 4000;
function memoEval(st_) {
  var key = SS.serialize(st_);
  var hit = MEMO.get(key);
  if (hit !== undefined) { MEMO.delete(key); MEMO.set(key, hit); return hit; }
  var e = encodeState(st_);
  var r = netForward(e.planes, e.glob);
  hit = { enc: e, policy: r.policy, value: r.value };
  NODES++;
  MEMO.set(key, hit);
  if (MEMO.size > MEMO_CAP) { var it = MEMO.keys().next(); if (!it.done) MEMO.delete(it.value); }
  return hit;
}
function blended(st_, rawValue) {
  return MAT.blend !== 0 ? clamp1(rawValue + MAT.blend * materialSum(st_)) : rawValue;
}
function leafRoot(ch, root) {
  // bladverdi frå rota si side (netten tel frå sida-som-trekkjer)
  var v = blended(ch, memoEval(ch).value);
  return ch.turn === root ? v : -v;
}
var SEARCH_W = 6;

// Kastfase: 64-utslagsforventning over beste policy-svar (memoert per utslag).
// rerollOk=false: kastet er ALLEREIE omkasta (éin omkast per kast) — då
// vert ikkje omkastet tilbodt att (lèt òg som stoppar gjensidig reskursjon).
function rollPhaseValue(ch, root, depth, rerollOk) {
  var faces = rollFaces(), sum = 0;
  for (var i = 0; i < faces.length; i++) {
    var g = SS.deserialize(SS.serialize(ch));
    g.dice = faces[i].slice();
    g.used = g.dice.map(function (d) { return d === '_'; });
    g.diceBy = g.turn;
    g.phase = 'move';
    var ids = legalIds(g);
    var real = [];
    for (var j = 0; j < ids.length; j++) if (ids[j][0] < SPEC_BASE) real.push(ids[j]);
    var v;
    if (!real.length) {
      if (rerollOk !== false && SS.canRerollX(g)) {
        v = rerollValue(g, root, depth);         // omkast-innslaget i kastfasen
      } else {
        var gp = SS.deserialize(SS.serialize(g));
        SS.passRemaining(gp);
        v = (depth <= 1 || gp.winner != null) ? leafRoot(gp, root)
                                              : searchPos(gp, root, depth - 1, -Infinity, Infinity);
      }
    } else {
      var fr = memoEval(g);
      real.sort(function (a, b) { return fr.policy[b[0]] - fr.policy[a[0]]; });
      var tok = encode(g, real[0][1]);
      var h = SS.deserialize(SS.serialize(g));
      var mv = tok ? decode(h, tok) : null;
      if (!mv) { v = leafRoot(g, root); }
      else {
        SS.applyMove(h, mv); SS.settle(h);
        v = (depth <= 1 || h.winner != null) ? leafRoot(h, root)
                                             : searchPos(h, root, depth - 1, -Infinity, Infinity);
      }
    }
    sum += v;
  }
  return sum / faces.length;
}

// Trekkfase: policy-ordna alpha-beta, breidd W; reroll som MAX-opning.
function searchMoves(ch, root, depth, alfa, beta) {
  var key = SS.serialize(ch) + '|' + depth;
  var tt = TT.get(key);
  if (tt !== undefined) {
    if (tt.f === 0) return tt.v;
    if (tt.f === 1 && tt.v >= beta) return tt.v;    // LOW ( Cause-clipped
    if (tt.f === 2 && tt.v <= alfa) return tt.v;    // UPPER
    alfa = Math.max(alfa, tt.v); beta = Math.min(beta, tt.v);
  }
  var ids = legalIds(ch);
  var real = [];
  for (var i = 0; i < ids.length; i++) if (ids[i][0] < SPEC_BASE) real.push(ids[i]);
  var fr = memoEval(ch);
  if (real.length) {
    real.sort(function (a, b) { return fr.policy[b[0]] - fr.policy[a[0]]; });
    real = real.slice(0, SEARCH_W);
  }
  var isMax = (ch.turn === root);
  var best = isMax ? -Infinity : Infinity;
  var a = alfa, b = beta;
  for (var r = 0; r < real.length; r++) {
    if (NODES >= NODE_TAK) break;
    var tok = encode(ch, real[r][1]);
    if (!tok) continue;
    var g = SS.deserialize(SS.serialize(ch));
    var mv = decode(g, tok);
    if (!mv) continue;
    SS.applyMove(g, mv); SS.settle(g);
    var v = searchPos(g, root, depth - 1, a, b);
    if (isMax) { if (v > best) best = v; if (best > a) a = best; }
    else { if (v < best) best = v; if (best < b) b = best; }
    if (a >= b) break;                                     // alpha-beta-klipping
  }
  // REROLL: MAX-spelaren sin rett (kastet er hans) — tel i MAX-leddet.
  if (isMax && ch.phase === 'move' && SS.canRerollX(ch) && NODES < NODE_TAK) {
    var rv = rerollValue(ch, root, depth);
    if (rv > best) best = rv;
    if (best > a) a = best;
  }
  if (!isFinite(best)) {
    // ingen røyr, ingen omkast: kasta avsluttast, turden går over
    var g2 = SS.deserialize(SS.serialize(ch));
    SS.passRemaining(g2);
    best = searchPos(g2, root, depth - 1, alfa, beta);
  }
  if (TT.size < TT_CAP) {
    var f = (best <= alfa) ? 2 : (best >= beta) ? 1 : 0;
    TT.set(key, { v: best, f: f });
  }
  return best;
}
function searchPos(ch, root, depth, alfa, beta) {
  if (ch.winner !== null && ch.winner !== undefined) return ch.winner === root ? 1 : -1;
  if (depth <= 0 || NODES >= NODE_TAK) return leafRoot(ch, root);
  if (ch.phase === 'roll' && !(ch.dice && ch.dice.length)) {
    var v = rollPhaseValue(ch, root, depth, true);
    if (TT.size < TT_CAP) TT.set(SS.serialize(ch) + '|' + depth, { v: v, f: 0 });
    return v;
  }
  return searchMoves(ch, root, depth, alfa, beta);
}
function scoreSearch(stF, root, depth, nodeTak) {
  MEMO.clear(); TT.clear(); NODES = 0;
  NODE_TAK = Math.max(50, nodeTak | 0);
  return searchPos(stF, root, Math.max(1, depth), -Infinity, Infinity);
}

// ---- TURSØK: heile turen (opptil tre trekk) før verdinettet dømmer -------
// pick() med LA ser berre eitt trekk fram, men ein tur er X + III + II. Eit
// trekk som ser fint ut åleine kan la dronninga stå i slag når turen er
// ferdig. Her vert alle trekkfylgjer i turen spela ut (policy-ordna, breidd
// TURN_W[djupn], slag alltid med) og sluttstillinga — der motstandaren skal
// kaste — verdsett av verdihovudet. Det er same «0-ply» som backgammon-motorar
// brukar: terningane til motstandaren ligg implisitt i verdien.
var TURN_SEARCH = 0;        // på: setoption name TurnSearch value true
var TURN_W = [8, 4, 3];
var TURN_NODES = 400;      // tak på nett-evalueringar per trekk
var TURN_OPP = 0;          // >0: snitt over motstandarens 64 kast for dei N beste sluttane
var VMEMO = new Map(), VMEMO_CAP = 20000, TNODES = 0;
function valueMemo(ch) {
  var key = SS.serialize(ch);
  var v = VMEMO.get(key);
  if (v === undefined) {
    var e = encodeState(ch);
    v = netForward(e.planes, e.glob, true).value;
    TNODES++;
    if (VMEMO.size > VMEMO_CAP) VMEMO.clear();
    VMEMO.set(key, v);
  }
  return v;
}
function turnLeaf(ch, root) {
  if (ch.winner !== null && ch.winner !== undefined) return ch.winner === root ? 1 : -1;
  var v = blended(ch, valueMemo(ch));
  return ch.turn === root ? v : -v;
}
function isKill(st_, mv) {
  var on = SS.occ ? SS.occ(st_, SS.moveDest(st_, mv)) : null;
  if (!on) return false;
  for (var i = 0; i < on.length; i++) {
    var q = on[i];
    if (q.o != null && q.o !== st_.turn && q.id !== mv.pid) return true;
  }
  return false;
}
function playOn(ch, mv) {
  var tok = encode(ch, mv);
  if (!tok) return null;
  var g = SS.deserialize(SS.serialize(ch));
  var m = decode(g, tok);
  if (!m) return null;
  SS.applyMove(g, m); SS.settle(g);
  return { st: g, mv: m };
}
function turnCands(ch, d) {
  var ids = legalIds(ch), real = [];
  for (var i = 0; i < ids.length; i++) if (ids[i][0] < SPEC_BASE) real.push(ids[i]);
  if (real.length <= 1) return real;
  var pol = memoEval(ch).policy;
  real.sort(function (a, b) { return pol[b[0]] - pol[a[0]]; });
  var w = TURN_W[Math.min(d, TURN_W.length - 1)];
  var out = real.slice(0, w);
  for (var j = w; j < real.length; j++) if (isKill(ch, real[j][1])) out.push(real[j]);
  return out;
}
// Beste sluttverdi (frå root si side) som `ch` kan nå i resten av turen.
function turnMax(ch, root, d) {
  if (ch.winner !== null && ch.winner !== undefined) return ch.winner === root ? 1 : -1;
  if (ch.phase !== 'move' || ch.turn !== root) return turnLeaf(ch, root);
  if (TNODES >= TURN_NODES) return turnLeaf(ch, root);
  var cands = turnCands(ch, d);
  if (!cands.length) {
    var gp = SS.deserialize(SS.serialize(ch));
    SS.passRemaining(gp);
    return turnLeaf(gp, root);
  }
  var best = -Infinity;
  for (var i = 0; i < cands.length; i++) {
    var c = playOn(ch, cands[i][1]);
    if (!c) continue;
    var v = turnMax(c.st, root, d + 1);
    if (v > best) best = v;
    if (best >= 1) break;
  }
  return best === -Infinity ? turnLeaf(ch, root) : best;
}
// Den beste sluttstillinga (ikkje berre verdien) — trengst for TURN_OPP.
function turnEnd(ch, root, d) {
  if (ch.winner !== null && ch.winner !== undefined || ch.phase !== 'move' ||
      ch.turn !== root || TNODES >= TURN_NODES) return { v: turnLeaf(ch, root), st: ch };
  var cands = turnCands(ch, d);
  if (!cands.length) {
    var gp = SS.deserialize(SS.serialize(ch));
    SS.passRemaining(gp);
    return { v: turnLeaf(gp, root), st: gp };
  }
  var best = null;
  for (var i = 0; i < cands.length; i++) {
    var c = playOn(ch, cands[i][1]);
    if (!c) continue;
    var r = turnEnd(c.st, root, d + 1);
    if (!best || r.v > best.v) best = r;
  }
  return best || { v: turnLeaf(ch, root), st: ch };
}
// Forventa verdi (frå root si side) når motstandaren kastar og spelar sin
// beste tur (grådig etter policy, sluttstillinga verdsett av nettet).
// Fjesa vert slegne saman per multimengd (X>III>II-ordninga gjer rekkjefylgja
// likegyldig): 20 ulike kast i staden for 64.
var ROLL_CLASSES = null;
function rollClasses() {
  if (ROLL_CLASSES) return ROLL_CLASSES;
  var m = {}, f = rollFaces();
  for (var i = 0; i < f.length; i++) {
    var key = f[i].slice().sort().join(',');
    if (!m[key]) m[key] = { faces: f[i], w: 0 };
    m[key].w += 1 / f.length;
  }
  ROLL_CLASSES = Object.keys(m).map(function (k) { return m[k]; });
  return ROLL_CLASSES;
}
function oppExpect(endSt, root) {
  if (endSt.winner !== null && endSt.winner !== undefined) return endSt.winner === root ? 1 : -1;
  if (endSt.phase !== 'roll' || endSt.turn === root) return turnLeaf(endSt, root);
  var opp = endSt.turn, rc = rollClasses(), sum = 0;
  for (var i = 0; i < rc.length; i++) {
    var g = SS.deserialize(SS.serialize(endSt));
    g.dice = rc[i].faces.slice();
    g.used = g.dice.map(function (x) { return x === '_'; });
    g.diceBy = opp; g.phase = 'move';
    var s = SS.settle(g);
    var v;
    if (g.winner != null) v = g.winner === root ? 1 : -1;
    else if (g.phase !== 'move' || g.turn !== opp) v = turnLeaf(g, root);
    else {
      // grådig: motstandaren fylgjer policyen sin gjennom turen
      var h = g, guard = 0;
      while (h.phase === 'move' && h.turn === opp && h.winner == null && guard++ < 4) {
        var cs = turnCands(h, TURN_W.length);
        if (!cs.length) { h = SS.deserialize(SS.serialize(h)); SS.passRemaining(h); break; }
        var nx = playOn(h, cs[0][1]);
        if (!nx) break;
        h = nx.st;
      }
      v = turnLeaf(h, root);
    }
    sum += rc[i].w * v;
  }
  return sum;
}
function turnPick(st_, real) {
  var root = st_.turn;
  TNODES = 0;
  if (VMEMO.size > VMEMO_CAP / 2) VMEMO.clear();
  var cands = turnCands(st_, 0);
  var res = [];
  for (var i = 0; i < cands.length; i++) {
    var c = playOn(st_, cands[i][1]);
    if (!c) continue;
    var r = TURN_OPP > 0 ? turnEnd(c.st, root, 1) : { v: turnMax(c.st, root, 1), st: null };
    res.push({ aid: cands[i][0], v: r.v, end: r.st, child: c.st, mv: c.mv });
  }
  if (!res.length) return null;
  res.sort(function (a, b) { return b.v - a.v; });
  if (TURN_OPP > 0) {
    var k = Math.min(TURN_OPP, res.length);
    for (var j = 0; j < k; j++) {
      if (res[j].v >= 1 || res[j].v <= -1) continue;
      res[j].v = oppExpect(res[j].end, root);
    }
    var top = res.slice(0, k).sort(function (a, b) { return b.v - a.v; });
    res = top.concat(res.slice(k));
  }
  var best = res[0];
  if (CAP_MARGIN > 0) {
    for (var q = 0; q < res.length; q++) {
      var x = res[q];
      if (x.child.winner == null && x.child.kills[root] > st_.kills[root] &&
          x.v >= best.v - CAP_MARGIN && !opponentCanTakeBack(x.child, x.mv)) {
        return { aid: x.aid, value: x.v };
      }
    }
  }
  return { aid: best.aid, value: best.v };
}

function pick(st_) {
  var ids = legalIds(st_);
  var enc = encodeState(st_);
  var r = netForward(enc.planes, enc.glob);
  var best = -Infinity, bestA = -1;
  for (var i = 0; i < ids.length; i++) {
    var v = r.policy[ids[i][0]];
    if (v > best) { best = v; bestA = ids[i][0]; }
  }
  // berre verkelege trekk kan evaluerast (pass/reroll er ikkje stillingar)
  var real = [];
  for (var j = 0; j < ids.length; j++) if (ids[j][0] < SPEC_BASE) real.push(ids[j]);
  if (TURN_SEARCH > 0 && real.length > 1) {
    var tp = turnPick(st_, real);
    if (tp) return tp;
  }
  if (LA > 0 && real.length > 1) {
    real.sort(function (a, b) { return r.policy[b[0]] - r.policy[a[0]]; });
    var cand = real.slice(0, Math.min(LA + 1, real.length));
    // SLAG SKAL ALLTID VURDERAST, ikkje berre om dei er mellom dei k beste
    // etter policy. Nettet er trena på data der slag var sjeldne, so eit
    // vinnande slag kan hamne på 12. plass og aldri verte rekna ut.
    // (Lars 2026-10-27: AI-en oversåg konge-/dronningkapslar.)
    var inCand = {};
    for (var ci = 0; ci < cand.length; ci++) inCand[cand[ci][0]] = 1;
    for (var ri = 0; ri < real.length; ri++) {
      var mvR = real[ri][1];
      var dR = SS.moveDest(st_, mvR);
      var onR = SS.occ ? SS.occ(st_, dR) : null;
      var kill = false;
      if (onR) {
        for (var oi = 0; oi < onR.length; oi++) {
          var q = onR[oi];
          if (q.o != null && q.o !== st_.turn && q.id !== mvR.pid) kill = true;
        }
      }
      if (kill && !inCand[real[ri][0]]) { cand.push(real[ri]); inCand[real[ri][0]] = 1; }
    }
    var bestV = -Infinity, bestC = cand[0][0];
    // MATERIALSKLAUSE (quiescence-light). Verdhovudet er eit tilnærming: målt
    // på eit verkeleg parti undervurderte det eit GRATIS slag med 0,08 (nettet
    // meinte dronninga stod dårleg på E2, men ho overlevde 27 trekk i utspel
    // og gav eit soldatkast). Materiale er konkret, verdiestimatet er ikkje:
    // er eit trygt slag (ingen motslag) innanfor CAP_MARGIN av beste trekk,
    // vel vi slaget.
    var bestCapV = -Infinity, bestCapA = -1;
    for (var c = 0; c < cand.length; c++) {
      var tok = encode(st_, cand[c][1]);
      var ch = SS.deserialize(SS.serialize(st_));
      var mv2 = decode(ch, tok);
      if (!mv2) continue;
      SS.applyMove(ch, mv2); SS.settle(ch);
      var cv = (DEEP > 0 && ch.winner == null)
        ? deepScore(ch, st_.turn, DEEP)
        : childValue(ch, st_.turn);
      if (cv > bestV) { bestV = cv; bestC = cand[c][0]; }
      // trygt slag?  tok noko, og kan motstandaren ikkje ta tilbake?
      if (CAP_MARGIN > 0 && ch.winner == null &&
          ch.kills[st_.turn] > st_.kills[st_.turn] &&
          !opponentCanTakeBack(ch, mv2)) {
        if (cv > bestCapV) { bestCapV = cv; bestCapA = cand[c][0]; }
      }
    }
    if (bestCapA >= 0 && bestCapV >= bestV - CAP_MARGIN) {
      return { aid: bestCapA, value: bestCapV };
    }
    if (bestV > -Infinity) return { aid: bestC, value: bestV };
  }
  return { aid: bestA, value: r.value };
}
function doGo() {
  if (st.winner !== null || st.phase === 'over') { out('bestmove none'); return; }
  if (st.phase !== 'move' || !st.dice.length) {
    out('error go utan terningar (send diceroll)'); out('bestmove none'); return;
  }
  poolStrings(st).forEach(function (s) { out('info movepool ' + s); });
  var ids = legalIds(st);
  if (!ids.length) { out('bestmove ' + (SS.canRerollX(st) ? 'reroll' : 'pass')); return; }
  var pk = pick(st), tok;
  if (pk.aid === SPEC_BASE) tok = 'pass';
  else if (pk.aid === SPEC_BASE + 1) tok = 'reroll';
  else {
    var mv = null;
    for (var i = 0; i < ids.length; i++) if (ids[i][0] === pk.aid) mv = ids[i][1];
    tok = mv ? encode(st, mv) : 'pass';
  }
  // REROLL-EVALUERING i partispel (KAISER.1): same 64-forventning som i
  //  scorefen, samanlikna med det valde trekket sin verdi (frå pick).
  //  Krev marginen REROLL_MARGIN; RerollEval=0 lèt heilt vere (NAIS-vegen).
  if (REROLL_EVAL > 0 && tok !== 'reroll' && tok !== 'pass' && SS.canRerollX(st)) {
    var rv = evalReroll(st, st.turn);
    if (rv > pk.value + REROLL_MARGIN) tok = 'reroll';
  }
  if (dbg) out('info string value=' + pk.value.toFixed(3));
  out('bestmove ' + tok);
}
function out(s) { M._out(s); }

M._out = function () {};
M._quit = function () {};
M.onLine = function (line) {
  var words = line.trim().split(/\s+/);
  if (!words[0]) return;
  var cmd = words[0];
  try {
    if (cmd === 'uci') {
      out('id name ' + ENGINE_NAME);
      out('id author sahkku-ai (PyTorch -> JS export)');
      out('option name Debug type check default false');
      out('option name Lookahead type spin default 4 min 0 max 12');
      out('option name Deep type spin default 0 min 0 max 4');
      out('option name CapMargin type string default 0.12');
      out('option name Nesseby type check default false');
      out('option name RerollEval type spin default 0 min 0 max 2');
      out('option name RerollMargin type string default 0.0');
      out('option name Material type string default ' + matStr());
      out('option name TurnSearch type check default ' + (TURN_SEARCH ? 'true' : 'false'));
      out('option name TurnWidth type string default ' + TURN_W.join(','));
      out('option name TurnNodes type spin default 400 min 20 max 20000');
      out('option name TurnOpp type spin default 0 min 0 max 12');
      out('uciok');
    } else if (cmd === 'isready') {
      out('readyok');
    } else if (cmd === 'ucinewgame') {
      st = SS.fromFEN(START_FEN); ilStreak = 0;
    } else if (cmd === 'setoption') {
      var nIx = words.indexOf('name'), vIx = words.indexOf('value');
      if (nIx >= 0 && vIx >= 0) {
        var onm = words.slice(nIx + 1, vIx).join('').toLowerCase();
        var oval = words.slice(vIx + 1).join('');
        if (onm === 'debug') dbg = oval === 'true';
        else if (onm === 'lookahead') {
          var n = parseInt(oval, 10);
          LA = isNaN(n) ? 4 : Math.max(0, Math.min(12, n));
        }
        else if (onm === 'nesseby') {
          NESSBY = (oval === 'true' || oval === '1');
        }
        else if (onm === 'capmargin') {
          var cm = parseFloat(oval);
          CAP_MARGIN = isNaN(cm) ? 0.12 : Math.max(0, Math.min(1, cm));
        }
        else if (onm === 'deep') {
          var d = parseInt(oval, 10);
          DEEP = isNaN(d) ? 0 : Math.max(0, Math.min(4, d));
        }
        else if (onm === 'rerolleval') {
          var re = parseInt(oval, 10);
          REROLL_EVAL = isNaN(re) ? 0 : Math.max(0, Math.min(2, re));
        }
        else if (onm === 'rerollmargin') {
          var rm = parseFloat(oval);
          REROLL_MARGIN = isNaN(rm) ? 0 : Math.max(-1, Math.min(1, rm));
        }
        else if (onm === 'material') {
          applyMatOption(oval);
        }
        else if (onm === 'turnsearch') {
          TURN_SEARCH = (oval === 'true' || oval === '1') ? 1 : 0;
        }
        else if (onm === 'turnwidth') {
          var tw = oval.split(',').map(function (s) { return parseInt(s, 10); })
            .filter(function (v) { return !isNaN(v) && v > 0; });
          if (tw.length) TURN_W = tw.map(function (v) { return Math.min(40, v); });
        }
        else if (onm === 'turnnodes') {
          var tn = parseInt(oval, 10);
          TURN_NODES = isNaN(tn) ? 400 : Math.max(20, Math.min(20000, tn));
        }
        else if (onm === 'turnopp') {
          var to = parseInt(oval, 10);
          TURN_OPP = isNaN(to) ? 0 : Math.max(0, Math.min(12, to));
        }
      }
    } else if (cmd === 'position') {
      st = parsePosition(words); ilStreak = 0;
    } else if (cmd === 'scorefen') {
      // scorefen <FEN> [depth d] [nodes n] — stillingsverdie frå sida som
      //  skal trekke sitt syn. d=0: netten (+materiale). d>=1: alpha-beta
      //  med policy-ordna trekk (breidd 6) + 64-utslag i kastfasen.
      var fenWords = words.slice(1);
      var dIx = fenWords.indexOf('depth');
      var nIx = fenWords.indexOf('nodes');
      var dep = dIx >= 0 ? parseInt(fenWords[dIx + 1], 10) : 1;
      var tak = nIx >= 0 ? parseInt(fenWords[nIx + 1], 10) : 1200;
      if (isNaN(dep)) dep = 1;
      dep = Math.max(0, Math.min(8, dep));
      if (isNaN(tak)) tak = 1200;
      tak = Math.max(50, Math.min(20000, tak));
      if (dIx >= 0) fenWords.splice(dIx, 2);
      if ((nIx = fenWords.indexOf('nodes')) >= 0) fenWords.splice(nIx, 2);
      var stF = SS.fromFEN(fenWords.join(' '));
      if (NESSBY) stF.nesseby = true;
      var t0 = Date.now();
      var val = (dep === 0) ? leafRoot(stF, stF.turn)
                            : scoreSearch(stF, stF.turn, dep, tak);
      var capped = NODES >= tak;
      var mat = materialSum(stF);
      out('info score fen value=' + val.toFixed(4) + ' depth=' + dep +
          ' net=' + memoEval(stF).value.toFixed(4) + ' mat=' + mat.toFixed(4) +
          ' blend=' + MAT.blend.toFixed(3) + ' nodes=' + NODES +
          ' ms=' + (Date.now() - t0) + (capped ? ' cap=1' : ''));
      out('bestmove none');
    } else if (cmd === 'material') {
      out('info material ' + matStr());
    } else if (cmd === 'diceroll') {
      if (words.length < 4) { out('error diceroll treng 3 terningar'); return; }
      var faces = [words[1], words[2], words[3]].map(function (f) {
        if (!DEC[f]) throw new Error('ulovleg terning «' + f + '»');
        return DEC[f];
      });
      st.dice = faces;
      st.used = faces.map(function (d) { return d === '_'; });
      st.diceBy = st.turn;
      st.phase = 'move';
    } else if (cmd === 'go' || cmd === 'getmove') {
      doGo();
    } else if (cmd === 'movelist') {
      poolStrings(st).forEach(function (s) { out('info movepool ' + s); });
      out('movepool done');
    } else if (cmd === 'debug') {
      dbg = words[1] === 'on';
    } else if (cmd === 'stop') {
      /* momentmotor: inga søk å avbryte */
    } else if (cmd === 'save' || cmd === 'load') {
      out('error unsupported');
    } else if (cmd === 'quit') {
      M._quit();
    } else {
      out('error ukjend kommando «' + cmd + '»');
    }
  } catch (e) {
    ilStreak++;
    out('error ' + (e && e.message ? e.message : e));
    if (ilStreak > 3) out('bestmove none');
  }
};
M.exported = {
  SS: SS, loadWeights: loadWeights, netForward: netForward,
  encodeState: encodeState, legalIds: legalIds, moveId: moveId,
  state: function () { return st; },
  // ---- nettlesar-API (SnartSahkku sin motorveljar) ----
  // Gjev trekkobjektet til den beste aksjonen for ein vilkårleg tilstand, i
  // same form som SS.legalMoves: {pid, dir, v, kind}. pass/reroll gjev null,
  // slik at GUI-en held fram med sin eigen settle-flyt.
  chooseMove: function (st_) {
    var ids = legalIds(st_);
    if (!ids.length) return null;
    var pk = pick(st_);
    for (var i = 0; i < ids.length; i++) {
      if (ids[i][0] === pk.aid) {
        var mv = ids[i][1];
        return (mv && mv.pid !== undefined) ? mv : null;
      }
    }
    return null;
  },
  // ---- KAISER.1-verktøy for testar og analysar --------------------------
  //  verdi av omkast (64-forventning), eller -Infinity utan omkastmoglegheit.
  //  Merk: i fase 'move' med ubrukt X er omkastet òg lovleg (regel 1), så
  //  guarden må sjå på X-feltet, ikkje på canRerollX (som krev fase 'roll').
  evalReroll: function (st_, depth) {
    var hasUnusedX = false;
    for (var s = 0; s < (st_.dice ? 3 : 0); s++) {
      if (st_.dice[s] === 'X' && !st_.used[s]) hasUnusedX = true;
    }
    if (!hasUnusedX) return -Infinity;
    return evalReroll(st_, st_.turn, depth === undefined ? 0 : depth);
  },
  //  stillingsverdi (net+materiale) frå rota si side, valfritt søk
  scoreFen: function (fen, depth, nodes) {
    var stq = SS.fromFEN(fen);
    if (NESSBY) stq.nesseby = true;
    return (depth <= 0) ? leafRoot(stq, stq.turn)
                        : scoreSearch(stq, stq.turn, depth, nodes || 1200);
  },
  setMaterial: function (opt) { applyMatOption(String(opt)); return { MAT: MAT }; },
  materialSum: function (st_) { return materialSum(st_); },
  // Vel ei HANDLING (ikkje berre eit trekk): omkast og pass er no val, og
  // GUI-et skal ikkje kaste om på eigen hand. Returnerer {kind, aid, mv?}.
  chooseAction: function (st_) {
    var ids = legalIds(st_);
    if (!ids.length) return null;
    var pk = pick(st_);
    for (var i = 0; i < ids.length; i++) {
      if (ids[i][0] !== pk.aid) continue;
      var mv = ids[i][1], k = mv && mv.kind ? mv.kind : 'mv';
      return { kind: (k === 'pass' || k === 'reroll') ? k : 'move',
               aid: ids[i][0], mv: mv };
    }
    return null;
  },
  setLookahead: function (k) {
    var n = parseInt(k, 10);
    LA = isNaN(n) ? 4 : Math.max(0, Math.min(12, n));
  }
};
return M;
})();
if (typeof require !== 'undefined' && typeof module !== 'undefined') {
  var fs = require('fs'), path = require('path');
  NN.exported.loadWeights(JSON.parse(fs.readFileSync(path.join(__dirname, 'blanka7-nn.weights.json'), 'utf8')));
  if (process.argv[2] === 'features-test') {
    // stdin: JSON [{fen, dice?, used?}…]; stdout: JSON planes/policy-at-legal/value
    var inp = JSON.parse(fs.readFileSync(0, 'utf8'));
    var res = inp.map(function (q) {
      var stq = NN.exported.SS.fromFEN(q.fen);
      var enc = NN.exported.encodeState(stq);
      var ids = NN.exported.legalIds(stq);
      var r = NN.exported.netForward(enc.planes, enc.glob);
      return {
        fen: q.fen,
        planes: Array.from(enc.planes).map(function (v) { return Math.round(v * 1e5) / 1e5; }),
        glob: Array.from(enc.glob).map(function (v) { return Math.round(v * 1e5) / 1e5; }),
        legal: ids.map(function (x) { return x[0]; }),
        policy: ids.map(function (x) { return Math.round(r.policy[x[0]] * 1e5) / 1e5; }),
        value: Math.round(r.value * 1e5) / 1e5
      };
    });
    process.stdout.write(JSON.stringify(res));
    process.exit(0);
  }
  var rl = require('readline').createInterface({ input: process.stdin, terminal: false });
  NN._out = function (s) { process.stdout.write(s + '\n'); };
  NN._quit = function () { process.exit(0); };
  rl.on('line', function (l) { NN.onLine(l); });
}
