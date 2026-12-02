// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Method (all deterministic, budgeted by work units, never by the clock):
//  1. Belief propagation on the row/column factor graph. Each line factor is
//     a run-length automaton; factor-to-variable messages are exact, computed
//     with a forward/backward pass over the automaton states.
//  2. Decimation: after BP rounds, fix the most confident cells in batches
//     whose size grows as the grid fills, then re-run BP warm-started.
//  3. Exact focused repair for stubborn instances: unfix the least confident
//     cells, propagate exact line possibilities to a fixed point, and branch
//     (highest-confidence unknown first, preferred value first). Contradictions
//     or unsatisfiable cores expand the unfixed set in a targeted way.
//  4. Simulated-annealing repair on the sum of per-line Hamming distances to
//     the clues (exact DP distance, O(states) flip deltas via forward/backward
//     tables), plus further BP restarts with different seeds/parameters.
// A single global work budget is shared across the set: easy instances finish
// in stage 1 and the remaining budget goes to the stubborn ones, round-robin.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WORK_BUDGET = 800_000_000;
let workUsed = 0;

// ---------- deterministic RNG ----------
function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

// ---------- puzzle ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(lines[1 + y].split(' ').map(Number).filter((x) => x > 0));
  for (let x = 0; x < w; x++) cols.push(lines[1 + h + x].split(' ').map(Number).filter((x) => x > 0));
  return { w, h, rows, cols };
}
function cluesOf(cells) {
  const r = []; let c = 0;
  for (const v of cells) { if (v) c++; else if (c) { r.push(c); c = 0; } }
  if (c) r.push(c);
  return r;
}
function badLineCount(puz, grid) {
  const { w, h, rows, cols } = puz;
  let bad = 0;
  for (let y = 0; y < h; y++)
    if (cluesOf(grid.slice(y * w, (y + 1) * w)).join(',') !== rows[y].join(',')) bad++;
  for (let x = 0; x < w; x++) {
    const col = [];
    for (let y = 0; y < h; y++) col.push(grid[y * w + x]);
    if (cluesOf(col).join(',') !== cols[x].join(',')) bad++;
  }
  return bad;
}

// ---------- line automaton ----------
// States: gap state i (i runs completed) for i=0..k, then run states grouped
// by run. t0/t1 = next state on empty/filled cell, -1 = impossible.
function makeLine(vars, runs) {
  const k = runs.length, runStart = [];
  let S = k + 1;
  for (let i = 0; i < k; i++) { runStart.push(S); S += runs[i]; }
  const t0 = new Int32Array(S).fill(-1), t1 = new Int32Array(S).fill(-1);
  for (let i = 0; i <= k; i++) { t0[i] = i; if (i < k) t1[i] = runStart[i]; }
  for (let i = 0; i < k; i++)
    for (let t = 0; t < runs[i]; t++) {
      const s = runStart[i] + t;
      if (t + 1 < runs[i]) t1[s] = s + 1; else t0[s] = i + 1;
    }
  const accept = new Uint8Array(S);
  accept[k] = 1;
  if (k > 0) accept[runStart[k - 1] + runs[k - 1] - 1] = 1;
  const n = vars.length;
  return {
    vars, runs, S, t0, t1, accept, n,
    alpha: new Float64Array((n + 1) * S),
    beta: new Float64Array(S), betaNext: new Float64Array(S),
    p: new Float64Array(n),
    fwdB: new Uint8Array((n + 1) * S),
    fwdD: new Float64Array((n + 1) * S), bwdD: new Float64Array((n + 1) * S),
    dist: 0,
  };
}
function buildLines(puz) {
  const { w, h, rows, cols } = puz, lines = [];
  for (let y = 0; y < h; y++) {
    const v = new Int32Array(w);
    for (let x = 0; x < w; x++) v[x] = y * w + x;
    lines.push(makeLine(v, rows[y]));
  }
  for (let x = 0; x < w; x++) {
    const v = new Int32Array(h);
    for (let y = 0; y < h; y++) v[y] = y * w + x;
    lines.push(makeLine(v, cols[x]));
  }
  return lines;
}

// ---------- belief propagation + decimation ----------
function bpAttempt(puz, lines, o) {
  const { w, h } = puz, N = w * h;
  const rand = rng(o.seed);
  const bR = new Float64Array(N), bC = new Float64Array(N), field = new Float64Array(N);
  for (let i = 0; i < N; i++) field[i] = (rand() * 2 - 1) * o.noise;
  const fixed = new Int8Array(N).fill(-1);
  const conf = new Float64Array(N);
  let maxDelta = 0;

  function lineMsg(li) {
    const isRow = li < h, line = lines[li];
    const { vars, S, t0, t1, accept, n, alpha, p } = line;
    const bOther = isRow ? bC : bR, bArr = isRow ? bR : bC;
    for (let j = 0; j < n; j++) {
      const c = vars[j], f = fixed[c];
      if (f >= 0) p[j] = f ? 1 - 1e-12 : 1e-12;
      else {
        const a = bOther[c] + field[c], e = Math.exp(-Math.abs(a));
        p[j] = a >= 0 ? 1 / (1 + e) : e / (1 + e);
      }
    }
    alpha.fill(0); alpha[0] = 1;
    for (let pos = 0; pos < n; pos++) {
      const base = pos * S, nb = base + S, pj = p[pos], qj = 1 - pj;
      let sum = 0;
      for (let s = 0; s < S; s++) {
        const av = alpha[base + s];
        if (av === 0) continue;
        const n0 = t0[s];
        if (n0 >= 0) { const add = av * qj; alpha[nb + n0] += add; sum += add; }
        const n1 = t1[s];
        if (n1 >= 0) { const add = av * pj; alpha[nb + n1] += add; sum += add; }
      }
      if (sum === 0 || !isFinite(sum)) return false;
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) alpha[nb + s] *= inv;
    }
    let beta = line.beta, betaNext = line.betaNext;
    beta.fill(0);
    for (let s = 0; s < S; s++) if (accept[s]) beta[s] = 1;
    for (let pos = n - 1; pos >= 0; pos--) {
      const base = pos * S, pj = p[pos], qj = 1 - pj;
      let sum = 0, s0 = 0, s1 = 0;
      for (let s = 0; s < S; s++) {
        const n0 = t0[s], n1 = t1[s];
        let v = 0;
        if (n0 >= 0) v += qj * beta[n0];
        if (n1 >= 0) v += pj * beta[n1];
        betaNext[s] = v; sum += v;
        const av = alpha[base + s];
        if (av !== 0) {
          if (n0 >= 0) s0 += av * beta[n0];
          if (n1 >= 0) s1 += av * beta[n1];
        }
      }
      if (sum === 0) return false;
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) betaNext[s] *= inv;
      const tmp = beta; beta = betaNext; betaNext = tmp;
      const c = vars[pos];
      if (fixed[c] < 0) {
        let nb2 = Math.log((s1 + 1e-300) / (s0 + 1e-300));
        if (nb2 > 14) nb2 = 14; else if (nb2 < -14) nb2 = -14;
        const old = bArr[c], nv = (1 - o.damp) * nb2 + o.damp * old;
        bArr[c] = nv;
        const d = Math.abs(nv - old);
        if (d > maxDelta) maxDelta = d;
      }
    }
    line.beta = beta; line.betaNext = betaNext;
    workUsed += n * S;
    return true;
  }

  function bp(iters) {
    for (let it = 0; it < iters; it++) {
      maxDelta = 0;
      for (let li = 0; li < h + w; li++) if (!lineMsg(li)) return false;
      if (maxDelta < 0.002 && it >= 2) break;
      if (workUsed > WORK_BUDGET) return false;
    }
    return true;
  }

  let unknown = N, round = 0;
  while (unknown > 0) {
    if (!bp(round === 0 ? o.iterFirst : o.iterRound)) {
      // Fill any undecided cells from current marginals so the grid is valid
      // in format even when the attempt aborted.
      for (let i = 0; i < N; i++) if (fixed[i] < 0) fixed[i] = bR[i] + bC[i] + field[i] >= 0 ? 1 : 0;
      const grid = Array.from(fixed);
      return { grid, conf, bad: badLineCount(puz, grid) };
    }
    const arr = [];
    for (let i = 0; i < N; i++) if (fixed[i] < 0) arr.push(i);
    arr.sort((u, v) =>
      Math.abs(bR[v] + bC[v] + field[v]) - Math.abs(bR[u] + bC[u] + field[u]));
    const fracDone = 1 - unknown / N;
    let batch;
    if (o.batchCount > 0) {
      batch = Math.min(o.batchCount, arr.length);
    } else {
      const batchFrac = o.batch0 + (o.batch1 - o.batch0) * fracDone;
      const thr = 6 + (2.5 - 6) * fracDone;
      batch = Math.max(2, Math.floor(arr.length * batchFrac));
      while (batch < arr.length &&
             Math.abs(bR[arr[batch]] + bC[arr[batch]] + field[arr[batch]]) > thr) batch++;
    }
    for (let j = 0; j < batch; j++) {
      const c = arr[j], L = bR[c] + bC[c] + field[c];
      fixed[c] = L >= 0 ? 1 : 0;
      conf[c] = Math.abs(L);
    }
    unknown -= batch;
    round++;
  }
  const grid = Array.from(fixed);
  return { grid, conf, bad: badLineCount(puz, grid) };
}

// ---------- exact propagation + focused DFS ----------
function exactRepair(puz, lines, grid, conf, initUnfix, maxUnfix, nodeBudget, mode) {
  const { w, h } = puz, N = w * h;
  const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => conf[a] - conf[b]);
  const state = new Int8Array(N);
  for (let i = 0; i < N; i++) state[i] = grid[i];
  let unfixed = 0;
  for (let j = 0; j < Math.min(initUnfix, N); j++) { state[order[j]] = -1; unfixed++; }
  let lastContra = -1;
  const budget = { nodes: nodeBudget };

  function lineProp(li, st, enqueueCell) {
    const line = lines[li], { vars, S, t0, t1, accept, n, fwdB } = line;
    fwdB.fill(0); fwdB[0] = 1;
    for (let pos = 0; pos < n; pos++) {
      const base = pos * S, nb = base + S, v = st[vars[pos]];
      for (let s = 0; s < S; s++) if (fwdB[base + s]) {
        if (v !== 1 && t0[s] >= 0) fwdB[nb + t0[s]] = 1;
        if (v !== 0 && t1[s] >= 0) fwdB[nb + t1[s]] = 1;
      }
    }
    let bwd = line.beta, bwdNext = line.betaNext;
    // reuse beta buffers as Uint8-compatible scratch via separate arrays
    bwd = line.bwdU ?? (line.bwdU = new Uint8Array(S));
    bwdNext = line.bwdUNext ?? (line.bwdUNext = new Uint8Array(S));
    bwd.fill(0);
    let any = 0;
    for (let s = 0; s < S; s++) if (accept[s] && fwdB[n * S + s]) { bwd[s] = 1; any = 1; }
    if (!any) return false;
    for (let pos = n - 1; pos >= 0; pos--) {
      const base = pos * S, v = st[vars[pos]];
      bwdNext.fill(0);
      let can0 = 0, can1 = 0;
      for (let s = 0; s < S; s++) if (fwdB[base + s]) {
        if (v !== 1 && t0[s] >= 0 && bwd[t0[s]]) { can0 = 1; bwdNext[s] = 1; }
        if (v !== 0 && t1[s] >= 0 && bwd[t1[s]]) { can1 = 1; bwdNext[s] = 1; }
      }
      if (!can0 && !can1) return false;
      const c = vars[pos];
      if (st[c] < 0) {
        if (can0 && !can1) { st[c] = 0; enqueueCell(c); }
        else if (can1 && !can0) { st[c] = 1; enqueueCell(c); }
      }
      const tmp = bwd; bwd = bwdNext; bwdNext = tmp;
    }
    line.bwdU = bwd; line.bwdUNext = bwdNext;
    workUsed += n * S;
    return true;
  }

  function propagate(st, initLines) {
    const inQ = new Uint8Array(h + w), q = [];
    const enqLine = (li) => { if (!inQ[li]) { inQ[li] = 1; q.push(li); } };
    const enqueueCell = (c) => { enqLine(Math.floor(c / w)); enqLine(h + (c % w)); };
    if (initLines) for (const li of initLines) enqLine(li);
    else for (let li = 0; li < h + w; li++) enqLine(li);
    let head = 0;
    while (head < q.length) {
      const li = q[head++];
      inQ[li] = 0;
      if (!lineProp(li, st, enqueueCell)) { lastContra = li; return false; }
      if (workUsed > WORK_BUDGET) return false;
    }
    return true;
  }

  function dfs(st) {
    if (budget.nodes-- <= 0) return null;
    let unknown = 0, cell = -1;
    if (mode === 'C') {
      let bestConf = -1;
      for (let i = 0; i < N; i++) if (st[i] < 0) {
        unknown++;
        if (conf[i] > bestConf) { bestConf = conf[i]; cell = i; }
      }
    } else {
      let bestLine = -1, bestCnt = 1e9;
      for (let li = 0; li < h + w; li++) {
        let cnt = 0;
        const vars = lines[li].vars;
        for (let j = 0; j < vars.length; j++) if (st[vars[j]] < 0) cnt++;
        if (cnt > 0 && cnt < bestCnt) { bestCnt = cnt; bestLine = li; if (cnt === 1) break; }
      }
      unknown = bestCnt === 1e9 ? 0 : 1;
      if (bestLine >= 0) {
        let bestConf = -1;
        for (const c of lines[bestLine].vars)
          if (st[c] < 0 && conf[c] > bestConf) { bestConf = conf[c]; cell = c; }
      }
    }
    if (unknown === 0 || cell < 0) {
      const g = Array.from(st);
      return badLineCount(puz, g) === 0 ? g : null;
    }
    for (const val of [grid[cell], grid[cell] ^ 1]) {
      const next = Int8Array.from(st);
      next[cell] = val;
      if (propagate(next, [Math.floor(cell / w), h + (cell % w)])) {
        const r = dfs(next);
        if (r) return r;
      }
      if (budget.nodes <= 0 || workUsed > WORK_BUDGET) return null;
    }
    return null;
  }

  let expansions = 0;
  while (expansions <= 80) {
    const st = Int8Array.from(state);
    if (propagate(st, null)) {
      const r = dfs(st);
      if (r) return r;
      if (budget.nodes > 0 && unfixed < maxUnfix && workUsed <= WORK_BUDGET) {
        let added = 0;
        for (const c of order) {
          if (added >= 200 || unfixed >= maxUnfix) break;
          if (state[c] >= 0) { state[c] = -1; unfixed++; added++; }
        }
        expansions++;
        continue;
      }
      return null;
    }
    if (unfixed >= maxUnfix || workUsed > WORK_BUDGET) return null;
    const lineCells = Array.from(lines[lastContra].vars)
      .filter((c) => state[c] >= 0)
      .sort((a, b) => conf[a] - conf[b]);
    let added = 0;
    for (const c of lineCells.slice(0, 25)) {
      if (unfixed >= maxUnfix) break;
      state[c] = -1; unfixed++; added++;
    }
    for (const c of order) {
      if (added >= 50 || unfixed >= maxUnfix) break;
      if (state[c] >= 0) { state[c] = -1; unfixed++; added++; }
    }
    expansions++;
  }
  return null;
}

// ---------- simulated-annealing repair ----------
function saRepair(puz, lines, gridIn, seed, steps) {
  const { w, h } = puz;
  const rand = rng(seed);
  const grid = gridIn.slice();

  function recompute(line) {
    const { vars, S, t0, t1, accept, n, fwdD, bwdD } = line;
    for (let s = 0; s < S; s++) fwdD[s] = 1e9;
    fwdD[0] = 0;
    for (let pos = 0; pos < n; pos++) {
      const base = pos * S, nb = base + S, v = grid[vars[pos]];
      for (let s = 0; s < S; s++) fwdD[nb + s] = 1e9;
      for (let s = 0; s < S; s++) {
        const c = fwdD[base + s];
        if (c >= 1e9) continue;
        const n0 = t0[s];
        if (n0 >= 0) { const nc = c + (v ? 1 : 0); if (nc < fwdD[nb + n0]) fwdD[nb + n0] = nc; }
        const n1 = t1[s];
        if (n1 >= 0) { const nc = c + (v ? 0 : 1); if (nc < fwdD[nb + n1]) fwdD[nb + n1] = nc; }
      }
    }
    for (let s = 0; s < S; s++) bwdD[n * S + s] = accept[s] ? 0 : 1e9;
    for (let pos = n - 1; pos >= 0; pos--) {
      const base = pos * S, nb = base + S, v = grid[vars[pos]];
      for (let s = 0; s < S; s++) {
        let best = 1e9;
        const n0 = t0[s], n1 = t1[s];
        if (n0 >= 0) { const nc = (v ? 1 : 0) + bwdD[nb + n0]; if (nc < best) best = nc; }
        if (n1 >= 0) { const nc = (v ? 0 : 1) + bwdD[nb + n1]; if (nc < best) best = nc; }
        bwdD[base + s] = best;
      }
    }
    let d = 1e9;
    for (let s = 0; s < S; s++) if (accept[s] && fwdD[n * S + s] < d) d = fwdD[n * S + s];
    line.dist = d;
    workUsed += n * S;
    return d;
  }
  function flipDist(line, pos) {
    const { vars, S, t0, t1, fwdD, bwdD } = line;
    const v = grid[vars[pos]] ^ 1, base = pos * S, nb = base + S;
    let best = 1e9;
    for (let s = 0; s < S; s++) {
      const c = fwdD[base + s];
      if (c >= 1e9) continue;
      if (v === 0) {
        const n0 = t0[s];
        if (n0 >= 0) { const nc = c + bwdD[nb + n0]; if (nc < best) best = nc; }
      } else {
        const n1 = t1[s];
        if (n1 >= 0) { const nc = c + bwdD[nb + n1]; if (nc < best) best = nc; }
      }
    }
    workUsed += S;
    return best;
  }

  let E = 0;
  for (const line of lines) E += recompute(line);
  let best = grid.slice(), bestE = E;
  const reheat = 10000, badList = [];
  for (let step = 0; step < steps && bestE > 0; step++) {
    if (step > 0 && step % reheat === 0) {
      for (let i = 0; i < grid.length; i++) grid[i] = best[i];
      E = 0;
      for (const line of lines) E += recompute(line);
    }
    badList.length = 0;
    for (let li = 0; li < lines.length; li++) if (lines[li].dist > 0) badList.push(li);
    if (!badList.length) break;
    const line = lines[badList[Math.floor(rand() * badList.length)]];
    let c = -1, y = 0, x = 0, delta = 1e9;
    for (let kk = 0; kk < 6; kk++) {
      const pos = Math.floor(rand() * line.n);
      const cc = line.vars[pos], yy = Math.floor(cc / w), xx = cc % w;
      const dd = flipDist(lines[yy], xx) + flipDist(lines[h + xx], yy)
        - lines[yy].dist - lines[h + xx].dist;
      if (dd < delta) { delta = dd; c = cc; y = yy; x = xx; }
    }
    const phase = (step % reheat) / reheat;
    const temp = 0.5 * Math.pow(0.02 / 0.5, phase);
    if (delta <= 0 || rand() < Math.exp(-delta / temp)) {
      grid[c] ^= 1;
      const oldD = lines[y].dist + lines[h + x].dist;
      E += recompute(lines[y]) + recompute(lines[h + x]) - oldD;
      if (E < bestE) { bestE = E; best = grid.slice(); }
    }
    if (workUsed > WORK_BUDGET) break;
  }
  return { grid: best, E: bestE, bad: badLineCount(puz, best) };
}

// ---------- pipeline ----------
const ids = readdirSync(INPUT).sort();
const jobs = ids.map((id, idx) => {
  const puz = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  return { id, idx, puz, lines: buildLines(puz), best: null, conf: null, solved: false };
});

function record(job, grid, conf) {
  const bad = badLineCount(job.puz, grid);
  if (!job.best || bad < job.best.bad) job.best = { grid, bad };
  if (conf) job.conf = conf;
  if (bad === 0) job.solved = true;
  return bad;
}
const seedFor = (job, attempt) =>
  (12345 + attempt * 100003 + job.puz.w * 131 + job.puz.h * 17 + job.idx * 7919) >>> 0;

// Stage 1: fast BP decimation for every instance.
for (const job of jobs) {
  const r = bpAttempt(job.puz, job.lines, {
    seed: seedFor(job, 0), damp: 0.3, noise: 0.02,
    iterFirst: 30, iterRound: 4, batch0: 0.03, batch1: 0.15, batchCount: 0,
  });
  record(job, r.grid, r.conf);
}
// Stage 2: exact focused repair on the stage-1 grid.
for (const job of jobs) {
  if (job.solved || job.best.bad > 12 || workUsed > WORK_BUDGET) continue;
  const N = job.puz.w * job.puz.h;
  const g = exactRepair(job.puz, job.lines, job.best.grid, job.conf,
    Math.min(300, N), Math.min(1800, N), 3000, 'C');
  if (g) record(job, g, job.conf);
}
// Stage 3: fine BP decimation + exact repair, round-robin by attempt.
const attempts = [
  { batchCount: 32, iterRound: 2, damp: 0.3, noise: 0.02, mode: 'C' },
  { batchCount: 0, batch0: 0.015, batch1: 0.08, iterRound: 4, damp: 0.45, noise: 0.05, mode: 'A' },
  { batchCount: 16, iterRound: 2, damp: 0.3, noise: 0.08, mode: 'C' },
  { batchCount: 0, batch0: 0.02, batch1: 0.1, iterRound: 6, damp: 0.2, noise: 0.02, mode: 'C' },
  { batchCount: 48, iterRound: 3, damp: 0.5, noise: 0.03, mode: 'A' },
];
for (let a = 0; a < 12; a++) {
  for (const job of jobs) {
    if (job.solved || workUsed > WORK_BUDGET) continue;
    // SA repair is comparatively cheap; try it before another BP attempt
    // on the first extra round.
    if (a === 0) {
      const sa = saRepair(job.puz, job.lines, job.best.grid, seedFor(job, 50), 30000);
      record(job, sa.grid, job.conf);
      if (job.solved || workUsed > WORK_BUDGET) continue;
    }
    const cfg = attempts[a % attempts.length];
    const r = bpAttempt(job.puz, job.lines, {
      seed: seedFor(job, a + 1), damp: cfg.damp, noise: cfg.noise,
      iterFirst: 30, iterRound: cfg.iterRound,
      batch0: cfg.batch0 ?? 0, batch1: cfg.batch1 ?? 0, batchCount: cfg.batchCount,
    });
    record(job, r.grid, r.conf);
    if (job.solved || workUsed > WORK_BUDGET) continue;
    if (r.bad > 12) continue;
    const N = job.puz.w * job.puz.h;
    const g = exactRepair(job.puz, job.lines, r.grid, r.conf,
      Math.min(300, N), Math.min(1800, N), 3000, cfg.mode);
    if (g) record(job, g, r.conf);
  }
}

for (const job of jobs) {
  const { w, h } = job.puz;
  const rowsOut = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += job.best.grid[y * w + x] ? '#' : '.';
    rowsOut.push(row);
  }
  mkdirSync(join(OUTPUT, job.id), { recursive: true });
  writeFileSync(join(OUTPUT, job.id, 'solution.txt'), rowsOut.join('\n') + '\n');
}
