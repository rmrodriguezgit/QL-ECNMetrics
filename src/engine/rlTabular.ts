import { createRng } from './stats';
import { Dataset, NodeParams } from './types';

export type RLMethod = 'q_learning' | 'sarsa';
export type RLAction = -1 | 0 | 1; // Short, efectivo, Long

export interface RLQRow {
  stateBin: number;
  stateLabel: string;
  currentPos: RLAction;
  currentPosLabel: string;
  qShort: number;
  qCash: number;
  qLong: number;
  bestAction: RLAction;
  bestActionLabel: string;
}

export interface RLEquityPoint {
  step: number;
  label: string;
  agentEquity: number;
  bhEquity: number;
  position: RLAction;
}

export interface RLTabularResult {
  method: RLMethod;
  methodLabel: string;
  returnsCol: string;
  stateCol: string;
  bins: number;
  binEdges: number[];
  binLabels: string[];
  costBps: number;
  alpha: number;
  gamma: number;
  epsilonFinal: number;
  episodes: number;
  trainFraction: number;
  periodsPerYear: number;
  seed: number;
  nTrain: number;
  nTest: number;
  // Test metrics
  agentTotalReturnPct: number;
  bhTotalReturnPct: number;
  agentAnnReturnPct: number;
  bhAnnReturnPct: number;
  agentAnnVolPct: number;
  bhAnnVolPct: number;
  agentSharpe: number;
  bhSharpe: number;
  agentMaxDdPct: number;
  bhMaxDdPct: number;
  excessReturnPct: number;
  positionChanges: number;
  pctShort: number;
  pctCash: number;
  pctLong: number;
  qTable: RLQRow[];
  equityCurve: RLEquityPoint[];
  episodeRewards: number[];
  summary: string;
}

const ACTIONS: RLAction[] = [-1, 0, 1];
const POS_LABEL: Record<RLAction, string> = {
  [-1]: 'Short (−1)',
  0: 'Efectivo (0)',
  1: 'Long (+1)',
};

function computeQuantileEdges(sorted: number[], bins: number): number[] {
  if (sorted.length === 0) return [];
  const edges: number[] = [];
  for (let k = 1; k < bins; k++) {
    const pos = (k / bins) * (sorted.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(sorted.length - 1, lo + 1);
    const frac = pos - lo;
    edges.push(sorted[lo] * (1 - frac) + sorted[hi] * frac);
  }
  return edges;
}

function getBin(val: number, edges: number[]): number {
  let b = 0;
  while (b < edges.length && val > edges[b]) b++;
  return b;
}

function makeBinLabels(bins: number, edges: number[]): string[] {
  if (bins === 3) {
    return [
      `Baja (≤ ${edges[0]?.toFixed(4) ?? '—'})`,
      `Media (${edges[0]?.toFixed(4) ?? '—'} a ${edges[1]?.toFixed(4) ?? '—'})`,
      `Alta (> ${edges[1]?.toFixed(4) ?? '—'})`,
    ];
  }
  const labels: string[] = [];
  for (let b = 0; b < bins; b++) {
    if (b === 0) labels.push(`Q1 (≤ ${edges[0]?.toFixed(4) ?? '—'})`);
    else if (b === bins - 1) labels.push(`Q${bins} (> ${edges[edges.length - 1]?.toFixed(4) ?? '—'})`);
    else labels.push(`Q${b + 1} (${edges[b - 1]?.toFixed(4) ?? '—'} a ${edges[b]?.toFixed(4) ?? '—'})`);
  }
  return labels;
}

function maxDrawdownPct(equity: number[]): number {
  let peak = equity[0] ?? 1;
  let maxDd = 0;
  for (const eq of equity) {
    if (eq > peak) peak = eq;
    const dd = peak > 0 ? (eq - peak) / peak : 0;
    if (dd < maxDd) maxDd = dd;
  }
  return maxDd * 100;
}

function meanAndStd(vals: number[]): { mean: number; std: number } {
  if (vals.length === 0) return { mean: 0, std: 0 };
  let sum = 0;
  for (const v of vals) sum += v;
  const m = sum / vals.length;
  let sq = 0;
  for (const v of vals) {
    const d = v - m;
    sq += d * d;
  }
  const s = vals.length > 1 ? Math.sqrt(sq / (vals.length - 1)) : 0;
  return { mean: m, std: s };
}

export function computeRLTabular(ds: Dataset, params: NodeParams): RLTabularResult {
  const returnsCol =
    typeof params.returns === 'string' && ds.numericColumns.includes(params.returns)
      ? params.returns
      : ds.numericColumns.includes('retorno')
        ? 'retorno'
        : ds.numericColumns[0];

  const stateCol =
    typeof params.state === 'string' && ds.numericColumns.includes(params.state)
      ? params.state
      : ds.numericColumns.includes('volatilidad_20')
        ? 'volatilidad_20'
        : ds.numericColumns.find((c) => c !== returnsCol && c !== 'periodo') ?? returnsCol;

  if (!returnsCol || !stateCol) {
    throw new Error('Selecciona columnas numéricas válidas para "returns" y "state".');
  }

  const unit = String(params.unit ?? 'decimal').toLowerCase();
  const retScale = unit === 'percent' || unit === 'porcentaje' ? 0.01 : 1;

  const method: RLMethod = String(params.method ?? 'q_learning').toLowerCase() === 'sarsa' ? 'sarsa' : 'q_learning';
  const bins = Math.max(2, Math.min(5, Math.round(Number(params.bins ?? 3))));
  const costBps = Math.max(0, Math.min(500, Number(params.cost_bps ?? 5)));
  const costRate = costBps / 10000;
  const alpha = Math.max(0.0005, Math.min(0.5, Number(params.alpha ?? 0.01)));
  const gamma = Math.max(0.1, Math.min(0.999, Number(params.gamma ?? 0.9)));
  const epsilonFinal = Math.max(0.0, Math.min(0.5, Number(params.epsilon ?? 0.05)));
  const episodes = Math.max(10, Math.min(600, Math.round(Number(params.episodes ?? 200))));
  const trainFraction = Math.max(0.3, Math.min(0.9, Number(params.fraction ?? 0.7)));
  const periodsPerYear = Math.max(1, Number(params.periods_per_year ?? 252));
  const seed = Math.round(Number(params.seed ?? 42));
  const rng = createRng(seed);

  // Extract clean rows where both returns and state are finite
  const rets: number[] = [];
  const states: number[] = [];
  const labels: string[] = [];
  for (let i = 0; i < ds.rows.length; i++) {
    const rawR = ds.rows[i][returnsCol];
    const rawS = ds.rows[i][stateCol];
    if (rawR === null || rawR === undefined || rawR === '' || rawS === null || rawS === undefined || rawS === '') continue;
    const r = Number(rawR) * retScale;
    const s = Number(rawS);
    if (!Number.isFinite(r) || !Number.isFinite(s)) continue;
    rets.push(r);
    states.push(s);
    labels.push(String(ds.rows[i].fecha ?? ds.rows[i].periodo ?? i + 1));
  }

  if (rets.length < 60) {
    throw new Error(`Se necesitan al menos 60 observaciones válidas para RL tabular (encontradas: ${rets.length}).`);
  }

  // Strict chronological train / test split (anti-leakage!)
  const splitIdx = Math.floor(rets.length * trainFraction);
  const nTrain = splitIdx;
  const nTest = rets.length - splitIdx;

  // Quantile bin edges fitted EXCLUSIVELY on training state values
  const sortedTrainState = states.slice(0, splitIdx).sort((a, b) => a - b);
  const binEdges = computeQuantileEdges(sortedTrainState, bins);
  const binLabels = makeBinLabels(bins, binEdges);

  const binnedStates = states.map((v) => getBin(v, binEdges));

  // Q-table indexed by [stateBin * 3 + posIdx][actionIdx], posIdx/actionIdx ∈ {0: -1, 1: 0, 2: +1}
  const nStates = bins * 3;
  const Q: number[][] = Array.from({ length: nStates }, () => [0, 0, 0]);

  const stateIdx = (b: number, posIdx: number) => b * 3 + posIdx;
  const argmaxAction = (sIdx: number): number => {
    const row = Q[sIdx];
    let best = 0;
    if (row[1] > row[best]) best = 1;
    if (row[2] > row[best]) best = 2;
    return best;
  };
  const chooseAction = (sIdx: number, eps: number): number => {
    if (rng() < eps) return Math.floor(rng() * 3);
    return argmaxAction(sIdx);
  };

  const episodeRewards: number[] = [];

  for (let ep = 0; ep < episodes; ep++) {
    const progress = episodes > 1 ? ep / (episodes - 1) : 1;
    const eps = 1.0 + (epsilonFinal - 1.0) * progress;
    let posIdx = 1; // start in cash (0)
    let epReward = 0;

    let s = stateIdx(binnedStates[0], posIdx);
    let a = chooseAction(s, eps);

    for (let t = 0; t < splitIdx - 1; t++) {
      const nextPosIdx = a;
      const actionVal = ACTIONS[a];
      const curPosVal = ACTIONS[posIdx];
      const turnover = Math.abs(actionVal - curPosVal);
      const r = actionVal * rets[t + 1] - costRate * turnover;
      epReward += r;

      const sNext = stateIdx(binnedStates[t + 1], nextPosIdx);
      if (method === 'sarsa') {
        const aNext = chooseAction(sNext, eps);
        const target = r + gamma * Q[sNext][aNext];
        Q[s][a] += alpha * (target - Q[s][a]);
        s = sNext;
        a = aNext;
      } else {
        const maxNext = Math.max(Q[sNext][0], Q[sNext][1], Q[sNext][2]);
        const target = r + gamma * maxNext;
        Q[s][a] += alpha * (target - Q[s][a]);
        s = sNext;
        a = chooseAction(s, eps);
      }
      posIdx = nextPosIdx;
    }
    episodeRewards.push(epReward * 100);
  }

  // Evaluate greedy policy strictly out-of-sample on [splitIdx .. length-1]
  let posIdx = 1; // cash at start of test
  let agentEq = 100;
  let bhEq = 100;
  let positionChanges = 0;
  let countShort = 0;
  let countCash = 0;
  let countLong = 0;

  const agentRets: number[] = [];
  const bhRets: number[] = [];
  const equityCurve: RLEquityPoint[] = [
    { step: 0, label: labels[splitIdx], agentEquity: 100, bhEquity: 100, position: 0 },
  ];

  for (let t = splitIdx; t < rets.length - 1; t++) {
    const s = stateIdx(binnedStates[t], posIdx);
    const a = argmaxAction(s);
    const actionVal = ACTIONS[a];
    const prevPosVal = ACTIONS[posIdx];
    const turnover = Math.abs(actionVal - prevPosVal);
    if (a !== posIdx) positionChanges++;

    if (actionVal === -1) countShort++;
    else if (actionVal === 0) countCash++;
    else countLong++;

    const nextRet = rets[t + 1];
    const stratRet = actionVal * nextRet - costRate * turnover;
    agentRets.push(stratRet);
    bhRets.push(nextRet);

    agentEq *= 1 + stratRet;
    bhEq *= 1 + nextRet;
    posIdx = a;

    equityCurve.push({
      step: t - splitIdx + 1,
      label: labels[t + 1],
      agentEquity: agentEq,
      bhEquity: bhEq,
      position: actionVal,
    });
  }

  const totalSteps = Math.max(1, agentRets.length);
  const years = totalSteps / periodsPerYear;
  const agentTotalReturnPct = (agentEq / 100 - 1) * 100;
  const bhTotalReturnPct = (bhEq / 100 - 1) * 100;
  const agentAnnReturnPct = years > 0 && agentEq > 0 ? (Math.pow(agentEq / 100, 1 / years) - 1) * 100 : 0;
  const bhAnnReturnPct = years > 0 && bhEq > 0 ? (Math.pow(bhEq / 100, 1 / years) - 1) * 100 : 0;

  const aStats = meanAndStd(agentRets);
  const bStats = meanAndStd(bhRets);
  const agentAnnVolPct = aStats.std * Math.sqrt(periodsPerYear) * 100;
  const bhAnnVolPct = bStats.std * Math.sqrt(periodsPerYear) * 100;
  const agentSharpe = aStats.std > 1e-12 ? (aStats.mean / aStats.std) * Math.sqrt(periodsPerYear) : 0;
  const bhSharpe = bStats.std > 1e-12 ? (bStats.mean / bStats.std) * Math.sqrt(periodsPerYear) : 0;

  const agentMaxDdPct = maxDrawdownPct(equityCurve.map((p) => p.agentEquity));
  const bhMaxDdPct = maxDrawdownPct(equityCurve.map((p) => p.bhEquity));

  // Build readable Q-table
  const qTable: RLQRow[] = [];
  for (let b = 0; b < bins; b++) {
    for (let p = 0; p < 3; p++) {
      const s = stateIdx(b, p);
      const bestIdx = argmaxAction(s);
      const bestAction = ACTIONS[bestIdx];
      qTable.push({
        stateBin: b,
        stateLabel: binLabels[b],
        currentPos: ACTIONS[p],
        currentPosLabel: POS_LABEL[ACTIONS[p]],
        qShort: Q[s][0],
        qCash: Q[s][1],
        qLong: Q[s][2],
        bestAction,
        bestActionLabel: POS_LABEL[bestAction],
      });
    }
  }

  const methodLabel = method === 'sarsa' ? 'SARSA' : 'Q-learning';
  const excessReturnPct = agentTotalReturnPct - bhTotalReturnPct;

  return {
    method,
    methodLabel,
    returnsCol,
    stateCol,
    bins,
    binEdges,
    binLabels,
    costBps,
    alpha,
    gamma,
    epsilonFinal,
    episodes,
    trainFraction,
    periodsPerYear,
    seed,
    nTrain,
    nTest,
    agentTotalReturnPct,
    bhTotalReturnPct,
    agentAnnReturnPct,
    bhAnnReturnPct,
    agentAnnVolPct,
    bhAnnVolPct,
    agentSharpe,
    bhSharpe,
    agentMaxDdPct,
    bhMaxDdPct,
    excessReturnPct,
    positionChanges,
    pctShort: (countShort / totalSteps) * 100,
    pctCash: (countCash / totalSteps) * 100,
    pctLong: (countLong / totalSteps) * 100,
    qTable,
    equityCurve,
    episodeRewards,
    summary: `${methodLabel} (${costBps} pb): prueba ${agentTotalReturnPct >= 0 ? '+' : ''}${agentTotalReturnPct.toFixed(1)}% vs Comprar y mantener ${bhTotalReturnPct >= 0 ? '+' : ''}${bhTotalReturnPct.toFixed(1)}% · Sharpe ${agentSharpe.toFixed(2)} · ${positionChanges} cambios de posición.`,
  };
}
