import { createRng, invertMatrix } from './stats';
import { annualizationFactor, MultiTickerResult } from './multiTicker';

export type CovEstimatorKind = 'sample' | 'ledoit_wolf' | 'ewma';
export type RebalanceFreq = 'none' | 'monthly' | 'quarterly';

export interface PortfolioAllocation {
  id: 'gmvp' | 'max_sharpe' | 'risk_parity' | 'equal_weight' | 'black_litterman';
  label: string;
  weights: number[];
  riskContributions: number[]; // fractional sum to 1 (approx)
  expectedReturn: number; // annualized
  volatility: number; // annualized
  sharpe: number;
  finalValue10k: number;
  outOfSampleReturnPct: number;
  maxDrawdownPct: number;
  turnoverTotal: number;
  txCostTotal: number;
}

export interface FrontierPoint {
  volatility: number;
  expectedReturn: number;
  sharpe: number;
}

export interface BacktestSeriesPoint {
  date: string;
  split: 'TR' | 'TE';
  gmvp: number;
  maxSharpe: number;
  riskParity: number;
  equalWeight: number;
  blackLitterman: number;
  benchmark: number;
}

export interface PortfolioOptResult {
  title: string;
  tickers: string[];
  benchmarkTicker: string;
  rfAnnual: number;
  covEstimator: CovEstimatorKind;
  allowShort: boolean;
  minWeight: number;
  maxWeight: number;
  rebalance: RebalanceFreq;
  feeBps: number;
  slippageBps: number;
  trainRatio: number;
  portfolios: PortfolioAllocation[];
  frontierCurve: FrontierPoint[];
  mcCloud: FrontierPoint[];
  calLine: { vol: number; ret: number }[];
  assetPoints: { ticker: string; vol: number; ret: number; sharpe: number }[];
  benchmarkPoint?: { ticker: string; vol: number; ret: number; sharpe: number };
  backtest: BacktestSeriesPoint[];
  portfolioReturnsTE: Record<string, number[]>; // for downstream RiskMetrics
  benchmarkReturnsTE: number[];
  notes: string[];
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function matVec(A: number[][], x: number[]): number[] {
  return A.map((row) => dot(row, x));
}

function portfolioVar(w: number[], cov: number[][]): number {
  const sw = matVec(cov, w);
  return Math.max(1e-12, dot(w, sw));
}

/**
 * Projects weight vector w onto the bounded simplex: sum(w) = 1, lo <= w_i <= hi
 */
function projectBoundedSimplex(w: number[], lo: number, hi: number): number[] {
  const n = w.length;
  // Bisection on Lagrange multiplier lambda: sum(clamp(w_i - lambda, lo, hi)) = 1
  let lowLam = Math.min(...w) - hi - 1;
  let highLam = Math.max(...w) - lo + 1;
  for (let iter = 0; iter < 60; iter++) {
    const mid = 0.5 * (lowLam + highLam);
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.max(lo, Math.min(hi, w[i] - mid));
    if (s > 1) lowLam = mid;
    else highLam = mid;
  }
  const lam = 0.5 * (lowLam + highLam);
  const out = w.map((v) => Math.max(lo, Math.min(hi, v - lam)));
  const sum = out.reduce((a, b) => a + b, 0);
  if (Math.abs(sum - 1) > 1e-8 && Math.abs(sum) > 1e-8) {
    return out.map((v) => v / sum);
  }
  return out;
}

export function estimateCovariance(
  returnsMatrix: number[][], // rows = time, cols = assets
  kind: CovEstimatorKind,
  annFactor = 252
): { mu: number[]; cov: number[][] } {
  const T = returnsMatrix.length;
  const N = T > 0 ? returnsMatrix[0].length : 0;
  const mu = new Array(N).fill(0);
  for (let t = 0; t < T; t++) {
    for (let j = 0; j < N; j++) mu[j] += returnsMatrix[t][j];
  }
  for (let j = 0; j < N; j++) mu[j] = (mu[j] / Math.max(1, T)) * annFactor;

  const sampleCov: number[][] = Array.from({ length: N }, () => new Array(N).fill(0));
  const dailyMu = mu.map((m) => m / annFactor);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < N; i++) {
      const di = returnsMatrix[t][i] - dailyMu[i];
      for (let j = i; j < N; j++) {
        sampleCov[i][j] += di * (returnsMatrix[t][j] - dailyMu[j]);
      }
    }
  }
  const denom = Math.max(1, T - 1);
  for (let i = 0; i < N; i++) {
    for (let j = i; j < N; j++) {
      const val = (sampleCov[i][j] / denom) * annFactor;
      sampleCov[i][j] = val;
      sampleCov[j][i] = val;
    }
  }

  if (kind === 'sample' || N <= 1) {
    return { mu, cov: sampleCov };
  }

  if (kind === 'ewma') {
    const lambda = 0.94;
    const ewma: number[][] = Array.from({ length: N }, (_, i) => [...sampleCov[i]]);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < N; i++) {
        const di = returnsMatrix[t][i] - dailyMu[i];
        for (let j = i; j < N; j++) {
          const dj = returnsMatrix[t][j] - dailyMu[j];
          ewma[i][j] = lambda * ewma[i][j] + (1 - lambda) * (di * dj * annFactor);
          ewma[j][i] = ewma[i][j];
        }
      }
    }
    return { mu, cov: ewma };
  }

  // Ledoit-Wolf shrinkage towards constant-correlation target F
  const stds = Array.from({ length: N }, (_, i) => Math.sqrt(Math.max(1e-10, sampleCov[i][i])));
  let sumCorr = 0;
  let countCorr = 0;
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      sumCorr += sampleCov[i][j] / (stds[i] * stds[j]);
      countCorr += 1;
    }
  }
  const rBar = countCorr > 0 ? sumCorr / countCorr : 0;
  const target: number[][] = Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (_, j) => (i === j ? sampleCov[i][i] : rBar * stds[i] * stds[j]))
  );
  // Adaptive shrinkage intensity delta in [0.05, 0.65] proportional to N / T
  const delta = Math.max(0.05, Math.min(0.65, (N / Math.max(20, T)) * 2.5));
  const shrunk = sampleCov.map((row, i) => row.map((v, j) => (1 - delta) * v + delta * target[i][j]));
  return { mu, cov: shrunk };
}

function solveGMVP(cov: number[][], lo: number, hi: number): number[] {
  const N = cov.length;
  let w = new Array(N).fill(1 / N);
  const maxEigApprox = Math.max(...cov.map((r) => r.reduce((a, b) => a + Math.abs(b), 0))) || 1;
  const step = 1 / (2 * maxEigApprox);
  for (let iter = 0; iter < 500; iter++) {
    const grad = matVec(cov, w).map((v) => 2 * v);
    const next = projectBoundedSimplex(
      w.map((wi, i) => wi - step * grad[i]),
      lo,
      hi
    );
    const diff = next.reduce((a, v, i) => a + Math.abs(v - w[i]), 0);
    w = next;
    if (diff < 1e-9) break;
  }
  return w;
}

function solveMinVarForTarget(mu: number[], cov: number[][], targetRet: number, lo: number, hi: number): number[] {
  const N = cov.length;
  let w = new Array(N).fill(1 / N);
  const rho = 25;
  const step = 0.04;
  for (let iter = 0; iter < 450; iter++) {
    const sw = matVec(cov, w);
    const ret = dot(w, mu);
    const err = ret - targetRet;
    const grad = sw.map((v, i) => 2 * v + 2 * rho * err * mu[i]);
    const lr = step / (1 + iter * 0.008);
    w = projectBoundedSimplex(
      w.map((wi, i) => wi - lr * grad[i]),
      lo,
      hi
    );
  }
  return w;
}

function solveMaxSharpe(mu: number[], cov: number[][], rf: number, lo: number, hi: number): number[] {
  const N = cov.length;
  let bestW = solveGMVP(cov, lo, hi);
  let bestS = (dot(bestW, mu) - rf) / Math.sqrt(portfolioVar(bestW, cov));

  // Multi-start projected gradient ascent + grid along frontier target returns
  const minR = Math.min(...mu);
  const maxR = Math.max(...mu);
  const steps = 16;
  for (let s = 0; s <= steps; s++) {
    const tr = minR + (s / steps) * (maxR - minR);
    const wCand = solveMinVarForTarget(mu, cov, tr, lo, hi);
    const sh = (dot(wCand, mu) - rf) / Math.sqrt(portfolioVar(wCand, cov));
    if (sh > bestS) {
      bestS = sh;
      bestW = wCand;
    }
  }

  // Refine with projected gradient ascent on Sharpe ratio
  let w = [...bestW];
  for (let iter = 0; iter < 400; iter++) {
    const sw = matVec(cov, w);
    const pv = Math.max(1e-12, dot(w, sw));
    const vol = Math.sqrt(pv);
    const excess = dot(w, mu) - rf;
    const grad = mu.map((mi, i) => (mi * vol - excess * (sw[i] / vol)) / pv);
    const gNorm = Math.sqrt(grad.reduce((a, b) => a + b * b, 0)) || 1;
    const lr = 0.03 / (1 + iter * 0.01);
    const next = projectBoundedSimplex(
      w.map((wi, i) => wi + (lr * grad[i]) / gNorm),
      lo,
      hi
    );
    const sh = (dot(next, mu) - rf) / Math.sqrt(portfolioVar(next, cov));
    if (sh >= bestS - 1e-10) {
      w = next;
      if (sh > bestS) {
        bestS = sh;
        bestW = [...next];
      }
    }
  }
  return bestW;
}

function solveRiskParity(cov: number[][]): number[] {
  const N = cov.length;
  let w = Array.from({ length: N }, (_, i) => 1 / Math.sqrt(Math.max(1e-8, cov[i][i])));
  const s0 = w.reduce((a, b) => a + b, 0);
  w = w.map((v) => v / s0);

  for (let iter = 0; iter < 300; iter++) {
    const sw = matVec(cov, w);
    const pv = Math.max(1e-12, dot(w, sw));
    const targetRC = pv / N;
    let maxErr = 0;
    const next = w.map((wi, i) => {
      const rc = wi * sw[i];
      maxErr = Math.max(maxErr, Math.abs(rc - targetRC) / pv);
      const ratio = rc > 1e-12 ? targetRC / rc : 1;
      return Math.max(1e-5, wi * Math.pow(ratio, 0.35));
    });
    const sum = next.reduce((a, b) => a + b, 0);
    w = next.map((v) => v / sum);
    if (maxErr < 1e-6) break;
  }
  return w;
}

function riskContributions(w: number[], cov: number[][]): number[] {
  const sw = matVec(cov, w);
  const pv = Math.max(1e-12, dot(w, sw));
  return w.map((wi, i) => (wi * sw[i]) / pv);
}

function parseBlackLittermanViews(
  viewsRaw: string,
  tickers: string[],
  muBase: number[],
  cov: number[][],
  rf: number
): number[] {
  const N = tickers.length;
  const tau = 0.05;
  const lambda = 2.5;
  const wMkt = new Array(N).fill(1 / N);
  const pi = matVec(cov, wMkt).map((v) => lambda * v + rf);

  const items = viewsRaw
    .split(/[;\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (items.length === 0) {
    // Gentle equilibrium blend if no explicit view entered
    return pi.map((p, i) => 0.65 * p + 0.35 * muBase[i]);
  }

  const P: number[][] = [];
  const Q: number[] = [];
  for (const item of items) {
    const [expr, valStr] = item.split(':');
    const qVal = Number(valStr);
    if (!expr || !Number.isFinite(qVal)) continue;
    const row = new Array(N).fill(0);
    if (expr.includes('>')) {
      const [lhs, rhs] = expr.split('>').map((x) => x.trim().toUpperCase());
      const iL = tickers.indexOf(lhs);
      const iR = tickers.indexOf(rhs);
      if (iL >= 0 && iR >= 0 && iL !== iR) {
        row[iL] = 1;
        row[iR] = -1;
        P.push(row);
        Q.push(qVal);
      }
    } else {
      const idx = tickers.indexOf(expr.trim().toUpperCase());
      if (idx >= 0) {
        row[idx] = 1;
        P.push(row);
        Q.push(qVal);
      }
    }
  }
  if (P.length === 0) return pi.map((p, i) => 0.65 * p + 0.35 * muBase[i]);

  try {
    // Posterior mu = [(tau*Sigma)^-1 + P^T * Omega^-1 * P]^-1 * [(tau*Sigma)^-1 * pi + P^T * Omega^-1 * Q]
    const tauCov = cov.map((r) => r.map((v) => v * tau));
    const tauCovInv = invertMatrix(tauCov);
    const omegaDiag = P.map((row) => Math.max(1e-5, dot(row, matVec(tauCov, row))));
    const A = tauCovInv.map((r) => [...r]);
    const b = matVec(tauCovInv, pi);
    for (let k = 0; k < P.length; k++) {
      const invOm = 1 / omegaDiag[k];
      for (let i = 0; i < N; i++) {
        b[i] += P[k][i] * invOm * Q[k];
        for (let j = 0; j < N; j++) {
          A[i][j] += P[k][i] * invOm * P[k][j];
        }
      }
    }
    const Ainv = invertMatrix(A);
    return matVec(Ainv, b);
  } catch {
    return pi;
  }
}

function simulateRebalancedBacktest(
  returnsMatrix: number[][],
  dates: string[],
  cutTr: number,
  targetWeights: number[],
  rebalance: RebalanceFreq,
  feeBps: number,
  slippageBps: number
): { values: number[]; teReturns: number[]; turnoverTotal: number; txCostTotal: number; maxDdPct: number } {
  const N = targetWeights.length;
  const costRate = (Math.max(0, feeBps) + Math.max(0, slippageBps)) / 10000;
  let equity = 10000;
  let peak = equity;
  let maxDd = 0;
  let w = [...targetWeights];
  let turnoverTotal = 0;
  let txCostTotal = 0;
  const values: number[] = [];
  const teReturns: number[] = [];

  for (let t = 0; t < returnsMatrix.length; t++) {
    const r = returnsMatrix[t];
    let portRet = 0;
    for (let j = 0; j < N; j++) portRet += w[j] * r[j];

    // Check periodic rebalancing
    const d = dates[t] ?? '';
    const prevD = t > 0 ? dates[t - 1] ?? '' : '';
    const newMonth = d.slice(0, 7) !== prevD.slice(0, 7);
    const monthNum = Number(d.slice(5, 7));
    const prevMonthNum = Number(prevD.slice(5, 7));
    const newQuarter = Math.floor((monthNum - 1) / 3) !== Math.floor((prevMonthNum - 1) / 3) || d.slice(0, 4) !== prevD.slice(0, 4);
    const shouldRebal = t > 0 && ((rebalance === 'monthly' && newMonth) || (rebalance === 'quarterly' && newQuarter));

    // Drift weights
    const denom = 1 + portRet;
    const drifted = w.map((wi, j) => (Math.abs(denom) > 1e-8 ? (wi * (1 + r[j])) / denom : targetWeights[j]));
    if (shouldRebal) {
      let turn = 0;
      for (let j = 0; j < N; j++) turn += Math.abs(targetWeights[j] - drifted[j]);
      const cost = turn * costRate;
      portRet -= cost;
      if (t >= cutTr) {
        turnoverTotal += turn;
        txCostTotal += equity * cost;
      }
      w = [...targetWeights];
    } else {
      w = drifted;
    }

    equity = equity * (1 + portRet);
    values.push(equity);
    if (t >= cutTr) teReturns.push(portRet);
    if (equity > peak) peak = equity;
    const dd = peak > 0 ? (peak - equity) / peak : 0;
    if (dd > maxDd) maxDd = dd;
  }

  return {
    values,
    teReturns,
    turnoverTotal,
    txCostTotal,
    maxDdPct: maxDd * 100,
  };
}

export function computePortfolioOptimization(
  multi: MultiTickerResult,
  options: {
    benchmarkTicker?: string;
    rfAnnual?: number;
    covEstimator?: CovEstimatorKind;
    allowShort?: boolean;
    minWeight?: number;
    maxWeight?: number;
    mcSamples?: number;
    rebalance?: RebalanceFreq;
    feeBps?: number;
    slippageBps?: number;
    trainRatio?: number;
    blViews?: string;
    seed?: number;
  } = {}
): PortfolioOptResult {
  const requestedBench = (options.benchmarkTicker ?? '').trim().toUpperCase();
  const benchTicker =
    requestedBench && (requestedBench === multi.benchmarkTicker || Boolean(multi.returnsByTicker[requestedBench]))
      ? requestedBench
      : multi.benchmarkTicker
        ? multi.benchmarkTicker
        : multi.tickers.includes('SPY')
          ? 'SPY'
          : '';

  // Strictly exclude benchmark from investable portfolio universe if >= 2 other assets remain
  const filteredTickers = benchTicker
    ? multi.tickers.filter((t) => t !== benchTicker)
    : [...multi.tickers];
  const tickers = filteredTickers.length >= 2 ? filteredTickers : [...multi.tickers];
  const benchmarkExcluded = Boolean(benchTicker && tickers.every((t) => t !== benchTicker));

  const N = tickers.length;
  if (N < 2) {
    throw new Error('La optimización de portafolio requiere al menos 2 activos invertibles (excluyendo el benchmark).');
  }
  const annFactor = annualizationFactor(multi.interval);
  const rf = Number.isFinite(options.rfAnnual) ? Number(options.rfAnnual) : 0.04;
  const covEst: CovEstimatorKind = options.covEstimator ?? 'ledoit_wolf';
  const allowShort = Boolean(options.allowShort);
  const loRaw = allowShort ? Math.min(-0.5, Number(options.minWeight ?? -0.25)) : Math.max(0, Number(options.minWeight ?? 0));
  const hiRaw = Math.min(1, Math.max(1 / N + 0.01, Number(options.maxWeight ?? (allowShort ? 1.0 : 0.6))));
  const lo = Math.min(loRaw, 1 / N - 0.001);
  const hi = Math.max(hiRaw, 1 / N + 0.001);
  const rebalance: RebalanceFreq = options.rebalance ?? 'monthly';
  const feeBps = Math.max(0, Number(options.feeBps ?? 5));
  const slippageBps = Math.max(0, Number(options.slippageBps ?? 2));
  const trainRatio = Math.max(0.45, Math.min(0.85, Number(options.trainRatio ?? 0.7)));
  const mcSamples = Math.max(500, Math.min(6000, Math.round(Number(options.mcSamples ?? 2500))));

  const T = Math.min(...tickers.map((t) => multi.returnsByTicker[t]?.length ?? 0));
  const retDates = multi.dates.slice(multi.dates.length - T);
  const retMatrix: number[][] = Array.from({ length: T }, (_, t) =>
    tickers.map((tk) => multi.returnsByTicker[tk][t] ?? 0)
  );
  const cutTr = Math.max(20, Math.floor(T * trainRatio));
  const trMatrix = retMatrix.slice(0, cutTr);

  // Estimate mu and covariance STRICTLY on TR (out-of-sample valid!)
  const { mu, cov } = estimateCovariance(trMatrix, covEst, annFactor);
  const muBL = parseBlackLittermanViews(options.blViews ?? '', tickers, mu, cov, rf);

  const wGMVP = solveGMVP(cov, lo, hi);
  const wMaxSharpe = solveMaxSharpe(mu, cov, rf, lo, hi);
  const wRP = solveRiskParity(cov);
  const wEW = new Array(N).fill(1 / N);
  const wBL = solveMaxSharpe(muBL, cov, rf, lo, hi);

  const defs: { id: PortfolioAllocation['id']; label: string; w: number[]; useMu: number[] }[] = [
    { id: 'gmvp', label: 'Mínima Varianza (GMVP)', w: wGMVP, useMu: mu },
    { id: 'max_sharpe', label: 'Máximo Sharpe (Tangencia)', w: wMaxSharpe, useMu: mu },
    { id: 'risk_parity', label: 'Paridad de Riesgo (ERC)', w: wRP, useMu: mu },
    { id: 'equal_weight', label: 'Igual Ponderado (1/N)', w: wEW, useMu: mu },
    { id: 'black_litterman', label: 'Black-Litterman', w: wBL, useMu: muBL },
  ];

  const btResults: Record<string, ReturnType<typeof simulateRebalancedBacktest>> = {};
  const portfolios: PortfolioAllocation[] = defs.map((d) => {
    const expR = dot(d.w, d.useMu);
    const vol = Math.sqrt(portfolioVar(d.w, cov));
    const sh = vol > 1e-8 ? (expR - rf) / vol : 0;
    const bt = simulateRebalancedBacktest(retMatrix, retDates, cutTr, d.w, rebalance, feeBps, slippageBps);
    btResults[d.id] = bt;
    const teStart = bt.values[cutTr] ?? 10000;
    const teEnd = bt.values[bt.values.length - 1] ?? teStart;
    return {
      id: d.id,
      label: d.label,
      weights: d.w,
      riskContributions: riskContributions(d.w, cov),
      expectedReturn: expR,
      volatility: vol,
      sharpe: sh,
      finalValue10k: bt.values[bt.values.length - 1] ?? 10000,
      outOfSampleReturnPct: teStart > 0 ? ((teEnd / teStart) - 1) * 100 : 0,
      maxDrawdownPct: bt.maxDdPct,
      turnoverTotal: bt.turnoverTotal,
      txCostTotal: bt.txCostTotal,
    };
  });

  // Efficient frontier curve
  const minR = Math.min(...mu);
  const maxR = Math.max(...mu);
  const frontierCurve: FrontierPoint[] = [];
  for (let i = 0; i <= 24; i++) {
    const target = minR + (i / 24) * (maxR - minR);
    const wf = solveMinVarForTarget(mu, cov, target, lo, hi);
    const rF = dot(wf, mu);
    const vF = Math.sqrt(portfolioVar(wf, cov));
    frontierCurve.push({ volatility: vF, expectedReturn: rF, sharpe: vF > 1e-8 ? (rF - rf) / vF : 0 });
  }
  frontierCurve.sort((a, b) => a.volatility - b.volatility);

  // Monte Carlo random cloud
  const rng = createRng(options.seed ?? 42);
  const mcCloud: FrontierPoint[] = [];
  for (let m = 0; m < mcSamples; m++) {
    const raw = Array.from({ length: N }, () => (allowShort ? rng() * 2 - 0.5 : -Math.log(Math.max(1e-6, rng()))));
    const sum = raw.reduce((a, b) => a + b, 0);
    const w = projectBoundedSimplex(
      raw.map((x) => (Math.abs(sum) > 1e-8 ? x / sum : 1 / N)),
      lo,
      hi
    );
    const rM = dot(w, mu);
    const vM = Math.sqrt(portfolioVar(w, cov));
    mcCloud.push({ volatility: vM, expectedReturn: rM, sharpe: vM > 1e-8 ? (rM - rf) / vM : 0 });
  }

  const maxShPort = portfolios.find((p) => p.id === 'max_sharpe')!;
  const maxVolAxis = Math.max(...frontierCurve.map((p) => p.volatility), ...tickers.map((_, i) => Math.sqrt(cov[i][i]))) * 1.1;
  const calLine = [
    { vol: 0, ret: rf },
    { vol: maxVolAxis, ret: rf + maxShPort.sharpe * maxVolAxis },
  ];

  const assetPoints = tickers.map((tk, i) => {
    const vol = Math.sqrt(Math.max(1e-10, cov[i][i]));
    return { ticker: tk, vol, ret: mu[i], sharpe: (mu[i] - rf) / vol };
  });

  // Benchmark equity curve & risk-return reference point (computed on TR strictly)
  const rawBenchRets =
    benchTicker && benchTicker === multi.benchmarkTicker && multi.benchmarkReturns
      ? multi.benchmarkReturns
      : benchTicker && multi.returnsByTicker[benchTicker]
        ? multi.returnsByTicker[benchTicker]
        : null;
  const benchRets = rawBenchRets ? rawBenchRets.slice(rawBenchRets.length - T) : retMatrix.map((r) => r[0]);
  const benchLabel = benchTicker || tickers[0];

  let benchmarkPoint: PortfolioOptResult['benchmarkPoint'];
  if (rawBenchRets && benchRets.length >= cutTr) {
    const bTr = benchRets.slice(0, cutTr);
    const bMean = bTr.reduce((a, b) => a + b, 0) / Math.max(1, bTr.length);
    const bVar = bTr.reduce((a, b) => a + (b - bMean) ** 2, 0) / Math.max(1, bTr.length - 1);
    const bRetAnn = bMean * annFactor;
    const bVolAnn = Math.sqrt(Math.max(1e-10, bVar * annFactor));
    benchmarkPoint = {
      ticker: benchLabel,
      vol: bVolAnn,
      ret: bRetAnn,
      sharpe: bVolAnn > 1e-8 ? (bRetAnn - rf) / bVolAnn : 0,
    };
  }

  let benchEq = 10000;
  const backtest: BacktestSeriesPoint[] = [];
  for (let t = 0; t < T; t++) {
    benchEq *= 1 + (benchRets[t] ?? 0);
    backtest.push({
      date: retDates[t] ?? `t${t}`,
      split: t < cutTr ? 'TR' : 'TE',
      gmvp: btResults.gmvp.values[t],
      maxSharpe: btResults.max_sharpe.values[t],
      riskParity: btResults.risk_parity.values[t],
      equalWeight: btResults.equal_weight.values[t],
      blackLitterman: btResults.black_litterman.values[t],
      benchmark: benchEq,
    });
  }

  return {
    title: `Optimización Markowitz (${N} activos · ${covEst}${benchTicker ? ` · Ref: ${benchLabel}` : ''})`,
    tickers,
    benchmarkTicker: benchLabel,
    rfAnnual: rf,
    covEstimator: covEst,
    allowShort,
    minWeight: lo,
    maxWeight: hi,
    rebalance,
    feeBps,
    slippageBps,
    trainRatio,
    portfolios,
    frontierCurve,
    mcCloud: mcCloud.slice(0, 600), // cap rendered SVG points for crisp 60fps
    calLine,
    assetPoints,
    benchmarkPoint,
    backtest,
    portfolioReturnsTE: {
      GMVP: btResults.gmvp.teReturns,
      'Max Sharpe': btResults.max_sharpe.teReturns,
      'Risk Parity': btResults.risk_parity.teReturns,
      '1/N': btResults.equal_weight.teReturns,
      'Black-Litterman': btResults.black_litterman.teReturns,
    },
    benchmarkReturnsTE: benchRets.slice(cutTr),
    notes: [
      benchmarkExcluded
        ? `Benchmark (${benchLabel}) excluido de la optimización y utilizado exclusivamente como referencia.`
        : `Referencia de desempeño: ${benchLabel}.`,
      `Parámetros (μ, Σ) estimados exclusivamente en TR (${cutTr} sesiones); backtest fuera de muestra en TE (${T - cutTr} sesiones).`,
      `Restricciones aplicadas: Σw = 1, wᵢ ∈ [${(lo * 100).toFixed(0)}%, ${(hi * 100).toFixed(0)}%], ventas en corto=${allowShort ? 'Sí' : 'No'}.`,
      `Rebalanceo=${rebalance} con costos de ${feeBps} bps comisión + ${slippageBps} bps slippage.`,
    ],
  };
}
