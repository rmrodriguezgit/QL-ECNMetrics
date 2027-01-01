import { createRng, randNormal } from './stats';
import { DataRow, Dataset, NodeParams } from './types';
import { sanitizeAlias } from './worldbank';

export type RandomDistId =
  | 'normal'
  | 'uniform'
  | 'exponential'
  | 'binomial'
  | 'poisson'
  | 'student_t'
  | 'chi2'
  | 'lognormal'
  | 'gamma'
  | 'beta'
  | 'bernoulli';

export interface RandomParamField {
  key: 'param1' | 'param2';
  label: string;
  defaultValue: number;
  min?: number;
  max?: number;
  step?: number;
}

export interface RandomDistSpec {
  id: RandomDistId;
  label: string;
  formula: string;
  params: RandomParamField[];
}

export const RANDOM_DISTRIBUTIONS: RandomDistSpec[] = [
  {
    id: 'normal',
    label: 'Normal N(μ, σ²)',
    formula: 'X ~ N(μ, σ²)',
    params: [
      { key: 'param1', label: 'Media (μ)', defaultValue: 0, step: 0.5 },
      { key: 'param2', label: 'Desviación estándar (σ)', defaultValue: 1, min: 0.0001, step: 0.1 },
    ],
  },
  {
    id: 'uniform',
    label: 'Uniforme U(a, b)',
    formula: 'X ~ U(a, b)',
    params: [
      { key: 'param1', label: 'Mínimo (a)', defaultValue: 0, step: 0.5 },
      { key: 'param2', label: 'Máximo (b)', defaultValue: 10, step: 0.5 },
    ],
  },
  {
    id: 'exponential',
    label: 'Exponencial Exp(λ)',
    formula: 'X ~ Exp(λ)',
    params: [
      { key: 'param1', label: 'Tasa (λ > 0)', defaultValue: 1, min: 0.0001, step: 0.1 },
    ],
  },
  {
    id: 'binomial',
    label: 'Binomial Bin(m, p)',
    formula: 'X ~ Bin(m, p)',
    params: [
      { key: 'param1', label: 'Ensayos (m)', defaultValue: 10, min: 1, max: 1000, step: 1 },
      { key: 'param2', label: 'Probabilidad (p)', defaultValue: 0.5, min: 0, max: 1, step: 0.05 },
    ],
  },
  {
    id: 'poisson',
    label: 'Poisson Pois(λ)',
    formula: 'X ~ Pois(λ)',
    params: [
      { key: 'param1', label: 'Media / tasa (λ > 0)', defaultValue: 4, min: 0.01, max: 500, step: 0.5 },
    ],
  },
  {
    id: 'student_t',
    label: 't de Student t(ν)',
    formula: 'X ~ t(ν)',
    params: [
      { key: 'param1', label: 'Grados de libertad (ν)', defaultValue: 10, min: 1, max: 500, step: 1 },
    ],
  },
  {
    id: 'chi2',
    label: 'Chi-cuadrado χ²(ν)',
    formula: 'X ~ χ²(ν)',
    params: [
      { key: 'param1', label: 'Grados de libertad (ν)', defaultValue: 5, min: 1, max: 500, step: 1 },
    ],
  },
  {
    id: 'lognormal',
    label: 'Log-normal LN(μ, σ²)',
    formula: 'X = exp(μ + σZ)',
    params: [
      { key: 'param1', label: 'Media log (μ)', defaultValue: 0, step: 0.2 },
      { key: 'param2', label: 'Desv. log (σ)', defaultValue: 0.5, min: 0.0001, step: 0.1 },
    ],
  },
  {
    id: 'gamma',
    label: 'Gamma Γ(α, β)',
    formula: 'X ~ Gamma(forma α, escala β)',
    params: [
      { key: 'param1', label: 'Forma (α > 0)', defaultValue: 2, min: 0.05, step: 0.2 },
      { key: 'param2', label: 'Escala (β > 0)', defaultValue: 1.5, min: 0.05, step: 0.2 },
    ],
  },
  {
    id: 'beta',
    label: 'Beta B(α, β)',
    formula: 'X ~ Beta(α, β)',
    params: [
      { key: 'param1', label: 'Forma (α > 0)', defaultValue: 2, min: 0.05, step: 0.2 },
      { key: 'param2', label: 'Forma (β > 0)', defaultValue: 5, min: 0.05, step: 0.2 },
    ],
  },
  {
    id: 'bernoulli',
    label: 'Bernoulli Bern(p)',
    formula: 'X ∈ {0, 1}',
    params: [
      { key: 'param1', label: 'Probabilidad de éxito (p)', defaultValue: 0.5, min: 0, max: 1, step: 0.05 },
    ],
  },
];

export function getRandomDistSpec(id: string): RandomDistSpec {
  return RANDOM_DISTRIBUTIONS.find((d) => d.id === id) ?? RANDOM_DISTRIBUTIONS[0];
}

// Marsaglia & Tsang exact Gamma(shape, scale) sampler
function randGamma(rng: () => number, shape: number, scale = 1): number {
  const k = Math.max(1e-4, shape);
  if (k < 1) {
    const u = Math.max(1e-12, rng());
    return randGamma(rng, k + 1, scale) * Math.pow(u, 1 / k);
  }
  const d = k - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x = randNormal(rng);
    let v = 1 + c * x;
    if (v <= 0) continue;
    v = v * v * v;
    const u = Math.max(1e-12, rng());
    if (u < 1 - 0.0331 * x * x * x * x) return d * v * scale;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v * scale;
  }
}

function randPoisson(rng: () => number, lambda: number): number {
  const lam = Math.max(1e-6, lambda);
  if (lam <= 30) {
    const L = Math.exp(-lam);
    let k = 0;
    let p = 1;
    do {
      k += 1;
      p *= rng();
    } while (p > L);
    return k - 1;
  }
  // Normal approximation rounded for large lambda
  return Math.max(0, Math.round(lam + Math.sqrt(lam) * randNormal(rng)));
}

function sampleOne(
  dist: RandomDistId,
  rng: () => number,
  p1: number,
  p2: number
): number {
  switch (dist) {
    case 'normal': {
      const sigma = Math.max(1e-6, p2);
      return p1 + sigma * randNormal(rng);
    }
    case 'uniform': {
      const lo = Math.min(p1, p2);
      const hi = Math.max(p1, p2);
      return lo + rng() * (hi - lo || 1);
    }
    case 'exponential': {
      const lam = Math.max(1e-6, p1);
      const u = Math.max(1e-12, rng());
      return -Math.log(u) / lam;
    }
    case 'binomial': {
      const m = Math.max(1, Math.min(1000, Math.round(p1)));
      const p = Math.max(0, Math.min(1, p2));
      let succ = 0;
      for (let i = 0; i < m; i++) {
        if (rng() < p) succ += 1;
      }
      return succ;
    }
    case 'poisson':
      return randPoisson(rng, Math.max(0.01, Math.min(500, p1)));
    case 'student_t': {
      const df = Math.max(1, Math.min(500, p1));
      const z = randNormal(rng);
      const chi = randGamma(rng, df / 2, 2);
      return z / Math.sqrt(chi / df);
    }
    case 'chi2': {
      const df = Math.max(1, Math.min(500, p1));
      return randGamma(rng, df / 2, 2);
    }
    case 'lognormal': {
      const sigma = Math.max(1e-6, p2);
      return Math.exp(p1 + sigma * randNormal(rng));
    }
    case 'gamma': {
      const alpha = Math.max(0.05, p1);
      const beta = Math.max(0.05, p2);
      return randGamma(rng, alpha, beta);
    }
    case 'beta': {
      const alpha = Math.max(0.05, p1);
      const beta = Math.max(0.05, p2);
      const x = randGamma(rng, alpha, 1);
      const y = randGamma(rng, beta, 1);
      return x / (x + y || 1);
    }
    case 'bernoulli': {
      const p = Math.max(0, Math.min(1, p1));
      return rng() < p ? 1 : 0;
    }
  }
}

export function getRandomColumnNames(params: NodeParams): string[] {
  const colsCount = Math.max(1, Math.min(10, Math.round(Number(params.cols ?? 1) || 1)));
  const base = sanitizeAlias(String(params.col_name ?? 'x'), 'x');
  if (colsCount === 1) return [base];
  return Array.from({ length: colsCount }, (_, i) => `${base}${i + 1}`);
}

export function generateRandomDataset(params: NodeParams): Dataset {
  const spec = getRandomDistSpec(String(params.distribution ?? 'normal'));
  const n = Math.max(5, Math.min(5000, Math.round(Number(params.n ?? 200) || 200)));
  const seed = Math.round(Number(params.seed ?? 123) || 123);
  const colsCount = Math.max(1, Math.min(10, Math.round(Number(params.cols ?? 1) || 1)));
  const p1Default = spec.params[0]?.defaultValue ?? 0;
  const p2Default = spec.params[1]?.defaultValue ?? 1;
  const rawP1 = Number(params.param1);
  const rawP2 = Number(params.param2);
  const p1 = Number.isFinite(rawP1) ? rawP1 : p1Default;
  const p2 = Number.isFinite(rawP2) ? rawP2 : p2Default;

  if (spec.id === 'uniform' && p2 <= p1) {
    throw new Error('En la distribución Uniforme, el máximo (b) debe ser mayor que el mínimo (a).');
  }
  if ((spec.id === 'normal' || spec.id === 'lognormal') && p2 <= 0) {
    throw new Error('La desviación estándar (σ) debe ser mayor que cero.');
  }
  if ((spec.id === 'exponential' || spec.id === 'poisson') && p1 <= 0) {
    throw new Error('El parámetro λ debe ser mayor que cero.');
  }
  if (spec.id === 'binomial' && (p2 < 0 || p2 > 1)) {
    throw new Error('La probabilidad p debe estar entre 0 y 1.');
  }
  if (spec.id === 'bernoulli' && (p1 < 0 || p1 > 1)) {
    throw new Error('La probabilidad p debe estar entre 0 y 1.');
  }

  const colNames = getRandomColumnNames({ ...params, cols: colsCount });
  const rng = createRng(seed);
  const isDiscrete = spec.id === 'binomial' || spec.id === 'poisson' || spec.id === 'bernoulli';

  const rows: DataRow[] = [];
  for (let i = 0; i < n; i++) {
    const row: DataRow = { obs: i + 1 };
    for (const col of colNames) {
      const val = sampleOne(spec.id, rng, p1, p2);
      row[col] = isDiscrete ? Math.round(val) : Number(val.toFixed(4));
    }
    rows.push(row);
  }

  const paramText =
    spec.params.length === 2
      ? `(${p1}, ${p2})`
      : `(${p1})`;

  return {
    name: `${spec.label} · n=${n}`,
    source: `Números aleatorios · ${spec.id}${paramText} · semilla=${seed}`,
    columns: ['obs', ...colNames],
    numericColumns: ['obs', ...colNames],
    rows,
    meta: {
      distribution: spec.id,
      n,
      cols: colsCount,
      seed,
      param1: p1,
      param2: p2,
    },
  };
}
