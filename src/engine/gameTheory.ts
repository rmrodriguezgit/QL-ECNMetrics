export type GameTheoryModelId =
  | 'nash_2x2'
  | 'cournot'
  | 'stackelberg'
  | 'bertrand'
  | 'zero_sum'
  | 'repeated_pd'
  | 'auction'
  | 'replicator'
  | 'shapley';

export interface GameTheoryModelMeta {
  id: GameTheoryModelId;
  name: string;
  shortName: string;
  family: string;
  formula: string;
  summary: string;
}

export const GAME_THEORY_MODELS: GameTheoryModelMeta[] = [
  {
    id: 'nash_2x2',
    name: 'Equilibrio de Nash (Matriz 2×2)',
    shortName: 'Nash 2×2',
    family: 'No cooperativo · Estático',
    formula: 'uᵢ(sᵢ*, s₋ᵢ*) ≥ uᵢ(sᵢ, s₋ᵢ*)  ∀sᵢ',
    summary: 'Halla estrategias dominadas, equilibrios de Nash en puras y mixtas, óptimo de Pareto y valores maximin.',
  },
  {
    id: 'cournot',
    name: 'Duopolio de Cournot (Cantidades)',
    shortName: 'Cournot',
    family: 'Oligopolio · Simultáneo',
    formula: 'max_{qᵢ} (a − b(q₁ + q₂) − cᵢ)·qᵢ',
    summary: 'Funciones de mejor respuesta en cantidades, equilibrio de Nash, bienestar y contraste vs competencia y cártel.',
  },
  {
    id: 'stackelberg',
    name: 'Liderazgo de Stackelberg (Secuencial)',
    shortName: 'Stackelberg',
    family: 'Oligopolio · Dinámico',
    formula: 'max_{q₁} π₁(q₁, R₂(q₁))',
    summary: 'Inducción hacia atrás (SPNE) con ventaja del primer jugador, curvas de isobeneficio y contraste vs Cournot.',
  },
  {
    id: 'bertrand',
    name: 'Duopolio de Bertrand (Precios)',
    shortName: 'Bertrand',
    family: 'Oligopolio · Precios',
    formula: 'max_{pᵢ} (pᵢ − cᵢ)·qᵢ(p₁, p₂)',
    summary: 'Paradoja de Bertrand (bienes homogéneos) o competencia en precios con diferenciación de producto e índice de Lerner.',
  },
  {
    id: 'zero_sum',
    name: 'Suma Cero y Minimax (2×2 / 3×3)',
    shortName: 'Minimax',
    family: 'Conflicto puro · von Neumann',
    formula: 'max_p min_q p′Aq = min_q max_p p′Aq = v*',
    summary: 'Evalúa puntos de silla, cotas maximin/minimax, valor del juego y estrategias mixtas óptimas.',
  },
  {
    id: 'repeated_pd',
    name: 'Dilema del Prisionero Repetido',
    shortName: 'Repetido',
    family: 'Dinámico · Teorema Folk',
    formula: 'V = Σ δᵗ · uₜ(s₁, s₂),   δ ≥ (T−R)/(T−P)',
    summary: 'Evalúa sostenibilidad de la cooperación según el factor de descuento δ y simula estrategias (TFT, Grim, Pavlov).',
  },
  {
    id: 'auction',
    name: 'Subastas y Equivalencia de Ingresos',
    shortName: 'Subastas',
    family: 'Información incompleta · BNE',
    formula: 'b₁*(v) = v_min + ((n−1)/n)·(v − v_min)',
    summary: 'Equilibrio bayesiano de Nash para primer precio y Vickrey (2º precio), verificando ingreso esperado idéntico.',
  },
  {
    id: 'replicator',
    name: 'Dinámica de Replicador (ESS)',
    shortName: 'Replicador',
    family: 'Evolutivo · Maynard Smith',
    formula: 'ẋ = x(1 − x)[(Ax)₁ − (Ax)₂]',
    summary: 'Trayectorias temporales, puntos de reposo, cuencas de atracción y estabilidad evolutiva (EEE / ESS).',
  },
  {
    id: 'shapley',
    name: 'Valor de Shapley y Núcleo (3 jugadores)',
    shortName: 'Shapley',
    family: 'Cooperativo · Coaliciones',
    formula: 'φᵢ = Σ [|S|!(n−|S|−1)!/n!]·[v(S∪{i})−v(S)]',
    summary: 'Reparto justo por contribución marginal promedio, prueba de superaditividad y pertenencia al Núcleo (Core).',
  },
];

export interface Nash2x2Preset {
  id: string;
  label: string;
  r1: string;
  r2: string;
  c1: string;
  c2: string;
  u1: [[number, number], [number, number]];
  u2: [[number, number], [number, number]];
}

export const NASH_2X2_PRESETS: Nash2x2Preset[] = [
  {
    id: 'prisoner',
    label: 'Dilema del Prisionero',
    r1: 'Cooperar',
    r2: 'Delatar',
    c1: 'Cooperar',
    c2: 'Delatar',
    u1: [[3, 0], [5, 1]],
    u2: [[3, 5], [0, 1]],
  },
  {
    id: 'battle',
    label: 'Batalla de los Sexos',
    r1: 'Ópera',
    r2: 'Fútbol',
    c1: 'Ópera',
    c2: 'Fútbol',
    u1: [[2, 0], [0, 1]],
    u2: [[1, 0], [0, 2]],
  },
  {
    id: 'hawk_dove',
    label: 'Halcón–Paloma (Gallina)',
    r1: 'Paloma',
    r2: 'Halcón',
    c1: 'Paloma',
    c2: 'Halcón',
    u1: [[3, 1], [5, 0]],
    u2: [[3, 5], [1, 0]],
  },
  {
    id: 'stag_hunt',
    label: 'Caza del Ciervo (Stag Hunt)',
    r1: 'Ciervo',
    r2: 'Liebre',
    c1: 'Ciervo',
    c2: 'Liebre',
    u1: [[4, 0], [3, 2]],
    u2: [[4, 3], [0, 2]],
  },
  {
    id: 'matching_pennies',
    label: 'Pares o Nones (Suma cero)',
    r1: 'Cara',
    r2: 'Cruz',
    c1: 'Cara',
    c2: 'Cruz',
    u1: [[1, -1], [-1, 1]],
    u2: [[-1, 1], [1, -1]],
  },
  {
    id: 'custom',
    label: 'Personalizado',
    r1: 'Estrategia A1',
    r2: 'Estrategia A2',
    c1: 'Estrategia B1',
    c2: 'Estrategia B2',
    u1: [[3, 0], [5, 1]],
    u2: [[3, 5], [0, 1]],
  },
];

export interface ZeroSumPreset {
  id: string;
  label: string;
  size: 2 | 3;
  rows: string[];
  cols: string[];
  matrix: number[][];
}

export const ZERO_SUM_PRESETS: ZeroSumPreset[] = [
  {
    id: 'matching',
    label: 'Pares o Nones (2×2)',
    size: 2,
    rows: ['Cara', 'Cruz'],
    cols: ['Cara', 'Cruz'],
    matrix: [
      [1, -1],
      [-1, 1],
    ],
  },
  {
    id: 'penalty',
    label: 'Penal: Pateador vs Portero (2×2)',
    size: 2,
    rows: ['Izquierda', 'Derecha'],
    cols: ['Izquierda', 'Derecha'],
    matrix: [
      [58, 95],
      [93, 70],
    ],
  },
  {
    id: 'rps',
    label: 'Piedra, Papel o Tijera (3×3)',
    size: 3,
    rows: ['Piedra', 'Papel', 'Tijera'],
    cols: ['Piedra', 'Papel', 'Tijera'],
    matrix: [
      [0, -1, 1],
      [1, 0, -1],
      [-1, 1, 0],
    ],
  },
  {
    id: 'saddle',
    label: 'Juego con punto de silla (3×3)',
    size: 3,
    rows: ['A1', 'A2', 'A3'],
    cols: ['B1', 'B2', 'B3'],
    matrix: [
      [3, 1, 4],
      [5, 4, 6],
      [2, 0, 7],
    ],
  },
];

export interface ReplicatorPreset {
  id: string;
  label: string;
  s1: string;
  s2: string;
  a: number;
  b: number;
  c: number;
  d: number;
}

export const REPLICATOR_PRESETS: ReplicatorPreset[] = [
  { id: 'hawk_dove', label: 'Halcón–Paloma (ESS interior)', s1: 'Halcón', s2: 'Paloma', a: 0, b: 5, c: 1, d: 3 },
  { id: 'stag_hunt', label: 'Caza del Ciervo (biestable)', s1: 'Ciervo', s2: 'Liebre', a: 4, b: 0, c: 3, d: 2 },
  { id: 'pd', label: 'Dilema del Prisionero (dominada)', s1: 'Cooperar', s2: 'Delatar', a: 3, b: 0, c: 5, d: 1 },
  { id: 'coord', label: 'Coordinación tecnológica', s1: 'Estándar A', s2: 'Estándar B', a: 3, b: 0, c: 0, d: 2 },
];

// -------- Result Discriminated Union --------

export interface Nash2x2Result {
  model: 'nash_2x2';
  presetLabel: string;
  rLabels: [string, string];
  cLabels: [string, string];
  u1: [[number, number], [number, number]];
  u2: [[number, number], [number, number]];
  dominatedJ1: string[];
  dominatedJ2: string[];
  pureEquilibria: { i: number; j: number; label: string; u1: number; u2: number; isPareto: boolean }[];
  mixedEquilibrium: {
    exists: boolean;
    isDegenerate: boolean;
    p: number | null; // Prob J1 chooses r1
    q: number | null; // Prob J2 chooses c1
    eu1: number | null;
    eu2: number | null;
    note: string;
  };
  paretoOptimal: { i: number; j: number }[];
  maximinJ1: number;
  maximinJ2: number;
  interpretation: string;
  formulas: string[];
}

export interface OligopolyComparisonRow {
  regime: string;
  q1: number;
  q2: number;
  qTotal: number;
  price: number;
  pi1: number;
  pi2: number;
  consumerSurplus: number;
  totalWelfare: number;
}

export interface CournotResult {
  model: 'cournot';
  a: number;
  b: number;
  c1: number;
  c2: number;
  q1: number;
  q2: number;
  qTotal: number;
  price: number;
  pi1: number;
  pi2: number;
  consumerSurplus: number;
  dwl: number;
  lernerIndex: number;
  cornerCase: string | null;
  comparison: OligopolyComparisonRow[];
  interpretation: string;
  formulas: string[];
}

export interface StackelbergResult {
  model: 'stackelberg';
  a: number;
  b: number;
  c1: number;
  c2: number;
  q1: number; // leader
  q2: number; // follower
  qTotal: number;
  price: number;
  pi1: number;
  pi2: number;
  cournotQ1: number;
  cournotQ2: number;
  cournotPi1: number;
  cournotPi2: number;
  leaderAdvantage: number;
  followerDelta: number;
  consumerSurplus: number;
  dwl: number;
  cornerCase: string | null;
  comparison: OligopolyComparisonRow[];
  interpretation: string;
  formulas: string[];
}

export interface BertrandResult {
  model: 'bertrand';
  mode: 'homogeneous' | 'differentiated';
  a: number;
  b: number;
  d: number;
  c1: number;
  c2: number;
  p1: number;
  p2: number;
  q1: number;
  q2: number;
  pi1: number;
  pi2: number;
  lerner1: number;
  lerner2: number;
  monopolyP1: number | null;
  monopolyP2: number | null;
  monopolyPi1: number | null;
  monopolyPi2: number | null;
  interpretation: string;
  formulas: string[];
}

export interface ZeroSumResult {
  model: 'zero_sum';
  presetLabel: string;
  rows: string[];
  cols: string[];
  matrix: number[][];
  rowMins: number[];
  colMaxs: number[];
  maximin: number;
  minimax: number;
  saddlePoints: { i: number; j: number; value: number }[];
  pOpt: number[];
  qOpt: number[];
  value: number;
  dualityGap: number;
  method: string;
  convergence: { iter: number; low: number; high: number }[];
  interpretation: string;
  formulas: string[];
}

export interface RepeatedPDResult {
  model: 'repeated_pd';
  T: number;
  R: number;
  P: number;
  S: number;
  delta: number;
  rounds: number;
  strat1: string;
  strat2: string;
  strat1Label: string;
  strat2Label: string;
  deltaGrim: number;
  deltaTFT: number;
  coopSustainableGrim: boolean;
  coopSustainableTFT: boolean;
  history: { round: number; a1: 'C' | 'D'; a2: 'C' | 'D'; u1: number; u2: number; cum1: number; cum2: number; pv1: number; pv2: number }[];
  totalU1: number;
  totalU2: number;
  pvTotal1: number;
  pvTotal2: number;
  interpretation: string;
  formulas: string[];
}

export interface AuctionResult {
  model: 'auction';
  n: number;
  vMin: number;
  vMax: number;
  sampleVal: number;
  fpsbBidAtSample: number;
  spsbBidAtSample: number;
  bidShadingAmount: number;
  bidShadingPct: number;
  expectedMaxVal: number;
  expectedSecondVal: number;
  expectedRevenueFPSB: number;
  expectedRevenueSPSB: number;
  expectedWinnerSurplus: number;
  curve: { v: number; fpsb: number; spsb: number }[];
  interpretation: string;
  formulas: string[];
}

export interface ReplicatorRestPoint {
  x: number;
  label: string;
  derivative: number;
  stability: 'ESS (estable)' | 'Inestable' | 'Neutra';
}

export interface ReplicatorResult {
  model: 'replicator';
  presetLabel: string;
  s1: string;
  s2: string;
  a: number;
  b: number;
  c: number;
  d: number;
  x0: number;
  horizon: number;
  restPoints: ReplicatorRestPoint[];
  phasePoints: { x: number; dx: number }[];
  trajectory: { t: number; x: number }[];
  refTrajectories: { x0: number; points: { t: number; x: number }[] }[];
  finalX: number;
  interpretation: string;
  formulas: string[];
}

export interface ShapleyResult {
  model: 'shapley';
  players: [string, string, string];
  coalitions: Record<string, number>;
  shapleyValues: [number, number, number];
  shapleyShares: [number, number, number];
  grandValue: number;
  sumStandAlone: number;
  isSuperadditive: boolean;
  superadditiveViolations: string[];
  isInCore: boolean;
  coreChecks: { coalition: string; value: number; allocated: number; satisfied: boolean }[];
  marginals: { player: string; perm: string; marginal: number }[];
  interpretation: string;
  formulas: string[];
}

export type GameTheoryResult =
  | Nash2x2Result
  | CournotResult
  | StackelbergResult
  | BertrandResult
  | ZeroSumResult
  | RepeatedPDResult
  | AuctionResult
  | ReplicatorResult
  | ShapleyResult;

export interface GameTheoryParamsInput {
  model?: string;
  // Nash 2x2
  nash_preset?: string;
  r1_label?: string;
  r2_label?: string;
  c1_label?: string;
  c2_label?: string;
  u1_00?: number;
  u2_00?: number;
  u1_01?: number;
  u2_01?: number;
  u1_10?: number;
  u2_10?: number;
  u1_11?: number;
  u2_11?: number;
  // Oligopoly
  a?: number;
  b?: number;
  d?: number;
  c1?: number;
  c2?: number;
  bertrand_mode?: string;
  // Zero-sum
  zs_preset?: string;
  zs_matrix?: string;
  // Repeated PD
  pd_T?: number;
  pd_R?: number;
  pd_P?: number;
  pd_S?: number;
  pd_delta?: number;
  pd_rounds?: number;
  pd_strat1?: string;
  pd_strat2?: string;
  // Auction
  auc_n?: number;
  auc_vmin?: number;
  auc_vmax?: number;
  auc_val?: number;
  // Replicator
  rep_preset?: string;
  rep_s1?: string;
  rep_s2?: string;
  rep_a?: number;
  rep_b?: number;
  rep_c?: number;
  rep_d?: number;
  rep_x0?: number;
  rep_T?: number;
  // Shapley
  sh_p1?: string;
  sh_p2?: string;
  sh_p3?: string;
  sh_v1?: number;
  sh_v2?: number;
  sh_v3?: number;
  sh_v12?: number;
  sh_v13?: number;
  sh_v23?: number;
  sh_v123?: number;
}

const EPS = 1e-9;

function num(v: unknown, fallback: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—';
  const clean = Math.abs(v) < 1e-9 ? 0 : v;
  return Number(clean.toFixed(digits)).toString();
}

export function getGameTheoryModelMeta(id: string): GameTheoryModelMeta {
  return GAME_THEORY_MODELS.find((m) => m.id === id) ?? GAME_THEORY_MODELS[0];
}

// -------- 1. Nash 2x2 --------

function solveNash2x2(p: GameTheoryParamsInput): Nash2x2Result {
  const preset = NASH_2X2_PRESETS.find((x) => x.id === p.nash_preset) ?? NASH_2X2_PRESETS[0];
  const rLabels: [string, string] = [
    String(p.r1_label || preset.r1),
    String(p.r2_label || preset.r2),
  ];
  const cLabels: [string, string] = [
    String(p.c1_label || preset.c1),
    String(p.c2_label || preset.c2),
  ];
  const u1: [[number, number], [number, number]] = [
    [num(p.u1_00, preset.u1[0][0]), num(p.u1_01, preset.u1[0][1])],
    [num(p.u1_10, preset.u1[1][0]), num(p.u1_11, preset.u1[1][1])],
  ];
  const u2: [[number, number], [number, number]] = [
    [num(p.u2_00, preset.u2[0][0]), num(p.u2_01, preset.u2[0][1])],
    [num(p.u2_10, preset.u2[1][0]), num(p.u2_11, preset.u2[1][1])],
  ];

  // Dominated strategies
  const dominatedJ1: string[] = [];
  if (u1[0][0] < u1[1][0] - EPS && u1[0][1] < u1[1][1] - EPS) dominatedJ1.push(`${rLabels[0]} (estrictamente por ${rLabels[1]})`);
  else if (u1[1][0] < u1[0][0] - EPS && u1[1][1] < u1[0][1] - EPS) dominatedJ1.push(`${rLabels[1]} (estrictamente por ${rLabels[0]})`);
  else if (u1[0][0] <= u1[1][0] + EPS && u1[0][1] <= u1[1][1] + EPS && (u1[0][0] < u1[1][0] - EPS || u1[0][1] < u1[1][1] - EPS)) dominatedJ1.push(`${rLabels[0]} (débilmente por ${rLabels[1]})`);
  else if (u1[1][0] <= u1[0][0] + EPS && u1[1][1] <= u1[0][1] + EPS && (u1[1][0] < u1[0][0] - EPS || u1[1][1] < u1[0][1] - EPS)) dominatedJ1.push(`${rLabels[1]} (débilmente por ${rLabels[0]})`);

  const dominatedJ2: string[] = [];
  if (u2[0][0] < u2[0][1] - EPS && u2[1][0] < u2[1][1] - EPS) dominatedJ2.push(`${cLabels[0]} (estrictamente por ${cLabels[1]})`);
  else if (u2[0][1] < u2[0][0] - EPS && u2[1][1] < u2[1][0] - EPS) dominatedJ2.push(`${cLabels[1]} (estrictamente por ${cLabels[0]})`);
  else if (u2[0][0] <= u2[0][1] + EPS && u2[1][0] <= u2[1][1] + EPS && (u2[0][0] < u2[0][1] - EPS || u2[1][0] < u2[1][1] - EPS)) dominatedJ2.push(`${cLabels[0]} (débilmente por ${cLabels[1]})`);
  else if (u2[0][1] <= u2[0][0] + EPS && u2[1][1] <= u2[1][0] + EPS && (u2[0][1] < u2[0][0] - EPS || u2[1][1] < u2[1][0] - EPS)) dominatedJ2.push(`${cLabels[1]} (débilmente por ${cLabels[0]})`);

  // Pareto optimal cells
  const paretoOptimal: { i: number; j: number }[] = [];
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 2; j++) {
      let dominated = false;
      for (let i2 = 0; i2 < 2; i2++) {
        for (let j2 = 0; j2 < 2; j2++) {
          if (
            u1[i2][j2] >= u1[i][j] - EPS &&
            u2[i2][j2] >= u2[i][j] - EPS &&
            (u1[i2][j2] > u1[i][j] + EPS || u2[i2][j2] > u2[i][j] + EPS)
          ) {
            dominated = true;
          }
        }
      }
      if (!dominated) paretoOptimal.push({ i, j });
    }
  }

  // Pure Nash equilibria
  const pureEquilibria: Nash2x2Result['pureEquilibria'] = [];
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 2; j++) {
      const br1 = u1[i][j] >= u1[1 - i][j] - EPS;
      const br2 = u2[i][j] >= u2[i][1 - j] - EPS;
      if (br1 && br2) {
        pureEquilibria.push({
          i,
          j,
          label: `(${rLabels[i]}, ${cLabels[j]})`,
          u1: u1[i][j],
          u2: u2[i][j],
          isPareto: paretoOptimal.some((po) => po.i === i && po.j === j),
        });
      }
    }
  }

  // Mixed Nash equilibrium: indifference conditions
  // J1 indifferent => q*u1_00 + (1-q)*u1_01 = q*u1_10 + (1-q)*u1_11
  const denQ = u1[0][0] - u1[0][1] - u1[1][0] + u1[1][1];
  const numQ = u1[1][1] - u1[0][1];
  // J2 indifferent => p*u2_00 + (1-p)*u2_10 = p*u2_01 + (1-p)*u2_11
  const denP = u2[0][0] - u2[1][0] - u2[0][1] + u2[1][1];
  const numP = u2[1][1] - u2[1][0];

  let mixedEquilibrium: Nash2x2Result['mixedEquilibrium'];
  if (Math.abs(denQ) > EPS && Math.abs(denP) > EPS) {
    const q = numQ / denQ;
    const pProb = numP / denP;
    if (pProb > EPS && pProb < 1 - EPS && q > EPS && q < 1 - EPS) {
      const eu1 = q * u1[0][0] + (1 - q) * u1[0][1];
      const eu2 = pProb * u2[0][0] + (1 - pProb) * u2[1][0];
      mixedEquilibrium = {
        exists: true,
        isDegenerate: false,
        p: pProb,
        q,
        eu1,
        eu2,
        note: `J1 juega ${rLabels[0]} con prob. ${(pProb * 100).toFixed(1)}% y J2 juega ${cLabels[0]} con prob. ${(q * 100).toFixed(1)}%.`,
      };
    } else {
      mixedEquilibrium = {
        exists: false,
        isDegenerate: false,
        p: null,
        q: null,
        eu1: null,
        eu2: null,
        note: 'No existe equilibrio estrictamente mixto en (0, 1)²: las indiferencias caen fuera del intervalo de probabilidad.',
      };
    }
  } else {
    mixedEquilibrium = {
      exists: false,
      isDegenerate: true,
      p: null,
      q: null,
      eu1: null,
      eu2: null,
      note: 'Caso degenerado o con estrategias dominantes: al menos una ecuación de indiferencia tiene denominador cero.',
    };
  }

  const maximinJ1 = Math.max(Math.min(u1[0][0], u1[0][1]), Math.min(u1[1][0], u1[1][1]));
  const maximinJ2 = Math.max(Math.min(u2[0][0], u2[1][0]), Math.min(u2[0][1], u2[1][1]));

  let interpretation = '';
  if (pureEquilibria.length === 1) {
    const eq = pureEquilibria[0];
    interpretation = `El juego tiene un único equilibrio de Nash en estrategias puras en ${eq.label} con pagos (${fmt(eq.u1)}, ${fmt(eq.u2)}). `;
    interpretation += eq.isPareto
      ? 'Este resultado es además óptimo de Pareto.'
      : 'Sin embargo, no es óptimo de Pareto: existe otro perfil donde al menos un jugador mejora sin perjudicar al otro (dilema de incentivos).';
  } else if (pureEquilibria.length > 1) {
    interpretation = `El juego presenta ${pureEquilibria.length} equilibrios de Nash en estrategias puras (${pureEquilibria.map((e) => e.label).join(' y ')})`;
    if (mixedEquilibrium.exists) {
      interpretation += ` más un equilibrio mixto interior (p* = ${fmt(mixedEquilibrium.p!, 3)}, q* = ${fmt(mixedEquilibrium.q!, 3)}). Es un problema clásico de coordinación o conflicto de reparto.`;
    } else {
      interpretation += '.';
    }
  } else if (mixedEquilibrium.exists) {
    interpretation = `No existen equilibrios en estrategias puras. El único equilibrio de Nash es en estrategias mixtas: p* = ${fmt(mixedEquilibrium.p!, 3)} (${rLabels[0]}), q* = ${fmt(mixedEquilibrium.q!, 3)} (${cLabels[0]}), con pagos esperados (${fmt(mixedEquilibrium.eu1!, 3)}, ${fmt(mixedEquilibrium.eu2!, 3)}).`;
  } else {
    interpretation = 'Revisa la matriz de pagos: existe indiferencia degenerada entre estrategias.';
  }

  return {
    model: 'nash_2x2',
    presetLabel: preset.label,
    rLabels,
    cLabels,
    u1,
    u2,
    dominatedJ1,
    dominatedJ2,
    pureEquilibria,
    mixedEquilibrium,
    paretoOptimal,
    maximinJ1,
    maximinJ2,
    interpretation,
    formulas: [
      'Condición de mejor respuesta: sᵢ* ∈ argmax_{sᵢ} uᵢ(sᵢ, s₋ᵢ*)',
      'Indiferencia J1: q·u₁(0,0) + (1−q)·u₁(0,1) = q·u₁(1,0) + (1−q)·u₁(1,1)',
      'Indiferencia J2: p·u₂(0,0) + (1−p)·u₂(1,0) = p·u₂(0,1) + (1−p)·u₂(1,1)',
    ],
  };
}

// -------- 2. Cournot Duopoly --------

function computeCournotCore(a: number, b: number, c1: number, c2: number) {
  let q1 = (a - 2 * c1 + c2) / (3 * b);
  let q2 = (a - 2 * c2 + c1) / (3 * b);
  let cornerCase: string | null = null;
  if (q1 <= 0 && q2 <= 0) {
    q1 = 0;
    q2 = 0;
    cornerCase = 'Ninguna empresa produce: los costos marginales superan la disposición máxima a pagar (a).';
  } else if (q1 < 0) {
    q1 = 0;
    q2 = Math.max(0, (a - c2) / (2 * b));
    cornerCase = 'Solución de esquina: la Empresa 1 queda fuera del mercado y la Empresa 2 opera como monopolista.';
  } else if (q2 < 0) {
    q2 = 0;
    q1 = Math.max(0, (a - c1) / (2 * b));
    cornerCase = 'Solución de esquina: la Empresa 2 queda fuera del mercado y la Empresa 1 opera como monopolista.';
  }
  const qTotal = q1 + q2;
  const price = Math.max(0, a - b * qTotal);
  const pi1 = (price - c1) * q1;
  const pi2 = (price - c2) * q2;
  const cs = 0.5 * b * qTotal * qTotal;
  return { q1, q2, qTotal, price, pi1, pi2, cs, cornerCase };
}

function buildOligopolyComparison(
  a: number,
  b: number,
  c1: number,
  c2: number,
  activeRegime: OligopolyComparisonRow
): { rows: OligopolyComparisonRow[]; dwl: number } {
  const cMin = Math.min(c1, c2);
  const qComp = Math.max(0, (a - cMin) / b);
  const pComp = cMin;
  const csComp = 0.5 * b * qComp * qComp;
  const compRow: OligopolyComparisonRow = {
    regime: 'Competencia perfecta',
    q1: c1 <= c2 ? qComp : 0,
    q2: c2 < c1 ? qComp : 0,
    qTotal: qComp,
    price: pComp,
    pi1: 0,
    pi2: 0,
    consumerSurplus: csComp,
    totalWelfare: csComp,
  };

  // Cartel (efficient allocation to lowest cost firm)
  const qCartel = Math.max(0, (a - cMin) / (2 * b));
  const pCartel = a - b * qCartel;
  const piCartel = (pCartel - cMin) * qCartel;
  const csCartel = 0.5 * b * qCartel * qCartel;
  const cartelRow: OligopolyComparisonRow = {
    regime: 'Cártel / Monopolio',
    q1: Math.abs(c1 - c2) < EPS ? qCartel / 2 : c1 < c2 ? qCartel : 0,
    q2: Math.abs(c1 - c2) < EPS ? qCartel / 2 : c2 < c1 ? qCartel : 0,
    qTotal: qCartel,
    price: pCartel,
    pi1: Math.abs(c1 - c2) < EPS ? piCartel / 2 : c1 < c2 ? piCartel : 0,
    pi2: Math.abs(c1 - c2) < EPS ? piCartel / 2 : c2 < c1 ? piCartel : 0,
    consumerSurplus: csCartel,
    totalWelfare: csCartel + piCartel,
  };

  const dwl = Math.max(0, compRow.totalWelfare - activeRegime.totalWelfare);
  return { rows: [compRow, activeRegime, cartelRow], dwl };
}

function solveCournot(p: GameTheoryParamsInput): CournotResult {
  const a = Math.max(1, num(p.a, 100));
  const b = Math.max(0.05, num(p.b, 1));
  const c1 = Math.max(0, num(p.c1, 10));
  const c2 = Math.max(0, num(p.c2, 10));

  const core = computeCournotCore(a, b, c1, c2);
  const w = core.cs + core.pi1 + core.pi2;
  const row: OligopolyComparisonRow = {
    regime: 'Cournot (Nash)',
    q1: core.q1,
    q2: core.q2,
    qTotal: core.qTotal,
    price: core.price,
    pi1: core.pi1,
    pi2: core.pi2,
    consumerSurplus: core.cs,
    totalWelfare: w,
  };
  const { rows, dwl } = buildOligopolyComparison(a, b, c1, c2, row);
  const avgCost = core.qTotal > EPS ? (c1 * core.q1 + c2 * core.q2) / core.qTotal : c1;
  const lernerIndex = core.price > EPS ? (core.price - avgCost) / core.price : 0;

  return {
    model: 'cournot',
    a,
    b,
    c1,
    c2,
    q1: core.q1,
    q2: core.q2,
    qTotal: core.qTotal,
    price: core.price,
    pi1: core.pi1,
    pi2: core.pi2,
    consumerSurplus: core.cs,
    dwl,
    lernerIndex,
    cornerCase: core.cornerCase,
    comparison: rows,
    interpretation: core.cornerCase
      ? `${core.cornerCase} Precio resultante P* = ${fmt(core.price, 2)}.`
      : `En equilibrio de Cournot, las empresas producen q₁* = ${fmt(core.q1, 2)} y q₂* = ${fmt(core.q2, 2)} (Q* = ${fmt(core.qTotal, 2)}) al precio P* = ${fmt(core.price, 2)}. Obtienen beneficios π₁* = ${fmt(core.pi1, 2)} y π₂* = ${fmt(core.pi2, 2)}, con un excedente del consumidor de ${fmt(core.cs, 2)} y pérdida irrecuperable de ${fmt(dwl, 2)}.`,
    formulas: [
      `Demanda inversa: P(Q) = ${fmt(a, 2)} − ${fmt(b, 2)}·(q₁ + q₂)`,
      'R₁(q₂) = (a − c₁ − b·q₂) / (2b)   ;   R₂(q₁) = (a − c₂ − b·q₁) / (2b)',
      'q₁* = (a − 2c₁ + c₂) / (3b)   ;   q₂* = (a − 2c₂ + c₁) / (3b)',
    ],
  };
}

// -------- 3. Stackelberg --------

function solveStackelberg(p: GameTheoryParamsInput): StackelbergResult {
  const a = Math.max(1, num(p.a, 100));
  const b = Math.max(0.05, num(p.b, 1));
  const c1 = Math.max(0, num(p.c1, 10));
  const c2 = Math.max(0, num(p.c2, 10));

  const cournot = computeCournotCore(a, b, c1, c2);
  let q1 = (a - 2 * c1 + c2) / (2 * b);
  let q2 = (a - c2 - b * q1) / (2 * b);
  let cornerCase: string | null = null;

  if (q1 < 0) {
    q1 = 0;
    q2 = Math.max(0, (a - c2) / (2 * b));
    cornerCase = 'La empresa líder tiene costo demasiado alto y produce 0; la seguidora monopoliza el mercado.';
  } else if (q2 < 0) {
    // Limit pricing / predation output just enough to keep follower out
    const qDeter = Math.max(0, (a - c2) / b);
    const qMono1 = Math.max(0, (a - c1) / (2 * b));
    q1 = Math.max(qMono1, qDeter);
    q2 = 0;
    cornerCase = 'Disuasión de entrada: el líder produce lo suficiente para expulsar a la seguidora (q₂ˢ = 0).';
  }

  const qTotal = q1 + q2;
  const price = Math.max(0, a - b * qTotal);
  const pi1 = (price - c1) * q1;
  const pi2 = (price - c2) * q2;
  const cs = 0.5 * b * qTotal * qTotal;
  const row: OligopolyComparisonRow = {
    regime: 'Stackelberg (SPNE)',
    q1,
    q2,
    qTotal,
    price,
    pi1,
    pi2,
    consumerSurplus: cs,
    totalWelfare: cs + pi1 + pi2,
  };
  const { rows, dwl } = buildOligopolyComparison(a, b, c1, c2, row);
  // Insert Cournot row for direct comparison
  rows.splice(1, 0, {
    regime: 'Cournot (simultáneo)',
    q1: cournot.q1,
    q2: cournot.q2,
    qTotal: cournot.qTotal,
    price: cournot.price,
    pi1: cournot.pi1,
    pi2: cournot.pi2,
    consumerSurplus: cournot.cs,
    totalWelfare: cournot.cs + cournot.pi1 + cournot.pi2,
  });

  const leaderAdvantage = pi1 - cournot.pi1;
  const followerDelta = pi2 - cournot.pi2;

  return {
    model: 'stackelberg',
    a,
    b,
    c1,
    c2,
    q1,
    q2,
    qTotal,
    price,
    pi1,
    pi2,
    cournotQ1: cournot.q1,
    cournotQ2: cournot.q2,
    cournotPi1: cournot.pi1,
    cournotPi2: cournot.pi2,
    leaderAdvantage,
    followerDelta,
    consumerSurplus: cs,
    dwl,
    cornerCase,
    comparison: rows,
    interpretation: cornerCase
      ? `${cornerCase} Precio Pˢ = ${fmt(price, 2)} y beneficio líder π₁ˢ = ${fmt(pi1, 2)}.`
      : `Por inducción hacia atrás, el líder compromete q₁ˢ = ${fmt(q1, 2)} y la seguidora responde con q₂ˢ = ${fmt(q2, 2)}. El líder gana ${leaderAdvantage >= 0 ? '+' : ''}${fmt(leaderAdvantage, 2)} sobre Cournot (ventaja del primer jugador), mientras la seguidora varía ${fmt(followerDelta, 2)}. El precio baja a ${fmt(price, 2)} frente a ${fmt(cournot.price, 2)} en Cournot.`,
    formulas: [
      'Etapa 2 (Seguidora): R₂(q₁) = (a − c₂ − b·q₁) / (2b)',
      'Etapa 1 (Líder): q₁ˢ = (a − 2c₁ + c₂) / (2b)   (compromiso creíble)',
      'q₂ˢ = (a − c₂ − b·q₁ˢ) / (2b)   ;   Pˢ = a − b(q₁ˢ + q₂ˢ)',
    ],
  };
}

// -------- 4. Bertrand --------

function solveBertrand(p: GameTheoryParamsInput): BertrandResult {
  const mode = p.bertrand_mode === 'differentiated' ? 'differentiated' : 'homogeneous';
  const a = Math.max(1, num(p.a, 100));
  const b = Math.max(0.1, num(p.b, 2));
  const dRaw = Math.max(0.05, num(p.d, 1));
  const d = Math.min(dRaw, b * 0.92); // stability requires d < b
  const c1 = Math.max(0, num(p.c1, 10));
  const c2 = Math.max(0, num(p.c2, 10));

  if (mode === 'homogeneous') {
    const lowC = Math.min(c1, c2);
    const highC = Math.max(c1, c2);
    const p1 = highC;
    const p2 = highC;
    let q1 = 0;
    let q2 = 0;
    const qTotal = Math.max(0, (a - lowC) / b);
    if (Math.abs(c1 - c2) < EPS) {
      q1 = qTotal / 2;
      q2 = qTotal / 2;
    } else if (c1 < c2) {
      q1 = Math.max(0, (a - highC) / b);
      q2 = 0;
    } else {
      q1 = 0;
      q2 = Math.max(0, (a - highC) / b);
    }
    const pi1 = (p1 - c1) * q1;
    const pi2 = (p2 - c2) * q2;
    const lerner1 = p1 > EPS ? (p1 - c1) / p1 : 0;
    const lerner2 = p2 > EPS ? (p2 - c2) / p2 : 0;

    return {
      model: 'bertrand',
      mode,
      a,
      b,
      d,
      c1,
      c2,
      p1,
      p2,
      q1,
      q2,
      pi1,
      pi2,
      lerner1,
      lerner2,
      monopolyP1: null,
      monopolyP2: null,
      monopolyPi1: null,
      monopolyPi2: null,
      interpretation:
        Math.abs(c1 - c2) < EPS
          ? `Paradoja de Bertrand: con bienes homogéneos y costos simétricos (c = ${fmt(c1, 2)}), dos empresas bastan para llevar el precio al costo marginal P* = ${fmt(p1, 2)} y beneficios económicos nulos (π₁* = π₂* = 0).`
          : `Con asimetría de costos, la empresa más eficiente fija el precio límite p* ≈ ${fmt(highC, 2)} (costo del rival), captura toda la demanda (Q = ${fmt(q1 + q2, 2)}) y obtiene beneficio π* = ${fmt(Math.max(pi1, pi2), 2)}.`,
      formulas: [
        'qᵢ(pᵢ, pⱼ) = D(pᵢ) si pᵢ < pⱼ;  D(p)/2 si pᵢ = pⱼ;  0 si pᵢ > pⱼ',
        'Equilibrio simétrico: p₁* = p₂* = c   (beneficio nulo)',
        'Equilibrio asimétrico: p* = max(c₁, c₂) − ε',
      ],
    };
  }

  // Differentiated Bertrand: q_i = a - b*p_i + d*p_j
  // FOC: a - 2b*p_i + d*p_j + b*c_i = 0 => R_i(p_j) = (a + b*c_i + d*p_j)/(2b)
  const denom = 4 * b * b - d * d;
  const p1 = (2 * b * (a + b * c1) + d * (a + b * c2)) / denom;
  const p2 = (2 * b * (a + b * c2) + d * (a + b * c1)) / denom;
  const q1 = Math.max(0, a - b * p1 + d * p2);
  const q2 = Math.max(0, a - b * p2 + d * p1);
  const pi1 = (p1 - c1) * q1;
  const pi2 = (p2 - c2) * q2;
  const lerner1 = p1 > EPS ? (p1 - c1) / p1 : 0;
  const lerner2 = p2 > EPS ? (p2 - c2) / p2 : 0;

  // Joint monopoly (differentiated)
  const mDen = 2 * (b * b - d * d);
  const monoP1 = (a * (b + d) + b * (b * c1 - d * c2) + d * (b * c2 - d * c1)) / mDen;
  const monoP2 = (a * (b + d) + b * (b * c2 - d * c1) + d * (b * c1 - d * c2)) / mDen;
  const monoQ1 = Math.max(0, a - b * monoP1 + d * monoP2);
  const monoQ2 = Math.max(0, a - b * monoP2 + d * monoP1);
  const monoPi1 = (monoP1 - c1) * monoQ1;
  const monoPi2 = (monoP2 - c2) * monoQ2;

  return {
    model: 'bertrand',
    mode,
    a,
    b,
    d,
    c1,
    c2,
    p1,
    p2,
    q1,
    q2,
    pi1,
    pi2,
    lerner1,
    lerner2,
    monopolyP1: monoP1,
    monopolyP2: monoP2,
    monopolyPi1: monoPi1,
    monopolyPi2: monoPi2,
    interpretation: `Con productos diferenciados (sustituibilidad d/b = ${fmt(d / b, 2)}), la paradoja desaparece: el equilibrio de Nash fija p₁* = ${fmt(p1, 2)} y p₂* = ${fmt(p2, 2)}, con márgenes de Lerner L₁ = ${(lerner1 * 100).toFixed(1)}% y L₂ = ${(lerner2 * 100).toFixed(1)}% y beneficios π₁* = ${fmt(pi1, 2)}, π₂* = ${fmt(pi2, 2)}.`,
    formulas: [
      `Demanda diferenciada: qᵢ = ${fmt(a, 1)} − ${fmt(b, 2)}·pᵢ + ${fmt(d, 2)}·pⱼ`,
      'Rᵢ(pⱼ) = (a + b·cᵢ + d·pⱼ) / (2b)   (complementos estratégicos)',
      'Índice de Lerner: Lᵢ = (pᵢ* − cᵢ) / pᵢ*',
    ],
  };
}

// -------- 5. Zero-Sum / Minimax --------

function parseZeroSumMatrix(raw: string | undefined, fallback: number[][]): number[][] {
  if (!raw || !raw.trim()) return fallback;
  const rows = raw
    .trim()
    .split(/\r?\n|;/)
    .map((line) =>
      line
        .trim()
        .split(/[,\s\t]+/)
        .filter(Boolean)
        .map(Number)
    )
    .filter((r) => r.length >= 2 && r.every(Number.isFinite));
  if (rows.length < 2) return fallback;
  const size = Math.min(3, rows.length, Math.min(...rows.map((r) => r.length)));
  if (size < 2) return fallback;
  return rows.slice(0, size).map((r) => r.slice(0, size));
}

function solveZeroSum(p: GameTheoryParamsInput): ZeroSumResult {
  const preset = ZERO_SUM_PRESETS.find((x) => x.id === p.zs_preset) ?? ZERO_SUM_PRESETS[0];
  const matrix = p.zs_preset === 'custom' ? parseZeroSumMatrix(p.zs_matrix, preset.matrix) : preset.matrix;
  const m = matrix.length;
  const n = matrix[0].length;
  const rows = m === preset.rows.length ? preset.rows : Array.from({ length: m }, (_, i) => `F${i + 1}`);
  const cols = n === preset.cols.length ? preset.cols : Array.from({ length: n }, (_, j) => `C${j + 1}`);

  const rowMins = matrix.map((r) => Math.min(...r));
  const colMaxs = Array.from({ length: n }, (_, j) => Math.max(...matrix.map((r) => r[j])));
  const maximin = Math.max(...rowMins);
  const minimax = Math.min(...colMaxs);

  const saddlePoints: { i: number; j: number; value: number }[] = [];
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      if (Math.abs(matrix[i][j] - rowMins[i]) < EPS && Math.abs(matrix[i][j] - colMaxs[j]) < EPS) {
        saddlePoints.push({ i, j, value: matrix[i][j] });
      }
    }
  }

  let pOpt = Array(m).fill(0);
  let qOpt = Array(n).fill(0);
  let value = maximin;
  let dualityGap = minimax - maximin;
  let method = 'Punto de silla exacto';
  const convergence: { iter: number; low: number; high: number }[] = [];

  if (saddlePoints.length > 0) {
    const sp = saddlePoints[0];
    pOpt[sp.i] = 1;
    qOpt[sp.j] = 1;
    value = sp.value;
    dualityGap = 0;
  } else if (m === 2 && n === 2) {
    const [[a, b], [c, d]] = matrix;
    const denom = a - b - c + d;
    if (Math.abs(denom) > EPS) {
      const p1 = (d - c) / denom;
      const q1 = (d - b) / denom;
      pOpt = [p1, 1 - p1];
      qOpt = [q1, 1 - q1];
      value = (a * d - b * c) / denom;
      dualityGap = 0;
      method = 'Fórmula analítica 2×2 (von Neumann)';
    }
  } else {
    // Hedge / Multiplicative Weights Update for 3x3 minimax (fast convergence)
    const iters = 1500;
    const range = Math.max(1e-6, Math.max(...matrix.flat()) - Math.min(...matrix.flat()));
    const eta = Math.sqrt((8 * Math.log(Math.max(m, n))) / iters) / range;
    let wp = Array(m).fill(1 / m);
    let wq = Array(n).fill(1 / n);
    const pSum = Array(m).fill(0);
    const qSum = Array(n).fill(0);

    for (let t = 1; t <= iters; t++) {
      // Payoffs against current mixed opponent
      const rPay = Array.from({ length: m }, (_, i) => matrix[i].reduce((s, val, j) => s + val * wq[j], 0));
      const cPay = Array.from({ length: n }, (_, j) => matrix.reduce((s, r, i) => s + r[j] * wp[i], 0));

      for (let i = 0; i < m; i++) pSum[i] += wp[i];
      for (let j = 0; j < n; j++) qSum[j] += wq[j];

      const wpNew = wp.map((w, i) => w * Math.exp(eta * rPay[i]));
      const sP = wpNew.reduce((a, b) => a + b, 0);
      wp = wpNew.map((w) => w / sP);

      const wqNew = wq.map((w, j) => w * Math.exp(-eta * cPay[j]));
      const sQ = wqNew.reduce((a, b) => a + b, 0);
      wq = wqNew.map((w) => w / sQ);

      if (t % 30 === 0 || t === 1 || t === iters) {
        const pAvg = pSum.map((v) => v / t);
        const qAvg = qSum.map((v) => v / t);
        const low = Math.min(...Array.from({ length: n }, (_, j) => matrix.reduce((s, r, i) => s + r[j] * pAvg[i], 0)));
        const high = Math.max(...Array.from({ length: m }, (_, i) => matrix[i].reduce((s, val, j) => s + val * qAvg[j], 0)));
        convergence.push({ iter: t, low, high });
      }
    }

    pOpt = pSum.map((v) => v / iters);
    qOpt = qSum.map((v) => v / iters);
    const lowFinal = Math.min(...Array.from({ length: n }, (_, j) => matrix.reduce((s, r, i) => s + r[j] * pOpt[i], 0)));
    const highFinal = Math.max(...Array.from({ length: m }, (_, i) => matrix[i].reduce((s, val, j) => s + val * qOpt[j], 0)));
    value = (lowFinal + highFinal) / 2;
    dualityGap = Math.max(0, highFinal - lowFinal);
    method = 'Pesos multiplicativos (1,500 iteraciones)';
  }

  const interpretation =
    saddlePoints.length > 0
      ? `Existe un punto de silla puro en (${rows[saddlePoints[0].i]}, ${cols[saddlePoints[0].j]}): maximin = minimax = v* = ${fmt(value, 3)}. Ningún jugador tiene incentivos para aleatorizar.`
      : `Sin punto de silla (maximin = ${fmt(maximin, 3)} < minimax = ${fmt(minimax, 3)}). Por el teorema Minimax de von Neumann, el valor del juego en estrategias mixtas es v* = ${fmt(value, 3)} (brecha de dualidad = ${fmt(dualityGap, 4)}).`;

  return {
    model: 'zero_sum',
    presetLabel: p.zs_preset === 'custom' ? 'Matriz personalizada' : preset.label,
    rows,
    cols,
    matrix,
    rowMins,
    colMaxs,
    maximin,
    minimax,
    saddlePoints,
    pOpt,
    qOpt,
    value,
    dualityGap,
    method,
    convergence,
    interpretation,
    formulas: [
      'Maximin (J1): v̲ = max_i min_j a_{ij}   ;   Minimax (J2): v‾ = min_j max_i a_{ij}',
      'Punto de silla si v̲ = v‾',
      'Teorema Minimax: max_p min_q p′Aq = min_q max_p p′Aq = v*',
    ],
  };
}

// -------- 6. Repeated Prisoner's Dilemma --------

const PD_STRAT_LABELS: Record<string, string> = {
  tft: 'Tit-for-Tat (Ojo por ojo)',
  grim: 'Grim Trigger (Castigo eterno)',
  allc: 'Siempre Cooperar (AllC)',
  alld: 'Siempre Delatar (AllD)',
  pavlov: 'Pavlov (Win-Stay, Lose-Shift)',
};

function choosePDAction(strat: string, round: number, ownPrev: 'C' | 'D' | null, oppPrev: 'C' | 'D' | null, everDefected: boolean): 'C' | 'D' {
  if (strat === 'allc') return 'C';
  if (strat === 'alld') return 'D';
  if (round === 1 || oppPrev === null || ownPrev === null) return 'C';
  if (strat === 'tft') return oppPrev;
  if (strat === 'grim') return everDefected ? 'D' : 'C';
  if (strat === 'pavlov') {
    // Win-Stay Lose-Shift: cooperate if both did the same
    return ownPrev === oppPrev ? 'C' : 'D';
  }
  return 'C';
}

function solveRepeatedPD(p: GameTheoryParamsInput): RepeatedPDResult {
  const T = num(p.pd_T, 5);
  const R = num(p.pd_R, 3);
  const P = num(p.pd_P, 1);
  const S = num(p.pd_S, 0);
  const delta = Math.max(0.05, Math.min(0.995, num(p.pd_delta, 0.85)));
  const rounds = Math.max(4, Math.min(40, Math.round(num(p.pd_rounds, 16))));
  const strat1 = PD_STRAT_LABELS[String(p.pd_strat1)] ? String(p.pd_strat1) : 'tft';
  const strat2 = PD_STRAT_LABELS[String(p.pd_strat2)] ? String(p.pd_strat2) : 'grim';

  const deltaGrim = Math.max(0, Math.min(1, (T - R) / Math.max(EPS, T - P)));
  const deltaTFT = Math.max(0, Math.min(1, (T - R) / Math.max(EPS, R - S)));
  const coopSustainableGrim = delta >= deltaGrim - EPS;
  const coopSustainableTFT = delta >= deltaTFT - EPS;

  const history: RepeatedPDResult['history'] = [];
  let prev1: 'C' | 'D' | null = null;
  let prev2: 'C' | 'D' | null = null;
  let opp1Defected = false;
  let opp2Defected = false;
  let cum1 = 0;
  let cum2 = 0;
  let pv1 = 0;
  let pv2 = 0;

  for (let t = 1; t <= rounds; t++) {
    const a1 = choosePDAction(strat1, t, prev1, prev2, opp2Defected);
    const a2 = choosePDAction(strat2, t, prev2, prev1, opp1Defected);
    if (a1 === 'D') opp1Defected = true;
    if (a2 === 'D') opp2Defected = true;
    const u1 = a1 === 'C' ? (a2 === 'C' ? R : S) : a2 === 'C' ? T : P;
    const u2 = a2 === 'C' ? (a1 === 'C' ? R : S) : a1 === 'C' ? T : P;
    cum1 += u1;
    cum2 += u2;
    const disc = Math.pow(delta, t - 1);
    pv1 += disc * u1;
    pv2 += disc * u2;
    history.push({ round: t, a1, a2, u1, u2, cum1, cum2, pv1, pv2 });
    prev1 = a1;
    prev2 = a2;
  }

  return {
    model: 'repeated_pd',
    T,
    R,
    P,
    S,
    delta,
    rounds,
    strat1,
    strat2,
    strat1Label: PD_STRAT_LABELS[strat1],
    strat2Label: PD_STRAT_LABELS[strat2],
    deltaGrim,
    deltaTFT,
    coopSustainableGrim,
    coopSustainableTFT,
    history,
    totalU1: cum1,
    totalU2: cum2,
    pvTotal1: pv1,
    pvTotal2: pv2,
    interpretation: coopSustainableGrim
      ? `Con δ = ${fmt(delta, 2)} ≥ δ_Grim = ${fmt(deltaGrim, 3)}, la cooperación mutua es sostenible como equilibrio perfecto en subjuegos (Teorema Folk). Tras ${rounds} rondas, ${PD_STRAT_LABELS[strat1]} acumula ${fmt(cum1, 1)} y ${PD_STRAT_LABELS[strat2]} acumula ${fmt(cum2, 1)}.`
      : `Con δ = ${fmt(delta, 2)} < δ_Grim = ${fmt(deltaGrim, 3)}, los jugadores son demasiado impacientes: la tentación T = ${fmt(T, 1)} supera el castigo futuro y la cooperación se rompe.`,
    formulas: [
      `Umbral Grim Trigger: δ ≥ (T − R)/(T − P) = ${fmt(deltaGrim, 3)}`,
      `Umbral Tit-for-Tat:   δ ≥ (T − R)/(R − S) = ${fmt(deltaTFT, 3)}`,
      `Valor presente: V = Σ δ^(t−1) · uₜ`,
    ],
  };
}

// -------- 7. Auctions & Revenue Equivalence --------

function solveAuction(p: GameTheoryParamsInput): AuctionResult {
  const n = Math.max(2, Math.min(20, Math.round(num(p.auc_n, 4))));
  const vMin = Math.max(0, num(p.auc_vmin, 0));
  const vMax = Math.max(vMin + 10, num(p.auc_vmax, 100));
  const range = vMax - vMin;
  const sampleVal = Math.max(vMin, Math.min(vMax, num(p.auc_val, vMin + 0.75 * range)));

  const fpsbBid = (v: number) => vMin + ((n - 1) / n) * (v - vMin);
  const spsbBid = (v: number) => v;

  const expectedMaxVal = vMin + (n / (n + 1)) * range;
  const expectedSecondVal = vMin + ((n - 1) / (n + 1)) * range;
  const expectedRevenueFPSB = fpsbBid(expectedMaxVal);
  const expectedRevenueSPSB = expectedSecondVal;
  const expectedWinnerSurplus = expectedMaxVal - expectedRevenueSPSB;

  const steps = 20;
  const curve = Array.from({ length: steps + 1 }, (_, i) => {
    const v = vMin + (i / steps) * range;
    return { v, fpsb: fpsbBid(v), spsb: spsbBid(v) };
  });

  const sampleBid = fpsbBid(sampleVal);
  const shade = sampleVal - sampleBid;
  const shadePct = sampleVal > vMin ? (shade / (sampleVal - vMin)) * 100 : 0;

  return {
    model: 'auction',
    n,
    vMin,
    vMax,
    sampleVal,
    fpsbBidAtSample: sampleBid,
    spsbBidAtSample: sampleVal,
    bidShadingAmount: shade,
    bidShadingPct: shadePct,
    expectedMaxVal,
    expectedSecondVal,
    expectedRevenueFPSB,
    expectedRevenueSPSB,
    expectedWinnerSurplus,
    curve,
    interpretation: `Con ${n} postores con valoraciones Uniforme[${fmt(vMin, 0)}, ${fmt(vMax, 0)}], en primer precio conviene descontar la puja (shading) en 1/n = ${(100 / n).toFixed(1)}%: para v = ${fmt(sampleVal, 1)} se puja ${fmt(sampleBid, 2)}. En Vickrey (2º precio), decir la verdad (b* = v) es estrategia dominante. Ambos formatos generan exactamente el mismo ingreso esperado E[R] = ${fmt(expectedRevenueSPSB, 2)} (Teorema de Equivalencia de Ingresos).`,
    formulas: [
      `Primer precio (BNE): b₁*(v) = v_min + ((n−1)/n)·(v − v_min)   (descuento 1/${n})`,
      'Segundo precio (Vickrey): b₂*(v) = v   (estrategia débilmente dominante)',
      `Ingreso esperado: E[R] = E[V_(2)] = v_min + ((n−1)/(n+1))·(v_max − v_min) = ${fmt(expectedRevenueSPSB, 2)}`,
    ],
  };
}

// -------- 8. Replicator Dynamics (ESS) --------

function solveReplicator(p: GameTheoryParamsInput): ReplicatorResult {
  const preset = REPLICATOR_PRESETS.find((x) => x.id === p.rep_preset) ?? REPLICATOR_PRESETS[0];
  const s1 = String(p.rep_s1 || preset.s1);
  const s2 = String(p.rep_s2 || preset.s2);
  const a = num(p.rep_a, preset.a);
  const b = num(p.rep_b, preset.b);
  const c = num(p.rep_c, preset.c);
  const d = num(p.rep_d, preset.d);
  const x0 = Math.max(0.02, Math.min(0.98, num(p.rep_x0, 0.25)));
  const horizon = Math.max(2, Math.min(20, num(p.rep_T, 8)));

  const dxFn = (x: number) => {
    const f1 = a * x + b * (1 - x);
    const f2 = c * x + d * (1 - x);
    return x * (1 - x) * (f1 - f2);
  };
  const dfFn = (x: number) => {
    // Numerical derivative for clear stability check
    const h = 1e-5;
    return (dxFn(Math.min(1, x + h)) - dxFn(Math.max(0, x - h))) / (Math.min(1, x + h) - Math.max(0, x - h));
  };

  const classify = (der: number): ReplicatorRestPoint['stability'] =>
    der < -1e-4 ? 'ESS (estable)' : der > 1e-4 ? 'Inestable' : 'Neutra';

  const restPoints: ReplicatorRestPoint[] = [
    { x: 0, label: `x* = 0 (100% ${s2})`, derivative: dfFn(0), stability: classify(dfFn(0)) },
    { x: 1, label: `x* = 1 (100% ${s1})`, derivative: dfFn(1), stability: classify(dfFn(1)) },
  ];

  const denom = a - c + (d - b);
  if (Math.abs(denom) > EPS) {
    const xStar = (d - b) / denom;
    if (xStar > EPS && xStar < 1 - EPS) {
      const der = dfFn(xStar);
      restPoints.splice(1, 0, {
        x: xStar,
        label: `x* = ${fmt(xStar, 3)} (mezcla polimórfica)`,
        derivative: der,
        stability: classify(der),
      });
    }
  }

  const integrateRK4 = (init: number) => {
    const steps = 100;
    const dt = horizon / steps;
    const pts: { t: number; x: number }[] = [{ t: 0, x: init }];
    let x = init;
    for (let i = 1; i <= steps; i++) {
      const k1 = dxFn(x);
      const k2 = dxFn(x + 0.5 * dt * k1);
      const k3 = dxFn(x + 0.5 * dt * k2);
      const k4 = dxFn(x + dt * k3);
      x = Math.max(0, Math.min(1, x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)));
      pts.push({ t: i * dt, x });
    }
    return pts;
  };

  const trajectory = integrateRK4(x0);
  const refTrajectories = [0.1, 0.35, 0.65, 0.9]
    .filter((r) => Math.abs(r - x0) > 0.08)
    .map((r) => ({ x0: r, points: integrateRK4(r) }));

  const phasePoints = Array.from({ length: 81 }, (_, i) => {
    const x = i / 80;
    return { x, dx: dxFn(x) };
  });

  const stable = restPoints.filter((r) => r.stability === 'ESS (estable)');
  const finalX = trajectory[trajectory.length - 1].x;

  return {
    model: 'replicator',
    presetLabel: preset.label,
    s1,
    s2,
    a,
    b,
    c,
    d,
    x0,
    horizon,
    restPoints,
    phasePoints,
    trajectory,
    refTrajectories,
    finalX,
    interpretation: `Partiendo de una proporción inicial x₀ = ${(x0 * 100).toFixed(1)}% de ${s1}, la población converge a x(${fmt(horizon, 0)}) = ${(finalX * 100).toFixed(1)}%. Puntos evolutivamente estables (ESS): ${stable.length ? stable.map((s) => s.label).join(' y ') : 'ninguno estricto'}.`,
    formulas: [
      'ẋ = x(1 − x)·[(a·x + b(1−x)) − (c·x + d(1−x))]',
      'Equilibrio interior: x* = (d − b) / ((a − c) + (d − b))',
      'Estabilidad asintótica (ESS) si dẋ/dx |_{x*} < 0',
    ],
  };
}

// -------- 9. Cooperative: Shapley Value & Core (3 Players) --------

function solveShapley(p: GameTheoryParamsInput): ShapleyResult {
  const players: [string, string, string] = [
    String(p.sh_p1 || 'Jugador 1'),
    String(p.sh_p2 || 'Jugador 2'),
    String(p.sh_p3 || 'Jugador 3'),
  ];
  const v: Record<string, number> = {
    '': 0,
    '1': num(p.sh_v1, 0),
    '2': num(p.sh_v2, 0),
    '3': num(p.sh_v3, 0),
    '12': num(p.sh_v12, 4),
    '13': num(p.sh_v13, 5),
    '23': num(p.sh_v23, 6),
    '123': num(p.sh_v123, 12),
  };

  const perms = [
    ['1', '2', '3'],
    ['1', '3', '2'],
    ['2', '1', '3'],
    ['2', '3', '1'],
    ['3', '1', '2'],
    ['3', '2', '1'],
  ];
  const key = (arr: string[]) => [...arr].sort().join('');
  const totals = [0, 0, 0];
  const marginals: ShapleyResult['marginals'] = [];

  for (const perm of perms) {
    const seen: string[] = [];
    for (const pl of perm) {
      const before = v[key(seen)];
      seen.push(pl);
      const after = v[key(seen)];
      const marg = after - before;
      const idx = Number(pl) - 1;
      totals[idx] += marg;
      marginals.push({
        player: players[idx],
        perm: perm.map((id) => players[Number(id) - 1]).join(' → '),
        marginal: marg,
      });
    }
  }

  const shapleyValues: [number, number, number] = [totals[0] / 6, totals[1] / 6, totals[2] / 6];
  const grand = v['123'];
  const shapleyShares: [number, number, number] =
    Math.abs(grand) > EPS
      ? [(shapleyValues[0] / grand) * 100, (shapleyValues[1] / grand) * 100, (shapleyValues[2] / grand) * 100]
      : [33.3, 33.3, 33.3];

  const violations: string[] = [];
  if (v['12'] < v['1'] + v['2'] - EPS) violations.push('v({1,2}) < v({1}) + v({2})');
  if (v['13'] < v['1'] + v['3'] - EPS) violations.push('v({1,3}) < v({1}) + v({3})');
  if (v['23'] < v['2'] + v['3'] - EPS) violations.push('v({2,3}) < v({2}) + v({3})');
  if (v['123'] < v['12'] + v['3'] - EPS) violations.push('v(N) < v({1,2}) + v({3})');
  if (v['123'] < v['13'] + v['2'] - EPS) violations.push('v(N) < v({1,3}) + v({2})');
  if (v['123'] < v['23'] + v['1'] - EPS) violations.push('v(N) < v({2,3}) + v({1})');

  const coreChecks = [
    { coalition: `{${players[0]}}`, value: v['1'], allocated: shapleyValues[0] },
    { coalition: `{${players[1]}}`, value: v['2'], allocated: shapleyValues[1] },
    { coalition: `{${players[2]}}`, value: v['3'], allocated: shapleyValues[2] },
    { coalition: `{${players[0]}, ${players[1]}}`, value: v['12'], allocated: shapleyValues[0] + shapleyValues[1] },
    { coalition: `{${players[0]}, ${players[2]}}`, value: v['13'], allocated: shapleyValues[0] + shapleyValues[2] },
    { coalition: `{${players[1]}, ${players[2]}}`, value: v['23'], allocated: shapleyValues[1] + shapleyValues[2] },
  ].map((c) => ({ ...c, satisfied: c.allocated >= c.value - EPS }));

  const isInCore = coreChecks.every((c) => c.satisfied);

  return {
    model: 'shapley',
    players,
    coalitions: v,
    shapleyValues,
    shapleyShares,
    grandValue: grand,
    sumStandAlone: v['1'] + v['2'] + v['3'],
    isSuperadditive: violations.length === 0,
    superadditiveViolations: violations,
    isInCore,
    coreChecks,
    marginals,
    interpretation: `La gran coalición genera v(N) = ${fmt(grand, 2)} (superaditivo: ${violations.length === 0 ? 'sí' : 'no'}). El reparto de Shapley asigna φ = (${shapleyValues.map((x) => fmt(x, 2)).join(', ')}), y ${isInCore ? 'pertenece al Núcleo (ninguna subcoalición tiene incentivos para separarse).' : 'NO pertenece al Núcleo: al menos una subcoalición obtiene más por su cuenta.'}`,
    formulas: [
      'φᵢ(v) = (1/n!) · Σ_{π} [v(Pᵢ(π) ∪ {i}) − v(Pᵢ(π))]',
      'Eficiencia: φ₁ + φ₂ + φ₃ = v(N)',
      'Núcleo (Core): Σ_{i∈S} φᵢ ≥ v(S)   ∀S ⊂ N',
    ],
  };
}

export function computeGameTheory(params: GameTheoryParamsInput): GameTheoryResult {
  const model = String(params.model || 'nash_2x2') as GameTheoryModelId;
  switch (model) {
    case 'cournot':
      return solveCournot(params);
    case 'stackelberg':
      return solveStackelberg(params);
    case 'bertrand':
      return solveBertrand(params);
    case 'zero_sum':
      return solveZeroSum(params);
    case 'repeated_pd':
      return solveRepeatedPD(params);
    case 'auction':
      return solveAuction(params);
    case 'replicator':
      return solveReplicator(params);
    case 'shapley':
      return solveShapley(params);
    case 'nash_2x2':
    default:
      return solveNash2x2(params);
  }
}
