import { NODE_CATALOG } from './catalog';
import {
  generateScenarioDataset,
  loadReferenceDataset,
  simulateIngresoConsumo,
  USA_MACRO_REFERENCE_ROWS,
} from './datasets';
import {
  computeACF,
  computeADF,
  computeARp,
  computeBoxplot,
  computeCorrelationOrCovariance,
  computeDiagnostics,
  computeHistogram,
  computeHuberIRLS,
  computeIV2SLS,
  computeKMeans,
  computeLogit,
  computeMeanCI,
  computeNormalityForVector,
  computeOLS,
  computePairedTest,
  computePCA,
  computeScatter,
  createRng,
  computeTimePlot,
  countMissing,
  describeDataset,
  getNumericValues,
  mean,
  parseCSV,
  std,
} from './stats';
import {
  computeEvaluatorNode,
  computeHiddenLayerNode,
  computeInputNode,
  computeMLClassicalNode,
  computeOptimizerNode,
  computeOutputNode,
  computeQLModelNode,
  computeRLTradingNode,
  MLPipelineState,
} from './mlEngine';
import {
  AlignMode,
  buildMultiTickerResult,
  generateSyntheticMultiOHLCV,
  MultiTickerResult,
  OHLCVBar,
  parseTickerList,
} from './multiTicker';
import {
  computePortfolioOptimization,
  CovEstimatorKind,
  PortfolioOptResult,
  RebalanceFreq,
} from './portfolio';
import {
  computeGarch,
  computeSarimax,
  computeVarCoint,
  GarchVariant,
  InnovationDist,
} from './econometricsSuite';
import {
  computeMonteCarlo,
  computeMonteCarloFromMulti,
  computeRiskMetricsFromDataset,
  computeRiskMetricsFromMulti,
  computeStatTestsBattery,
} from './riskMetrics';
import {
  appendNNLayer,
  buildNNInput,
  closeNNOutput,
  evaluateModelOnDataset,
  NNNetworkSpec,
  NNTrainResult,
  trainNNNetwork,
} from './neuralNet';
import { computeRLTabular } from './rlTabular';
import {
  buildBVSeriesArtifact,
  BVArrayArtifact,
  BVModelArtifact,
  BVSeriesArtifact,
  BVSplitArtifact,
  computeBiasVarianceEval,
  computeDnnSequential,
  computeGridAndCenter,
  computeOlsPolynomial,
  computeRidgePolynomial,
  computeSplitTrVaTe,
  computeVizEconometricCanvas,
  generateSyntheticEurUsdMonthly,
  MODEL_COLORS,
  parsePeriodYears,
  ResampleAgg,
  resampleBars,
  ResampleRule,
} from './biasVariance';
import {
  DataRow,
  Dataset,
  ExecutionRun,
  NodeExecutionResult,
  NodeParams,
  Project,
  ProjectNode,
  RegressionResult,
} from './types';
import { computeGameTheory } from './gameTheory';
import {
  computeTechnicalIndicator,
  generateSyntheticOHLCV,
  TANodeKind,
} from './taIndicators';
import {
  mergeWorldBankSeries,
  parseWorldBankIndicators,
  WorldBankSeriesResult,
} from './worldbank';
import {
  FredSeriesResult,
  mergeFredSeries,
  parseFredSeries,
} from './fred';
import {
  mergeYFinanceSeries,
  parseYFinanceTickers,
  YFinanceSeriesResult,
} from './yfinance';
import { generateRandomDataset } from './randomGen';
import { computeMatrixOLS } from './matrixOls';
import { computePrediction, computeWaldTest } from './inferenceTools';
import { resolveMultipleOLSColumns, resolveOLSColumns } from './schema';

function splitList(raw: unknown): string[] {
  if (typeof raw !== 'string') return [];
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

function getAncestors(project: Project, targetId: string): Set<string> {
  const visited = new Set<string>();
  const stack = [targetId];
  while (stack.length) {
    const id = stack.pop()!;
    if (visited.has(id)) continue;
    visited.add(id);
    for (const edge of project.edges) {
      if (edge.target === id) stack.push(edge.source);
    }
  }
  return visited;
}

export function nodeSignature(project: Project, nodeId: string): string {
  const ids = getAncestors(project, nodeId);
  const nodes = project.nodes
    .filter((n) => ids.has(n.id))
    .map(({ id, type, parameters, node_version }) => ({ id, type, parameters, node_version }))
    .sort((a, b) => a.id.localeCompare(b.id));
  const edges = project.edges
    .filter((e) => ids.has(e.target) && ids.has(e.source))
    .map(({ source, target, source_port, target_port }) => ({ source, target, source_port, target_port }))
    .sort((a, b) => `${a.source}:${a.target}:${a.target_port}`.localeCompare(`${b.source}:${b.target}:${b.target_port}`));
  return JSON.stringify({ nodes, edges });
}

export function retainResults(
  previous: Project,
  next: Project,
  run: ExecutionRun | null
): ExecutionRun | null {
  if (!run) return null;
  const kept: Record<string, NodeExecutionResult> = {};
  for (const [id, result] of Object.entries(run.nodes)) {
    if (next.nodes.some((n) => n.id === id) && nodeSignature(previous, id) === nodeSignature(next, id)) {
      kept[id] = result;
    }
  }
  if (!Object.keys(kept).length) return null;
  const pending = next.nodes.some((n) => !kept[n.id]);
  return {
    ...run,
    status: pending ? 'partial' : run.status,
    nodes: kept,
  };
}

export function topologicalSort(project: Project, subset?: Set<string>): ProjectNode[] {
  const nodeMap = new Map(
    project.nodes.filter((n) => !subset || subset.has(n.id)).map((n) => [n.id, n])
  );
  const inDegree = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const id of nodeMap.keys()) {
    inDegree.set(id, 0);
    adj.set(id, []);
  }
  for (const e of project.edges) {
    if (nodeMap.has(e.source) && nodeMap.has(e.target)) {
      adj.get(e.source)!.push(e.target);
      inDegree.set(e.target, (inDegree.get(e.target) ?? 0) + 1);
    }
  }
  const queue: string[] = [];
  for (const [id, deg] of inDegree.entries()) {
    if (deg === 0) queue.push(id);
  }
  const order: ProjectNode[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    order.push(nodeMap.get(id)!);
    for (const next of adj.get(id) ?? []) {
      const nd = (inDegree.get(next) ?? 1) - 1;
      inDegree.set(next, nd);
      if (nd === 0) queue.push(next);
    }
  }
  if (order.length !== nodeMap.size) {
    throw new Error('El flujo contiene un ciclo. Revisa las conexiones entre nodos.');
  }
  return order;
}

async function fetchWooldridgeDataset(idRaw: string): Promise<Dataset> {
  const id = idRaw.trim().toLowerCase() || 'wage1';
  try {
    const res = await fetch(`/api/wooldridge?dataset=${encodeURIComponent(id)}`);
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data.rows) && data.rows.length > 0 && Array.isArray(data.columns)) {
        return {
          name: `${id} (Wooldridge completo)`,
          source: String(data.source || `Wooldridge oficial · n=${data.rows.length}`),
          columns: data.columns,
          numericColumns: Array.isArray(data.numericColumns) ? data.numericColumns : data.columns,
          rows: data.rows,
          meta: { dataset: id, n: data.rows.length, cols: data.columns.length, live: 1 },
        };
      }
    }
  } catch {
    // Fallback below only if running offline or in unit tests without the Express server
  }
  return loadReferenceDataset(id);
}

async function fetchWorldBankDataset(params: NodeParams): Promise<Dataset> {
  const country = String(params.country ?? 'MEX').toUpperCase();
  const start = Number(params.start ?? 2000);
  const end = Number(params.end ?? 2023);
  const specs = parseWorldBankIndicators(params);

  const seriesList: WorldBankSeriesResult[] = await Promise.all(
    specs.map(async (spec) => {
      const url = `/api/worldbank?country=${encodeURIComponent(country)}&indicator=${encodeURIComponent(spec.code)}&start=${start}&end=${end}`;
      try {
        const res = await fetch(url);
        if (res.ok) {
          const data = await res.json();
          if (Array.isArray(data.rows) && data.rows.length > 0) {
            return {
              spec,
              indicatorName: data.indicatorName || spec.name,
              rows: data.rows,
            };
          }
        }
      } catch {
        // Fallback below if running without live external network
      }
      // Transparent educational fallback series so offline preview remains inspectable
      if (country === 'USA' && (spec.code === 'FR.INR.LEND' || spec.code === 'NE.CON.PRVT.PC.KD')) {
        const field = spec.code === 'FR.INR.LEND' ? 'tasa_interes' : 'consumo_pc';
        return {
          spec,
          indicatorName:
            spec.code === 'FR.INR.LEND'
              ? 'Tasa de interés EE. UU. (%) (referencia)'
              : 'Consumo privado per cápita EE. UU. (referencia)',
          rows: USA_MACRO_REFERENCE_ROWS.filter(
            (r) => Number(r.periodo) >= start && Number(r.periodo) <= end
          ).map((r) => ({
            periodo: Number(r.periodo),
            valor: r[field] === null || r[field] === undefined ? null : Number(r[field]),
          })),
          offlineFallback: true,
        };
      }
      throw new Error(
        `No se pudo obtener ${spec.code} para ${country} desde la API del Banco Mundial (${start}–${end}). Verifica la conexión o cambia el indicador.`
      );
    })
  );

  return mergeWorldBankSeries(seriesList, country, start, end);
}

async function fetchFredDataset(params: NodeParams): Promise<Dataset> {
  const specs = parseFredSeries(params);
  const frequency = String(params.frequency ?? 'annual');
  const start = Number(params.start ?? 2000);
  const end = Number(params.end ?? 2025);

  const seriesList: FredSeriesResult[] = await Promise.all(
    specs.map(async (spec) => {
      const cleanId = spec.id.trim().toUpperCase();
      if (!cleanId) throw new Error('Especifica una clave de serie FRED (por ejemplo DGS10 o UNRATE).');
      const url = `/api/fred?series=${encodeURIComponent(cleanId)}&frequency=${encodeURIComponent(frequency)}&start=${start}&end=${end}`;
      const res = await fetch(url);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.error || `No se pudo descargar ${cleanId} desde FRED (HTTP ${res.status}).`);
      }
      if (!Array.isArray(data.rows) || data.rows.length === 0) {
        throw new Error(`La serie FRED ${cleanId} no devolvió observaciones en ${start}–${end}.`);
      }
      return {
        spec,
        frequencyLabel: typeof data.frequencyLabel === 'string' ? data.frequencyLabel : frequency,
        rows: data.rows,
      };
    })
  );

  return mergeFredSeries(seriesList, frequency, start, end);
}

async function fetchYFinanceDataset(params: NodeParams): Promise<Dataset> {
  const specs = parseYFinanceTickers(params);
  const todayIso = new Date().toISOString().slice(0, 10);
  const start =
    typeof params.start === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(params.start.trim())
      ? params.start.trim()
      : '2022-01-01';
  const end =
    typeof params.end === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(params.end.trim())
      ? params.end.trim()
      : todayIso;
  const rawInterval = String(params.interval ?? '1wk');
  const interval = rawInterval === '1d' || rawInterval === '1mo' ? rawInterval : '1wk';
  const rawField = String(params.field ?? 'adjclose').toLowerCase();
  const field = ['adjclose', 'close', 'open', 'high', 'low', 'volume'].includes(rawField)
    ? rawField
    : 'adjclose';

  const seriesList: YFinanceSeriesResult[] = await Promise.all(
    specs.map(async (spec) => {
      const url = `/api/yfinance?ticker=${encodeURIComponent(spec.ticker)}&start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}&interval=${encodeURIComponent(interval)}&field=${encodeURIComponent(field)}`;
      const res = await fetch(url);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(
          data.error || `No se pudo descargar ${spec.ticker} desde Yahoo Finance (HTTP ${res.status}).`
        );
      }
      if (!Array.isArray(data.rows) || data.rows.length === 0) {
        throw new Error(`El ticker ${spec.ticker} no devolvió cotizaciones entre ${start} y ${end}.`);
      }
      return {
        spec,
        displayName: typeof data.displayName === 'string' ? data.displayName : spec.name,
        currency: typeof data.currency === 'string' ? data.currency : undefined,
        rows: data.rows,
      };
    })
  );

  return mergeYFinanceSeries(seriesList, start, end, interval, field);
}

async function fetchOHLCVDataset(params: NodeParams): Promise<Dataset> {
  const ticker = String(params.ticker ?? 'SPY').trim().toUpperCase() || 'SPY';
  const interval = String(params.interval ?? '1d');
  const start = String(params.start ?? '2023-01-01').trim();
  const end = String(params.end ?? '2026-01-01').trim();
  const bars = Math.max(60, Math.min(2000, Math.round(Number(params.bars ?? 520))));

  try {
    const url = `/api/yfinance/ohlcv?ticker=${encodeURIComponent(ticker)}&start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}&interval=${encodeURIComponent(interval)}`;
    const res = await fetch(url);
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data.rows) && data.rows.length > 10) {
        return {
          name: `${data.displayName || ticker} (OHLCV)`,
          source: `Yahoo Finance OHLCV · ${ticker} · ${interval} · n=${data.rows.length}`,
          columns: ['periodo', 'fecha', 'Open', 'High', 'Low', 'Close', 'Volume'],
          numericColumns: ['periodo', 'Open', 'High', 'Low', 'Close', 'Volume'],
          rows: data.rows,
          meta: { ticker, n: data.rows.length, live: 1 },
        };
      }
    }
  } catch {
    // Offline or unit-test environment -> deterministic synthetic OHLCV fallback
  }
  return generateSyntheticOHLCV({ ticker, n: bars, startDate: start });
}

async function fetchYahooResampleDataset(params: NodeParams): Promise<BVSeriesArtifact> {
  const ticker = String(params.ticker ?? 'EURUSD=X').trim().toUpperCase() || 'EURUSD=X';
  const period = String(params.period ?? '15y').trim() || '15y';
  const interval = String(params.interval ?? '1d').trim() || '1d';
  const rawRule = String(params.resample_rule ?? 'ME').trim().toUpperCase();
  const resampleRule: ResampleRule =
    rawRule === 'D' || rawRule === 'W' || rawRule === 'QE' ? rawRule : 'ME';
  const rawAgg = String(params.agg ?? 'last').trim().toLowerCase();
  const agg: ResampleAgg = rawAgg === 'mean' || rawAgg === 'first' ? rawAgg : 'last';

  const years = parsePeriodYears(period);
  const endDate = new Date('2026-12-31T00:00:00Z');
  const startDate = new Date(endDate.getTime() - Math.round(years * 365.25) * 86400000);
  const startIso = startDate.toISOString().slice(0, 10);
  const endIso = endDate.toISOString().slice(0, 10);

  if (typeof fetch !== 'undefined' && typeof window !== 'undefined') {
    try {
      const url = `/api/yfinance/ohlcv?ticker=${encodeURIComponent(ticker)}&start=${encodeURIComponent(startIso)}&end=${encodeURIComponent(endIso)}&interval=${encodeURIComponent(interval)}`;
      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.rows) && data.rows.length > 20) {
          const bars = data.rows
            .map((r: Record<string, unknown>) => ({
              date: String(r.fecha ?? r.date ?? ''),
              close: Number(r.Close ?? r.close ?? r.valor),
            }))
            .filter((b: { date: string; close: number }) => b.date && Number.isFinite(b.close));
          if (bars.length > 20) {
            const rs = resampleBars(bars, resampleRule, agg);
            if (rs.values.length >= 10) {
              return buildBVSeriesArtifact({
                ticker,
                period,
                interval,
                resampleRule,
                agg,
                dates: rs.dates,
                values: rs.values,
                rawCount: bars.length,
                live: true,
                source: `Yahoo Finance en vivo · ${ticker} · ${period} (${interval} → ${resampleRule}/${agg}) · n=${rs.values.length}`,
              });
            }
          }
        }
      }
    } catch {
      // Deterministic offline fallback below
    }
  }

  const targetCount =
    resampleRule === 'ME'
      ? Math.max(24, Math.round(years * 12) + 1)
      : resampleRule === 'QE'
        ? Math.max(12, Math.round(years * 4) + 1)
        : resampleRule === 'W'
          ? Math.max(52, Math.round(years * 52))
          : 252;
  const synth = generateSyntheticEurUsdMonthly(targetCount, ticker, 100);
  return buildBVSeriesArtifact({
    ticker,
    period,
    interval,
    resampleRule,
    agg,
    dates: synth.dates,
    values: synth.values,
    rawCount: targetCount,
    live: false,
    source: `Serie de referencia determinista (offline) · ${ticker} · ${period} (${resampleRule}/${agg}) · n=${synth.values.length}`,
  });
}

export async function executeProject(
  project: Project,
  options: { targetNodeId?: string; previousRun?: ExecutionRun | null } = {}
): Promise<ExecutionRun> {
  const subset = options.targetNodeId ? getAncestors(project, options.targetNodeId) : undefined;
  const sorted = topologicalSort(project, subset);
  const results: Record<string, NodeExecutionResult> = options.targetNodeId && options.previousRun
    ? { ...options.previousRun.nodes }
    : {};

  const pickDataset = (nodeId: string, port = 'data'): Dataset | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded') return null;
    return src.datasets?.[edge.source_port] ?? src.datasets?.data ?? null;
  };

  const pickModel = (nodeId: string, port = 'model'): { model: RegressionResult; label: string; id: string } | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    const srcNode = project.nodes.find((n) => n.id === edge.source);
    if (!src || src.status !== 'succeeded' || !src.model) return null;
    return {
      model: src.model,
      label: srcNode?.label || (srcNode ? NODE_CATALOG[srcNode.type]?.label ?? String(srcNode.type) : edge.source),
      id: edge.source,
    };
  };

  const pickMLPipeline = (nodeId: string, port = 'pipeline'): MLPipelineState | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded' || !src.mlState) return null;
    return src.mlState;
  };

  const pickMultiTicker = (nodeId: string, port = 'multi'): MultiTickerResult | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded' || !src.multiTicker) return null;
    return src.multiTicker;
  };

  const pickPortfolio = (nodeId: string, port = 'portfolio'): PortfolioOptResult | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded' || !src.portfolio) return null;
    return src.portfolio;
  };

  const pickNetwork = (nodeId: string, port = 'network'): NNNetworkSpec | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded' || !src.nnSpec) return null;
    return src.nnSpec;
  };

  const pickAnyModel = (nodeId: string, port = 'model'): { nn?: NNTrainResult; reg?: RegressionResult; label: string; id: string } | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    const srcNode = project.nodes.find((n) => n.id === edge.source);
    if (!src || src.status !== 'succeeded') return null;
    if (!src.nnTrained && !src.model) return null;
    return {
      nn: src.nnTrained,
      reg: src.model,
      label: srcNode?.label || (srcNode ? NODE_CATALOG[srcNode.type]?.label ?? String(srcNode.type) : edge.source),
      id: edge.source,
    };
  };

  const pickNumericCol = (ds: Dataset, candidate: unknown, fallbackIdx = 0): string => {
    if (typeof candidate === 'string' && ds.numericColumns.includes(candidate)) return candidate;
    return ds.numericColumns[Math.min(fallbackIdx, Math.max(0, ds.numericColumns.length - 1))] ?? '';
  };

  const pickBVSeries = (nodeId: string, port = 'series'): BVSeriesArtifact | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded' || !src.bvSeries) return null;
    return src.bvSeries;
  };

  const pickBVArray = (nodeId: string, port = 'array'): BVArrayArtifact | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded' || !src.bvArray) return null;
    return src.bvArray;
  };

  const pickBVSplit = (nodeId: string, port = 'split'): BVSplitArtifact | null => {
    const edge = project.edges.find((e) => e.target === nodeId && e.target_port === port);
    if (!edge) return null;
    const src = results[edge.source];
    if (!src || src.status !== 'succeeded' || !src.bvSplit) return null;
    return src.bvSplit;
  };

  const pickBVModels = (nodeId: string): BVModelArtifact[] => {
    const edges = project.edges.filter((e) => e.target === nodeId);
    const seen = new Set<string>();
    const out: BVModelArtifact[] = [];
    for (const e of edges) {
      const src = results[e.source];
      if (src && src.status === 'succeeded' && src.bvModel && !seen.has(src.bvModel.id)) {
        seen.add(src.bvModel.id);
        out.push(src.bvModel);
      }
    }
    // If more than 3 sibling models exist in the graph (e.g. capacity sweep with 6 degrees),
    // automatically include remaining succeeded bvModel artifacts in creation order up to 6.
    if (out.length === 0 || out.length >= 3) {
      for (const n of project.nodes) {
        if (out.length >= 6) break;
        const r = results[n.id];
        if (r && r.status === 'succeeded' && r.bvModel && !seen.has(r.bvModel.id)) {
          seen.add(r.bvModel.id);
          out.push(r.bvModel);
        }
      }
      // Keep canonical node declaration order when gathering >3 siblings (e.g. d=1,3,5,7,9,11)
      const orderMap = new Map(project.nodes.map((n, i) => [n.id, i]));
      out.sort((a, b) => (orderMap.get(a.id) ?? 999) - (orderMap.get(b.id) ?? 999));
    }
    return out;
  };

  const pickModelColor = (nodeId: string): string => {
    const modelNodes = project.nodes.filter(
      (n) =>
        n.type === 'model_ols_polynomial' ||
        n.type === 'model_ridge_polynomial' ||
        n.type === 'model_dnn_sequential'
    );
    const idx = Math.max(0, modelNodes.findIndex((n) => n.id === nodeId));
    return MODEL_COLORS[idx % MODEL_COLORS.length];
  };

  // Group sorted nodes into topological waves so independent nodes run concurrently (async I/O parallelism).
  // Report nodes execute in a final wave to guarantee sibling aggregation (evaluate, rl_agent) is complete.
  const waveDepth = new Map<string, number>();
  for (const n of sorted) {
    let d = 0;
    for (const e of project.edges) {
      if (e.target === n.id && waveDepth.has(e.source)) {
        d = Math.max(d, (waveDepth.get(e.source) ?? 0) + 1);
      }
    }
    waveDepth.set(n.id, d);
  }
  const nonReportNodes = sorted.filter((n) => n.type !== 'report');
  const reportNodes = sorted.filter((n) => n.type === 'report');
  const waveMap = new Map<number, ProjectNode[]>();
  for (const n of nonReportNodes) {
    const d = waveDepth.get(n.id) ?? 0;
    const list = waveMap.get(d) ?? [];
    list.push(n);
    waveMap.set(d, list);
  }
  const waves: ProjectNode[][] = Array.from(waveMap.keys())
    .sort((a, b) => a - b)
    .map((d) => waveMap.get(d)!);
  if (reportNodes.length > 0) {
    waves.push(reportNodes);
  }

  let hadFailure = false;

  const runNode = async (node: ProjectNode): Promise<void> => {
    const startMs = performance.now();
    const p = node.parameters;
    const incomingEdges = project.edges.filter((e) => e.target === node.id);
    const failedUpstream = incomingEdges.find((e) => {
      const r = results[e.source];
      return r && (r.status === 'failed' || r.status === 'skipped');
    });
    if (failedUpstream) {
      results[node.id] = {
        nodeId: node.id,
        status: 'skipped',
        message: 'Omitido porque un nodo anterior falló.',
      };
      return;
    }

    try {
      switch (node.type) {
        case 'simulate': {
          const ds = simulateIngresoConsumo({
            n: Number(p.n ?? 120),
            seed: Number(p.seed ?? 42),
            intercept: Number(p.intercept ?? 12),
            slope: Number(p.slope ?? 0.72),
            noise: Number(p.noise ?? 9),
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'synthetic': {
          const ds = generateScenarioDataset(
            String(p.scenario ?? 'heterocedasticidad'),
            Number(p.n ?? 140),
            Number(p.seed ?? 7)
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'random_gen': {
          const ds = generateRandomDataset(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'wooldridge': {
          const ds = await fetchWooldridgeDataset(String(p.dataset ?? 'wage1'));
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ohlcv': {
          const ds = await fetchOHLCVDataset(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'csv': {
          const ds = parseCSV(String(p.csv_text ?? ''), String(p.name ?? 'Datos CSV / Excel'));
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'worldbank': {
          const ds = await fetchWorldBankDataset(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'fred': {
          const ds = await fetchFredDataset(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'yfinance': {
          const ds = await fetchYFinanceDataset(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: ds },
            output: { type: 'dataset_preview', dataset: ds },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'describe': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una fuente de datos a la entrada "data".');
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'describe', stats: describeDataset(ds), n: ds.rows.length },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'scatter': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const x = pickNumericCol(ds, p.x, ds.numericColumns.length > 2 ? 1 : 0);
          const y = pickNumericCol(ds, p.y, ds.numericColumns.length > 2 ? 2 : 1);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'scatter', data: computeScatter(ds, x, y, String(p.title ?? '')) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'histogram': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'histogram', data: computeHistogram(ds, col, Number(p.bins ?? 12)) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'time_plot': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una serie de datos a "data".');
          const timeCol =
            typeof p.time_col === 'string' && ds.columns.includes(p.time_col)
              ? p.time_col
              : ds.columns[0];
          const valCol = pickNumericCol(ds, p.value_col, ds.numericColumns.length > 1 ? 1 : 0);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: {
              type: 'time_plot',
              data: computeTimePlot(ds, timeCol, valCol, {
                title: String(p.title ?? ''),
                xLabel: String(p.x_label ?? timeCol),
                yLabel: String(p.y_label ?? valCol),
                color: String(p.color ?? '#6cc9ac'),
                showLegend: p.legend !== 'off',
              }),
            },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'boxplot': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          const bp = computeBoxplot(ds, col, {
            title: String(p.title ?? ''),
            yLabel: String(p.y_label ?? col),
            color: String(p.color ?? '#6cc9ac'),
            operator: String(p.operator ?? 'none'),
            threshold: Number(p.threshold ?? 0),
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: bp.dataset },
            output: { type: 'boxplot', data: bp.result },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'correlation':
        case 'covariance_matrix': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const cols = splitList(p.columns);
          const mat = computeCorrelationOrCovariance(
            ds,
            cols,
            node.type === 'correlation' ? 'correlation' : 'covariance'
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'matrix', data: mat },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'mean_ci': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'mean_ci', data: computeMeanCI(ds, col, Number(p.level ?? 0.95)) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'log': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, 0);
          const prefix = String(p.suffix ?? 'log_');
          const newCol = `${prefix}${col}`;
          const rows = ds.rows.map((r) => {
            const v = r[col];
            return {
              ...r,
              [newCol]: typeof v === 'number' && v > 0 ? Number(Math.log(v).toFixed(6)) : null,
            };
          });
          const outDs: Dataset = {
            ...ds,
            columns: ds.columns.includes(newCol) ? ds.columns : [...ds.columns, newCol],
            numericColumns: ds.numericColumns.includes(newCol) ? ds.numericColumns : [...ds.numericColumns, newCol],
            rows,
          };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: { type: 'dataset_preview', dataset: outDs, transformNote: `Columna añadida: ${newCol} = ln(${col})` },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'difference': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          const newCol = `d_${col}`;
          const rows = ds.rows.map((r, i) => {
            const curr = r[col];
            const prev = i > 0 ? ds.rows[i - 1][col] : null;
            return {
              ...r,
              [newCol]: typeof curr === 'number' && typeof prev === 'number' ? +(curr - prev).toFixed(6) : null,
            };
          });
          const outDs: Dataset = {
            ...ds,
            columns: [...ds.columns, newCol],
            numericColumns: [...ds.numericColumns, newCol],
            rows,
          };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: { type: 'dataset_preview', dataset: outDs, transformNote: `Primera diferencia: ${newCol}` },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'lag': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          const k = Math.max(1, Math.min(12, Math.round(Number(p.k ?? 1))));
          const newCol = `${col}_lag${k}`;
          const rows = ds.rows.map((r, i) => ({
            ...r,
            [newCol]: i >= k ? ds.rows[i - k][col] : null,
          }));
          const outDs: Dataset = {
            ...ds,
            columns: [...ds.columns, newCol],
            numericColumns: [...ds.numericColumns, newCol],
            rows,
          };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: { type: 'dataset_preview', dataset: outDs, transformNote: `Rezago creado: ${newCol}` },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'growth': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          const newCol = `g_${col}`;
          const rows = ds.rows.map((r, i) => {
            const curr = r[col];
            const prev = i > 0 ? ds.rows[i - 1][col] : null;
            return {
              ...r,
              [newCol]:
                typeof curr === 'number' && typeof prev === 'number' && prev !== 0
                  ? +(((curr - prev) / prev) * 100).toFixed(4)
                  : null,
            };
          });
          const outDs: Dataset = {
            ...ds,
            columns: [...ds.columns, newCol],
            numericColumns: [...ds.numericColumns, newCol],
            rows,
          };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: { type: 'dataset_preview', dataset: outDs, transformNote: `Tasa porcentual: ${newCol} (%)` },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'standardize': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const cols = splitList(p.columns).length
            ? splitList(p.columns).filter((c) => ds.numericColumns.includes(c))
            : ds.numericColumns;
          const stats = Object.fromEntries(
            cols.map((c) => {
              const vals = getNumericValues(ds.rows, c);
              return [c, { m: mean(vals), s: std(vals, 1) || 1 }];
            })
          );
          const rows = ds.rows.map((r) => {
            const next = { ...r };
            for (const c of cols) {
              const v = r[c];
              if (typeof v === 'number' && Number.isFinite(v)) {
                next[c] = +((v - stats[c].m) / stats[c].s).toFixed(6);
              }
            }
            return next;
          });
          const outDs: Dataset = { ...ds, rows };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: { type: 'dataset_preview', dataset: outDs, transformNote: `Estandarizadas: ${cols.join(', ')}` },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'polynomial': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, 0);
          const deg = Math.max(2, Math.min(3, Math.round(Number(p.degree ?? 2))));
          const added: string[] = [];
          for (let d = 2; d <= deg; d++) added.push(`${col}_pow${d}`);
          const rows = ds.rows.map((r) => {
            const v = r[col];
            const next = { ...r };
            for (let d = 2; d <= deg; d++) {
              next[`${col}_pow${d}`] = typeof v === 'number' ? +(v ** d).toFixed(6) : null;
            }
            return next;
          });
          const outDs: Dataset = {
            ...ds,
            columns: [...ds.columns, ...added],
            numericColumns: [...ds.numericColumns, ...added],
            rows,
          };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: { type: 'dataset_preview', dataset: outDs, transformNote: `Potencias añadidas: ${added.join(', ')}` },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'impute_mean': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const cols = splitList(p.columns).length
            ? splitList(p.columns).filter((c) => ds.numericColumns.includes(c))
            : ds.numericColumns;
          const means = Object.fromEntries(cols.map((c) => [c, mean(getNumericValues(ds.rows, c))]));
          let imputed = 0;
          const rows = ds.rows.map((r) => {
            const next = { ...r };
            for (const c of cols) {
              if (next[c] === null || next[c] === undefined || (typeof next[c] === 'number' && !Number.isFinite(next[c]))) {
                if (Number.isFinite(means[c])) {
                  next[c] = +means[c].toFixed(4);
                  imputed++;
                }
              }
            }
            return next;
          });
          const outDs: Dataset = { ...ds, rows };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: {
              type: 'dataset_preview',
              dataset: outDs,
              transformNote: `Valores imputados por media: ${imputed}`,
            },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'join_series': {
          const left = pickDataset(node.id, 'left');
          const right = pickDataset(node.id, 'right');
          if (!left || !right) throw new Error('Conecta dos fuentes de datos en "left" y "right".');
          const key = String(p.key ?? 'periodo');
          const lName = String(p.left_name ?? 'serie_a');
          const rName = String(p.right_name ?? 'serie_b');
          const lValCol = left.numericColumns.find((c) => c !== key) ?? left.columns[1];
          const rValCol = right.numericColumns.find((c) => c !== key) ?? right.columns[1];
          const rMap = new Map<string, DataRow>();
          for (const row of right.rows) rMap.set(String(row[key]), row);
          const rows: DataRow[] = [];
          for (const row of left.rows) {
            const kVal = String(row[key]);
            if (rMap.has(kVal)) {
              const other = rMap.get(kVal)!;
              rows.push({
                [key]: row[key],
                [lName]: row[lValCol],
                [rName]: other[rValCol],
              });
            }
          }
          if (rows.length < 3) throw new Error(`La unión por "${key}" produjo menos de 3 filas coincidentes.`);
          const outDs: Dataset = {
            name: `${lName} + ${rName}`,
            source: `Unión interna por ${key} · n=${rows.length}`,
            columns: [key, lName, rName],
            numericColumns: [key, lName, rName].filter((c) => getNumericValues(rows, c).length > 0),
            rows,
          };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: outDs },
            output: { type: 'dataset_preview', dataset: outDs, transformNote: `Series unidas por "${key}" (${rows.length} filas)` },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'split': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const ratio = Math.max(0.4, Math.min(0.95, Number(p.fraction ?? p.train_ratio ?? 0.75)));
          const method = String(p.method ?? 'temporal').toLowerCase() === 'aleatorio' ? 'aleatorio' : 'temporal';
          const valRatio = method === 'aleatorio' ? 0 : Math.max(0, Math.min(0.95 - ratio, Number(p.val_ratio ?? 0)));
          const total = ds.rows.length;
          const cutTr = Math.floor(total * ratio);
          const cutVa = Math.floor(total * (ratio + valRatio));
          let trainRows = ds.rows;
          let testRows = ds.rows;
          if (method === 'aleatorio') {
            const rng = createRng(Math.round(Number(p.seed ?? 42)));
            const idxs = Array.from({ length: total }, (_, i) => i);
            for (let i = idxs.length - 1; i > 0; i--) {
              const j = Math.floor(rng() * (i + 1));
              const tmp = idxs[i];
              idxs[i] = idxs[j];
              idxs[j] = tmp;
            }
            trainRows = idxs.slice(0, cutTr).map((idx) => ds.rows[idx]);
            testRows = idxs.slice(cutTr).map((idx) => ds.rows[idx]);
          } else {
            trainRows = ds.rows.slice(0, cutTr);
            testRows = ds.rows.slice(cutVa);
          }
          const nVa = Math.max(0, cutVa - cutTr);
          const trainDs: Dataset = { ...ds, name: `${ds.name} (train ${Math.round(ratio * 100)}%)`, rows: trainRows };
          const testDs: Dataset = { ...ds, name: `${ds.name} (test ${Math.round((1 - ratio) * 100)}%)`, rows: testRows };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: trainDs, train: trainDs, test: testDs },
            output: {
              type: 'dataset_preview',
              dataset: trainDs,
              transformNote:
                method === 'aleatorio'
                  ? `Partición aleatoria (semilla=${Math.round(Number(p.seed ?? 42))}) → train: ${trainRows.length} filas · test: ${testRows.length} filas`
                  : `Partición temporal → TR: ${cutTr} filas · VA: ${nVa} filas · TE: ${testRows.length} filas`,
            },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'simple_return':
        case 'log_return':
        case 'cumulative_return':
        case 'cumulative_log_return':
        case 'sma':
        case 'ema':
        case 'ma_crossover':
        case 'rsi':
        case 'macd':
        case 'bollinger_bands':
        case 'vwap':
        case 'volume_indicators':
        case 'candlestick_patterns': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla OHLCV o de precios a "data".');
          const taRes = computeTechnicalIndicator(node.type as TANodeKind, ds, p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: taRes.dataset },
            output: { type: 'technical_analysis', data: taRes },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ols': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          if (
            typeof p.x === 'string' &&
            typeof p.y === 'string' &&
            p.x &&
            p.x === p.y &&
            ds.numericColumns.includes(p.x)
          ) {
            throw new Error(`La variable explicativa (x="${p.x}") debe ser distinta de la dependiente (y).`);
          }
          const { y, x } = resolveOLSColumns(ds.numericColumns, p.y, p.x);
          const cov = p.covariance === 'classic' ? 'classic' : 'HC3';
          const model = { ...computeOLS(ds, y, [x], cov), showGoodnessOfFit: p.goodness_of_fit === 'show' };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            model,
            output: { type: 'regression', data: model },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'multiple_ols': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const rawXCols = p.x_cols !== undefined && String(p.x_cols).trim() !== '' ? p.x_cols : p.features;
          const { y, xs } = resolveMultipleOLSColumns(ds.numericColumns, p.y, rawXCols);
          if (!xs.length) {
            throw new Error('Selecciona al menos una variable explicativa diferente de y.');
          }
          const rawCov = String(p.covariance ?? 'HC3');
          const cov = rawCov === 'classic' || rawCov === 'nonrobust' ? 'classic' : 'HC3';
          const model = { ...computeOLS(ds, y, xs, cov), showGoodnessOfFit: p.goodness_of_fit === 'show' };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            model,
            output: { type: 'regression', data: model },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'matrix_ols': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos (CSV o cualquier fuente) a "data".');
          const { y, xs } = resolveMultipleOLSColumns(ds.numericColumns, p.y, p.x_cols);
          if (!xs.length) {
            throw new Error('Selecciona al menos una variable explicativa para la matriz X.');
          }
          const includeIntercept = String(p.include_intercept ?? 'yes') !== 'no';
          const covariance = p.covariance === 'HC3' ? 'HC3' : 'classic';
          const res = computeMatrixOLS(ds, y, xs, { includeIntercept, covariance });
          const model = { ...res.model, showGoodnessOfFit: p.goodness_of_fit === 'show' };
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            model,
            output: { type: 'matrix_ols', data: { ...res, model } },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'robust': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const y = pickNumericCol(ds, p.y, ds.numericColumns.length - 1);
          let xs = splitList(p.x_cols).filter((c) => ds.numericColumns.includes(c) && c !== y);
          if (!xs.length) xs = ds.numericColumns.filter((c) => c !== y && c !== 'obs').slice(0, 2);
          const model = computeHuberIRLS(ds, y, xs, Number(p.delta ?? 1.345));
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            model,
            output: { type: 'regression', data: model },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'logit': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const y = pickNumericCol(ds, p.y, ds.numericColumns.length - 1);
          let xs = splitList(p.x_cols ?? p.features).filter((c) => ds.numericColumns.includes(c) && c !== y);
          if (!xs.length) xs = ds.numericColumns.filter((c) => c !== y && c !== 'obs').slice(0, 2);
          const model = computeLogit(ds, y, xs);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            model,
            output: { type: 'regression', data: model },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'iv2sls': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const y = pickNumericCol(ds, p.y, 0);
          const endogenous = pickNumericCol(ds, p.endogenous, 1);
          const instrument = pickNumericCol(ds, p.instrument, 2);
          const controls = splitList(p.controls).filter((c) => ds.numericColumns.includes(c));
          const model = computeIV2SLS(ds, y, endogenous, instrument, controls);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            model,
            output: { type: 'regression', data: model },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'pca': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const cols = splitList(p.columns);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'pca', data: computePCA(ds, cols) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'kmeans': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const x = pickNumericCol(ds, p.x, ds.numericColumns.length > 2 ? 1 : 0);
          const y = pickNumericCol(ds, p.y, ds.numericColumns.length > 2 ? 2 : 1);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'kmeans', data: computeKMeans(ds, x, y, Number(p.k ?? 3)) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'arima': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una serie temporal a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'arima', data: computeARp(ds, col, Number(p.p ?? 1), Number(p.horizon ?? 6)) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'normality': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const cols = splitList(p.columns).length
            ? splitList(p.columns).filter((c) => ds.numericColumns.includes(c))
            : ds.numericColumns.filter((c) => c !== 'periodo' && c !== 'obs').slice(0, 4);
          if (!cols.length) throw new Error('No hay columnas numéricas disponibles para normalidad.');
          const outCols = cols.map((c) =>
            computeNormalityForVector(c, getNumericValues(ds.rows, c), countMissing(ds.rows, c))
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'normality', columns: outCols, sourceName: ds.name },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'residual_normality': {
          const m = pickModel(node.id);
          if (!m) throw new Error('Conecta un modelo estimado a la entrada "model".');
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: {
              type: 'normality',
              columns: [computeNormalityForVector('residuos', m.model.residuals, 0)],
              sourceName: `Residuos de ${m.label}`,
            },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'diagnostics': {
          const m = pickModel(node.id);
          if (!m) throw new Error('Conecta un modelo estimado a la entrada "model".');
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'diagnostics', data: computeDiagnostics(m.model, m.label) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'acf': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una serie temporal a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'acf', data: computeACF(ds, col, Number(p.max_lag ?? 12)) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'unit_root': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una serie temporal a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.length > 1 ? 1 : 0);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'adf', data: computeADF(ds, col) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'paired_test': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const colA = pickNumericCol(ds, p.col_a, ds.numericColumns.length > 2 ? 2 : 0);
          const colB = pickNumericCol(ds, p.col_b, ds.numericColumns.length > 2 ? 1 : 1);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'paired_test', data: computePairedTest(ds, colA, colB) },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'wald_test': {
          const m = pickModel(node.id);
          if (!m) throw new Error('Conecta un modelo estimado (MCO matricial, OLS, etc.) a la entrada "model".');
          const res = computeWaldTest(
            m.model,
            m.label,
            String(p.restrictions ?? ''),
            Number(p.alpha ?? 0.05)
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'wald_test', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'predict': {
          const m = pickModel(node.id);
          if (!m) throw new Error('Conecta un modelo estimado (MCO matricial, OLS, etc.) a la entrada "model".');
          const res = computePrediction(
            m.model,
            m.label,
            String(p.values ?? ''),
            Number(p.level ?? 0.95)
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'predict', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'game_theory': {
          const res = computeGameTheory(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'game_theory', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ml_input': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos o indicadores TA a "data".');
          const res = computeInputNode(ds, p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ml_hidden': {
          const st = pickMLPipeline(node.id);
          if (!st) throw new Error('Conecta una Capa de Entrada u otra Capa Oculta a "pipeline".');
          const res = computeHiddenLayerNode(st, node.id, node.label || 'Capa Oculta', p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ml_output': {
          const st = pickMLPipeline(node.id);
          if (!st) throw new Error('Conecta una Capa Oculta o de Entrada a "pipeline".');
          const res = computeOutputNode(st, p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ml_optimizer': {
          const st = pickMLPipeline(node.id);
          if (!st) throw new Error('Conecta una Capa de Salida (o red ensamblada) a "pipeline".');
          const res = computeOptimizerNode(st, p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ml_classical': {
          const st = pickMLPipeline(node.id);
          if (!st) throw new Error('Conecta una Capa de Entrada (Input) a "pipeline".');
          const res = computeMLClassicalNode(st, p);
          const customName = node.label && node.label !== NODE_CATALOG.ml_classical?.label ? node.label.trim() : '';
          if (customName) {
            res.title = customName;
            res.pipeline.modelName = customName;
          }
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'rl_agent': {
          const ds = pickDataset(node.id);
          if (ds) {
            const rl = computeRLTabular(ds, p);
            results[node.id] = {
              nodeId: node.id,
              status: 'succeeded',
              rlTabular: rl,
              output: { type: 'rl_tabular', data: rl },
              durationMs: Math.round(performance.now() - startMs),
            };
            break;
          }
          const st = pickMLPipeline(node.id);
          if (!st) throw new Error('Conecta una tabla de datos a "data" (Q-learning/SARSA) o una Capa de Entrada a "pipeline" (PPO/DQN/A2C).');
          const res = computeRLTradingNode(st, p);
          const customName = node.label && node.label !== NODE_CATALOG.rl_agent?.label ? node.label.trim() : '';
          if (customName) {
            res.title = customName;
            res.pipeline.modelName = customName;
          }
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ql_model': {
          const st = pickMLPipeline(node.id);
          if (!st) throw new Error('Conecta una Capa de Entrada (Input) a "pipeline".');
          const customName = node.label && node.label !== NODE_CATALOG.ql_model?.label ? node.label.trim() : '';
          const res = computeQLModelNode(st, p, customName || undefined);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'ml_evaluator': {
          const st = pickMLPipeline(node.id);
          if (!st) throw new Error('Conecta un nodo entrenado (Optimizador DL, ML Clásico, RL o QL) a "pipeline".');
          const evalParams = { ...p };
          const customTitle = node.label && node.label !== NODE_CATALOG.ml_evaluator?.label ? node.label.trim() : '';
          if (!String(evalParams.title ?? '').trim() && customTitle) {
            evalParams.title = customTitle;
          }
          const res = computeEvaluatorNode(st, evalParams);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            mlState: res.pipeline,
            output: { type: 'ml_pipeline', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'multi_ticker': {
          const tickers = parseTickerList(p.tickers, 'AAPL,MSFT,NVDA,GOOGL');
          const rawBench = String(p.benchmark ?? 'SPY').trim().toUpperCase();
          const useBench = rawBench.length > 0 && rawBench !== 'NONE';
          const fetchTickers = useBench ? Array.from(new Set([...tickers, rawBench])) : tickers;
          const rawInterval = String(p.interval ?? '1d');
          const interval: '1d' | '1wk' | '1mo' = rawInterval === '1wk' || rawInterval === '1mo' ? rawInterval : '1d';
          const align: AlignMode = String(p.align ?? 'ffill') === 'inner' ? 'inner' : 'ffill';
          const bars = Math.max(80, Math.min(1200, Math.round(Number(p.bars ?? 360))));
          const fastW = Math.max(3, Math.min(50, Math.round(Number(p.fast_window ?? 9))));
          const slowW = Math.max(10, Math.min(200, Math.round(Number(p.slow_window ?? 21))));
          const rf = Number(p.rf ?? 0.04);

          let rawByTicker: Record<string, OHLCVBar[]> = {};
          let sourceNote = 'Respaldo sintético correlacionado (offline)';
          if (typeof fetch !== 'undefined' && typeof window !== 'undefined') {
            try {
              const qs = new URLSearchParams({
                tickers: fetchTickers.join(','),
                interval,
                start: String(p.start ?? '2024-01-01'),
                end: String(p.end ?? '2026-01-01'),
              });
              const r = await fetch(`/api/yfinance/multi?${qs.toString()}`);
              if (r.ok) {
                const payload = await r.json();
                const live = (payload?.byTicker ?? {}) as Record<string, OHLCVBar[]>;
                const liveCount = Object.keys(live).length;
                if (liveCount > 0) {
                  rawByTicker = { ...live };
                  const missing = fetchTickers.filter((t) => !rawByTicker[t] || rawByTicker[t].length < 20);
                  if (missing.length > 0) {
                    const fallback = generateSyntheticMultiOHLCV(missing, bars, interval);
                    Object.assign(rawByTicker, fallback);
                    sourceNote = `Yahoo Finance (${liveCount}/${fetchTickers.length} en vivo + respaldo en ${missing.join(', ')})`;
                  } else {
                    sourceNote = `Yahoo Finance en vivo (${liveCount}/${fetchTickers.length} tickers)`;
                  }
                }
              }
            } catch {
              // Fall back cleanly to synthetic
            }
          }
          if (Object.keys(rawByTicker).length === 0) {
            rawByTicker = generateSyntheticMultiOHLCV(fetchTickers, bars, interval);
          }
          const multi = buildMultiTickerResult(rawByTicker, tickers, interval, align, sourceNote, fastW, slowW, rf, useBench ? rawBench : undefined);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            multiTicker: multi,
            datasets: { data: multi.dataset },
            output: { type: 'multi_ticker', data: multi },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'portfolio_opt': {
          const multi = pickMultiTicker(node.id);
          if (!multi) throw new Error('Conecta un nodo "Multi-Ticker Comparativo" a la entrada "multi".');
          const res = computePortfolioOptimization(multi, {
            benchmarkTicker: String(p.benchmark ?? 'SPY').trim().toUpperCase(),
            rfAnnual: Number(p.rf ?? 0.04),
            covEstimator: (String(p.cov_estimator ?? 'ledoit_wolf') as CovEstimatorKind),
            allowShort: String(p.allow_short ?? 'false') === 'true',
            minWeight: Number(p.min_weight ?? 0),
            maxWeight: Number(p.max_weight ?? 0.6),
            mcSamples: Number(p.mc_samples ?? 2500),
            rebalance: (String(p.rebalance ?? 'monthly') as RebalanceFreq),
            feeBps: Number(p.fee_bps ?? 5),
            slippageBps: Number(p.slippage_bps ?? 2),
            trainRatio: Number(p.train_ratio ?? 0.7),
            blViews: String(p.bl_views ?? ''),
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            portfolio: res,
            output: { type: 'portfolio_opt', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'risk_metrics': {
          const multi = pickMultiTicker(node.id);
          const portfolio = pickPortfolio(node.id) ?? undefined;
          const rf = Number(p.rf ?? 0.04);
          if (multi) {
            const rm = computeRiskMetricsFromMulti(multi, portfolio, rf, String(p.benchmark ?? '').trim().toUpperCase() || undefined);
            results[node.id] = {
              nodeId: node.id,
              status: 'succeeded',
              output: { type: 'risk_metrics', data: rm },
              durationMs: Math.round(performance.now() - startMs),
            };
            break;
          }
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta "Multi-Ticker" a "multi" (y opcionalmente "Portafolio" a "portfolio").');
          const rm = computeRiskMetricsFromDataset(ds, ds.numericColumns, rf);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'risk_metrics', data: rm },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'sarimax_model': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.indexOf('log_return') >= 0 ? ds.numericColumns.indexOf('log_return') : 0);
          const exogCols = String(p.exog_cols ?? '')
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean);
          const res = computeSarimax(ds, {
            column: col,
            exogCols,
            p: Number(p.p ?? 1),
            d: Number(p.d ?? 0),
            q: Number(p.q ?? 1),
            P: Number(p.P ?? 0),
            D: Number(p.D ?? 0),
            Q: Number(p.Q ?? 0),
            s: Number(p.s ?? 5),
            horizon: Number(p.horizon ?? 10),
            autoSelect: String(p.auto_select ?? 'false') === 'true',
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'sarimax_model', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'garch_model': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.indexOf('log_return') >= 0 ? ds.numericColumns.indexOf('log_return') : ds.numericColumns.indexOf('Close') >= 0 ? ds.numericColumns.indexOf('Close') : 0);
          const res = computeGarch(ds, {
            column: col,
            variant: (String(p.variant ?? 'GARCH') as GarchVariant),
            dist: (String(p.dist ?? 't') as InnovationDist),
            horizon: Number(p.horizon ?? 10),
            compareVariants: String(p.compare_variants ?? 'true') === 'true',
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'garch_model', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'var_coint': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const rawCols = String(p.columns ?? '')
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean);
          const cols = rawCols.length >= 2 ? rawCols : ds.numericColumns.filter((c) => !/_rla$/i.test(c)).slice(0, 3);
          const res = computeVarCoint(ds, cols, Number(p.lags ?? 2));
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'var_coint', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'stat_tests': {
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de datos a "data".');
          const rawCols = String(p.columns ?? '')
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean);
          const cols = rawCols.length > 0 ? rawCols : ds.numericColumns.slice(0, 4);
          const res = computeStatTestsBattery(ds, cols);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'stat_tests', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'monte_carlo': {
          const method: 'gbm' | 'bootstrap' = String(p.method ?? 'gbm') === 'bootstrap' ? 'bootstrap' : 'gbm';
          const horizonDays = Number(p.horizon ?? 60);
          const pathsCount = Number(p.paths ?? 500);
          const seed = Number(p.seed ?? 2026);
          const benchParam = String(p.benchmark ?? '').trim().toUpperCase();

          const multi = pickMultiTicker(node.id);
          if (multi) {
            const res = computeMonteCarloFromMulti(multi, {
              defaultAsset: String(p.column ?? '').trim().toUpperCase() || undefined,
              benchmarkTicker: benchParam || undefined,
              method,
              horizonDays,
              pathsCount,
              seed,
            });
            results[node.id] = {
              nodeId: node.id,
              status: 'succeeded',
              output: { type: 'monte_carlo', data: res },
              durationMs: Math.round(performance.now() - startMs),
            };
            break;
          }

          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta "Multi-Ticker" a "multi" o una tabla OHLCV/precios a "data".');
          const col = pickNumericCol(ds, p.column, ds.numericColumns.indexOf('Close') >= 0 ? ds.numericColumns.indexOf('Close') : 0);
          const res = computeMonteCarlo(ds, {
            column: col,
            benchmarkColumn: benchParam || undefined,
            method,
            horizonDays,
            pathsCount,
            seed,
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: { type: 'monte_carlo', data: res },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'compare_models': {
          const mA = pickModel(node.id, 'model_a');
          const mB = pickModel(node.id, 'model_b');
          const list = [mA, mB].filter((m): m is NonNullable<typeof m> => m !== null);
          if (list.length < 2) throw new Error('Conecta dos modelos en "model_a" y "model_b".');
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            output: {
              type: 'compare_models',
              data: {
                models: list.map(({ id, label, model }) => ({
                  id,
                  label,
                  kind: model.covariance,
                  n: model.n,
                  k: model.k,
                  r2: model.r2,
                  adjR2: model.adjR2,
                  rmse: model.rmse,
                  aic: model.aic,
                  bic: model.bic,
                })),
              },
            },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'nn_input': {
          const arch = buildNNInput(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            nnSpec: arch.network,
            output: { type: 'nn_architecture', data: arch },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'nn_layer': {
          const prev = pickNetwork(node.id);
          if (!prev) throw new Error('Conecta una "Capa de entrada" o "Capa intermedia" al puerto "network".');
          const arch = appendNNLayer(prev, p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            nnSpec: arch.network,
            output: { type: 'nn_architecture', data: arch },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'nn_output': {
          const prev = pickNetwork(node.id);
          if (!prev) throw new Error('Conecta la última capa oculta o de entrada al puerto "network".');
          const arch = closeNNOutput(prev, p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            nnSpec: arch.network,
            output: { type: 'nn_architecture', data: arch },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'nn_train': {
          const spec = pickNetwork(node.id);
          if (!spec) throw new Error('Conecta una arquitectura cerrada (Capa de salida) a "network".');
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta una tabla de entrenamiento a "data".');
          const trained = trainNNNetwork(spec, ds, p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            nnSpec: spec,
            nnTrained: trained,
            output: { type: 'nn_train', data: trained },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'evaluate': {
          const m = pickAnyModel(node.id);
          if (!m) throw new Error('Conecta un modelo entrenado (red neuronal o MCO) al puerto "model".');
          const ds = pickDataset(node.id);
          if (!ds) throw new Error('Conecta la tabla de prueba/evaluación al puerto "data".');
          const ev = evaluateModelOnDataset({ nn: m.nn?.weights, nnResult: m.nn, reg: m.reg, label: m.label }, ds);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            evalResult: ev,
            output: { type: 'evaluate', data: ev },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'data_yahoo_resample': {
          const series = await fetchYahooResampleDataset(p);
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: series.dataset },
            bvSeries: series,
            shape: series.shape,
            output: { type: 'bv_series', data: series },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'feature_grid_center': {
          const ser = pickBVSeries(node.id);
          const ds = pickDataset(node.id);
          let vals: number[] = [];
          let dates: string[] = [];
          if (ser) {
            vals = ser.values;
            dates = ser.dates;
          } else if (ds) {
            const col = pickNumericCol(ds, p.target_col, ds.numericColumns.length - 1);
            vals = getNumericValues(ds.rows, col);
            dates = ds.rows.map((r, i) => String(r.fecha ?? r.date ?? i + 1));
          } else {
            throw new Error('Conecta "Data_Yahoo_Resample" (series) o una tabla de datos (data).');
          }
          const arr = computeGridAndCenter(vals, dates, {
            rangeMin: Number(p.range_min ?? -2.0),
            rangeMax: Number(p.range_max ?? 2.0),
            centerTarget: String(p.center_target ?? 'true') !== 'false',
            label: node.label,
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: arr.dataset },
            bvArray: arr,
            shape: arr.shape,
            output: { type: 'bv_array', data: arr },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'split_tr_va_te': {
          const arr = pickBVArray(node.id);
          if (!arr) {
            throw new Error('Conecta "Feature_Synthetic_Grid_&_Center" al puerto "array".');
          }
          const rawMode = String(p.mode ?? 'random_sorted');
          const mode = rawMode === 'chronological' || rawMode === 'even_odd' ? rawMode : 'random_sorted';
          const sp = computeSplitTrVaTe(arr, {
            mode,
            trRatio: Number(p.tr_ratio ?? 0.5),
            vaRatio: Number(p.va_ratio ?? 0.25),
            teRatio: Number(p.te_ratio ?? 0.25),
            centerTr: String(p.center_tr ?? 'true') !== 'false',
            takeFirst: Number(p.take_first ?? 0),
            seed: Number(p.seed ?? 100),
          });
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            datasets: { data: sp.dataset },
            bvSplit: sp,
            shape: sp.shape,
            output: { type: 'bv_split', data: sp },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'model_ols_polynomial': {
          const split = pickBVSplit(node.id) ?? undefined;
          const arr = pickBVArray(node.id) ?? undefined;
          const rawSweep = String(p.sweep_mode ?? 'none');
          const sweepMode = rawSweep === 'window' || rawSweep === 'capacity' ? rawSweep : 'none';
          const m = computeOlsPolynomial(
            { split, array: arr },
            {
              id: node.id,
              label: node.label,
              color: pickModelColor(node.id),
              degree: Number(p.degree ?? 5),
              windowN: Number(p.window_n ?? 0),
              sweepMode,
              windowSteps: String(p.window_steps ?? '10,30,50,70,90,110,130,150,170'),
            }
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            bvModel: m,
            shape: m.shape,
            output: { type: 'bv_model', data: m },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'model_ridge_polynomial': {
          const split = pickBVSplit(node.id) ?? undefined;
          const arr = pickBVArray(node.id) ?? undefined;
          const m = computeRidgePolynomial(
            { split, array: arr },
            {
              id: node.id,
              label: node.label,
              color: pickModelColor(node.id),
              degree: Number(p.degree ?? 9),
              alpha: Number(p.alpha ?? 0.1),
            }
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            bvModel: m,
            shape: m.shape,
            output: { type: 'bv_model', data: m },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'model_dnn_sequential': {
          const split = pickBVSplit(node.id) ?? undefined;
          const arr = pickBVArray(node.id) ?? undefined;
          const actRaw = String(p.activation ?? 'relu');
          const activation = actRaw === 'tanh' || actRaw === 'sigmoid' ? actRaw : 'relu';
          const optRaw = String(p.optimizer ?? 'rmsprop');
          const optimizer = optRaw === 'adam' ? 'adam' : 'rmsprop';
          const monRaw = String(p.monitor ?? 'val_loss');
          const monitor = monRaw === 'loss' ? 'loss' : 'val_loss';
          const m = computeDnnSequential(
            { split, array: arr },
            {
              id: node.id,
              label: node.label,
              color: pickModelColor(node.id),
              hiddenLayers: Number(p.hidden_layers ?? 1),
              hiddenUnits: Number(p.hidden_units ?? 256),
              activation,
              optimizer,
              learningRate: Number(p.learning_rate ?? 0.008),
              epochs: Number(p.epochs ?? 1500),
              useEarlyStopping: String(p.use_early_stopping ?? 'true') !== 'false',
              monitor,
              patience: Number(p.patience ?? 100),
              seed: Number(p.seed ?? 100),
            }
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            bvModel: m,
            shape: m.shape,
            output: { type: 'bv_model', data: m },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'eval_bias_variance': {
          const models = pickBVModels(node.id);
          const ev = computeBiasVarianceEval(models, String(p.title ?? 'Auditoría de Sesgo, Varianza y Generalización'));
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            bvEval: ev,
            shape: `(${ev.rows.length} mod.)`,
            output: { type: 'bv_eval', data: ev },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'viz_econometric_canvas': {
          const split = pickBVSplit(node.id) ?? undefined;
          const arr = pickBVArray(node.id) ?? undefined;
          const models = pickBVModels(node.id);
          // Also fallback to any succeeded split/array if user wired only models
          const fallbackSplit =
            split ??
            Object.values(results).find((r) => r.status === 'succeeded' && r.bvSplit)?.bvSplit;
          const fallbackArr =
            arr ??
            Object.values(results).find((r) => r.status === 'succeeded' && r.bvArray)?.bvArray;
          const viz = computeVizEconometricCanvas(
            models,
            { split: fallbackSplit, array: fallbackArr },
            String(p.title ?? 'Lienzo Econométrico · Ajuste Real vs Predicciones')
          );
          results[node.id] = {
            nodeId: node.id,
            status: 'succeeded',
            shape: `(${viz.xAll.length},) · ${viz.models.length} curv.`,
            output: { type: 'bv_viz', data: viz },
            durationMs: Math.round(performance.now() - startMs),
          };
          break;
        }
        case 'report': {
          const m = pickModel(node.id);
          const note = String(p.note ?? '').trim();
          if (m) {
            const mod = m.model;
            const sigTerms = mod.coefficients.slice(1).filter((c) => c.pValue < 0.05);
            results[node.id] = {
              nodeId: node.id,
              status: 'succeeded',
              output: {
                type: 'report',
                data: {
                  title: String(p.title ?? 'Resumen ejecutivo'),
                  summary: note || `Modelo ${mod.kind.toUpperCase()} (${mod.covariance}) estimado sobre ${mod.n} observaciones. ${mod.formulaFitted}.`,
                  bullets: [
                    `R² = ${mod.r2.toFixed(4)} (R² ajustado = ${mod.adjR2.toFixed(4)}), RMSE = ${mod.rmse.toFixed(4)}.`,
                    `${sigTerms.length} de ${mod.coefficients.length - 1} regresores resultan estadísticamente significativos al 5%.`,
                    mod.durbinWatson !== null
                      ? `Durbin–Watson = ${mod.durbinWatson.toFixed(3)}.`
                      : `Criterios de información: AIC = ${mod.aic.toFixed(2)}, BIC = ${mod.bic.toFixed(2)}.`,
                  ],
                  metrics: [
                    { label: 'Muestra (n)', value: String(mod.n) },
                    { label: 'R²', value: mod.r2.toFixed(4) },
                    { label: 'RMSE', value: mod.rmse.toFixed(4) },
                    { label: 'AIC', value: mod.aic.toFixed(2) },
                  ],
                },
              },
              durationMs: Math.round(performance.now() - startMs),
            };
            break;
          }
          const resEdge = project.edges.find((e) => e.target === node.id && e.target_port === 'result');
          const resSrc = resEdge ? results[resEdge.source] : undefined;
          // Also include any other evaluate nodes in the run for direct comparison
          const allEvals = Object.values(results)
            .filter((r) => r.status === 'succeeded' && r.evalResult)
            .map((r) => r.evalResult!);
          const primaryEval = resSrc && resSrc.status === 'succeeded' && resSrc.evalResult
            ? resSrc.evalResult
            : (!resEdge && allEvals.length > 0 ? allEvals[0] : undefined);
          if (primaryEval) {
            const ev = primaryEval;
            const isCls = Boolean(ev.isClassification || allEvals.some((a) => a.isClassification));
            const bullets: string[] = [];
            if (isCls) {
              bullets.push(
                `${ev.modelLabel} (${ev.modelKind}, ${ev.paramCount ?? '—'} parám.): Exactitud = ${((ev.accuracy ?? 0) * 100).toFixed(1)}%, RMSE (√Brier) = ${ev.rmse.toFixed(5)}, Log-Loss = ${(ev.logLoss ?? 0).toFixed(5)}.`
              );
              for (const other of allEvals) {
                if (other !== ev) {
                  bullets.push(
                    `Comparación frente a ${other.modelLabel} (${other.modelKind}, ${other.paramCount ?? '—'} parám.): Exactitud = ${((other.accuracy ?? 0) * 100).toFixed(1)}%, RMSE (√Brier) = ${other.rmse.toFixed(5)}, Log-Loss = ${(other.logLoss ?? 0).toFixed(5)}.`
                  );
                }
              }
            } else {
              bullets.push(
                `Modelo evaluado: ${ev.modelLabel} (${ev.modelKind}) sobre n = ${ev.n} observaciones de prueba.`,
                `RMSE = ${ev.rmse.toFixed(6)}, MAE = ${ev.mae.toFixed(6)}, R² fuera de muestra = ${ev.r2Oos.toFixed(4)}.`
              );
              for (const other of allEvals) {
                if (other !== ev) {
                  const ratio = ev.rmse > 0 ? other.rmse / ev.rmse : 0;
                  bullets.push(
                    `Comparación frente a ${other.modelLabel}: RMSE = ${other.rmse.toFixed(6)} (${ratio >= 1 ? `${ratio.toFixed(2)}× mayor` : `${(1 / Math.max(1e-9, ratio)).toFixed(2)}× menor`}), R² = ${other.r2Oos.toFixed(4)}.`
                  );
                }
              }
            }
            if (note) bullets.push(`Síntesis: ${note}`);
            const metrics = isCls
              ? [
                  { label: 'Muestra (n)', value: String(ev.n) },
                  { label: 'Exactitud prueba', value: `${((ev.accuracy ?? 0) * 100).toFixed(1)}%` },
                  { label: 'RMSE (√Brier)', value: ev.rmse.toFixed(5) },
                  { label: 'Log-Loss', value: (ev.logLoss ?? 0).toFixed(5) },
                ]
              : [
                  { label: 'Muestra (n)', value: String(ev.n) },
                  { label: 'RMSE prueba', value: ev.rmse.toFixed(5) },
                  { label: 'MAE prueba', value: ev.mae.toFixed(5) },
                  { label: 'R² prueba', value: ev.r2Oos.toFixed(4) },
                ];
            results[node.id] = {
              nodeId: node.id,
              status: 'succeeded',
              output: {
                type: 'report',
                data: {
                  title: String(p.title ?? 'Resumen de evaluación'),
                  summary: note || ev.summary,
                  bullets,
                  metrics,
                },
              },
              durationMs: Math.round(performance.now() - startMs),
            };
            break;
          }
          if (resSrc && resSrc.status === 'succeeded' && resSrc.nnTrained) {
            const tr = resSrc.nnTrained;
            results[node.id] = {
              nodeId: node.id,
              status: 'succeeded',
              output: {
                type: 'report',
                data: {
                  title: String(p.title ?? 'Resumen de red neuronal'),
                  summary: note || tr.verdict,
                  bullets: [
                    `Arquitectura con ${tr.architecture.hiddenCount} capas ocultas y ${tr.architecture.totalParams} parámetros.`,
                    `Mejor época: ${tr.bestEpoch} de ${tr.epochsRun} (pérdida val. = ${tr.valLoss.toFixed(5)}).`,
                    `R² ajuste = ${tr.trainR2.toFixed(4)} vs R² validación = ${tr.valR2.toFixed(4)} (brecha = ${tr.diagnostic.r2Gap.toFixed(4)}).`,
                  ],
                  metrics: [
                    { label: 'Parámetros', value: String(tr.architecture.totalParams) },
                    { label: 'Mejor época', value: String(tr.bestEpoch) },
                    { label: 'RMSE val.', value: tr.valRMSE.toFixed(5) },
                    { label: 'R² val.', value: tr.valR2.toFixed(4) },
                  ],
                },
              },
              durationMs: Math.round(performance.now() - startMs),
            };
            break;
          }
          if (resSrc?.output?.type === 'scatter') {
            const {xCol,yCol,n,corr,r2} = resSrc.output.data;
            results[node.id] = {
              nodeId:node.id,status:'succeeded',durationMs:Math.round(performance.now()-startMs),
              output:{type:'report',data:{
                title:String(p.title),summary:note || yCol+' frente a '+xCol,
                bullets:['La asociación lineal entre '+xCol+' y '+yCol+' no demuestra causalidad.'],
                metrics:[{label:'Pares',value:String(n)},{label:'Correlación',value:corr.toFixed(4)},
                  {label:'R²',value:r2.toFixed(4)}]
              }}
            };
            break;
          }
          if (resSrc && resSrc.status === 'succeeded' && resSrc.rlTabular) {
            const primary = resSrc.rlTabular;
            const allAgents = Object.entries(results)
              .filter(([, r]) => r.status === 'succeeded' && r.rlTabular)
              .map(([id, r]) => ({
                label: project.nodes.find((n) => n.id === id)?.label ?? id,
                data: r.rlTabular!,
              }));
            const bullets = allAgents.map(
              (a) =>
                `${a.label} (${a.data.methodLabel}, ${a.data.costBps} pb): prueba ${a.data.agentTotalReturnPct >= 0 ? '+' : ''}${a.data.agentTotalReturnPct.toFixed(1)}% vs Comprar y mantener ${a.data.bhTotalReturnPct >= 0 ? '+' : ''}${a.data.bhTotalReturnPct.toFixed(1)}% · Sharpe ${a.data.agentSharpe.toFixed(2)} · Max DD ${a.data.agentMaxDdPct.toFixed(1)}% · ${a.data.positionChanges} cambios.`
            );
            if (note) bullets.push(`Pregunta de interpretación: ${note}`);
            results[node.id] = {
              nodeId: node.id,
              status: 'succeeded',
              output: {
                type: 'report',
                data: {
                  title: String(p.title ?? 'Comparativa de agentes RL'),
                  summary: note || primary.summary,
                  bullets,
                  metrics: [
                    { label: 'Agente (prueba)', value: `${primary.agentTotalReturnPct >= 0 ? '+' : ''}${primary.agentTotalReturnPct.toFixed(1)}%` },
                    { label: 'Comprar y mantener', value: `${primary.bhTotalReturnPct >= 0 ? '+' : ''}${primary.bhTotalReturnPct.toFixed(1)}%` },
                    { label: 'Sharpe prueba', value: primary.agentSharpe.toFixed(2) },
                    { label: 'Cambios pos.', value: String(primary.positionChanges) },
                  ],
                },
              },
              durationMs: Math.round(performance.now() - startMs),
            };
            break;
          }
          throw new Error('Conecta un modelo estimado a "model" o un resultado (Evaluar / Entrenar / Agente RL) a "result".');
        }
      }
    } catch (err) {
      hadFailure = true;
      results[node.id] = {
        nodeId: node.id,
        status: 'failed',
        error: err instanceof Error ? err.message : String(err),
        durationMs: Math.round(performance.now() - startMs),
      };
    }
  };

  for (const wave of waves) {
    if (wave.length === 1) {
      await runNode(wave[0]);
    } else {
      await Promise.all(wave.map((node) => runNode(node)));
    }
  }

  return {
    runId: crypto.randomUUID(),
    timestamp: new Date().toISOString(),
    status: hadFailure ? 'partial' : 'succeeded',
    nodes: results,
  };
}
