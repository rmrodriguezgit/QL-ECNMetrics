import { ExecutionRun, Project, ProjectNode } from './types';
import { ensureUniqueAliases, parseWorldBankIndicators } from './worldbank';
import { ensureUniqueFredAliases, parseFredSeries } from './fred';
import { ensureUniqueTickerAliases, parseYFinanceTickers } from './yfinance';
import { getRandomColumnNames } from './randomGen';
import { getWooldridgeMeta } from './wooldridgeCatalog';
import { getWooldridgeNumericColumns } from './wooldridgeColumns';

const INDEX_COLUMNS = new Set(['periodo', 'obs', 'index', 'year', 'anio']);

export function isIndexColumn(col: string): boolean {
  return INDEX_COLUMNS.has(col.trim().toLowerCase());
}

/**
 * Infers numeric column names for a data-producing node even before it has been executed
 * (crucial for Banco Mundial, Yahoo Finance, Wooldridge, random_gen, and join_series).
 */
export function inferNodeNumericColumns(
  node: ProjectNode,
  sourcePort: string,
  run: ExecutionRun | null
): string[] {
  // Always reflect live aliases directly from node parameters
  if (node.type === 'worldbank') {
    const specs = ensureUniqueAliases(parseWorldBankIndicators(node.parameters));
    return ['periodo', ...specs.map((s) => s.alias)];
  }
  if (node.type === 'fred') {
    const specs = ensureUniqueFredAliases(parseFredSeries(node.parameters));
    return ['periodo', ...specs.map((s) => s.alias)];
  }
  if (node.type === 'yfinance') {
    const specs = ensureUniqueTickerAliases(parseYFinanceTickers(node.parameters));
    return ['periodo', ...specs.map((s) => s.alias)];
  }
  if (node.type === 'random_gen') {
    return ['obs', ...getRandomColumnNames(node.parameters)];
  }
  if (node.type === 'ohlcv') {
    return ['periodo', 'Open', 'High', 'Low', 'Close', 'Volume'];
  }
  const cached = run?.nodes[node.id]?.datasets?.[sourcePort];
  if (node.type === 'wooldridge') {
    const currentId = String(node.parameters.dataset ?? 'wage1').trim().toLowerCase();
    if (cached && cached.numericColumns.length > 0) {
      const cachedDatasetId =
        typeof cached.meta?.dataset === 'string'
          ? cached.meta.dataset.trim().toLowerCase()
          : '';
      const namePrefix = cached.name.trim().toLowerCase();
      const matchesCurrent =
        cachedDatasetId === currentId ||
        (!cachedDatasetId &&
          (namePrefix === currentId ||
            namePrefix.startsWith(`${currentId} `) ||
            namePrefix.startsWith(`${currentId}(`)));
      if (matchesCurrent) {
        return cached.numericColumns;
      }
    }
    const fullCols = getWooldridgeNumericColumns(currentId);
    if (fullCols && fullCols.length > 0) return fullCols;
    const meta = getWooldridgeMeta(currentId);
    if (meta) return meta.columns;
  }

  if (cached && cached.numericColumns.length > 0) {
    return cached.numericColumns;
  }

  if (node.type === 'simulate') return ['obs', 'ingreso', 'consumo'];
  if (node.type === 'synthetic') {
    const scenario = String(node.parameters.scenario ?? 'heterocedasticidad');
    if (scenario === 'nonlinear') return ['x', 'y'];
    if (scenario === 'logistic') return ['x', 'clase'];
    if (scenario === 'regime_returns') return ['periodo', 'retorno', 'momentum_20', 'volatilidad_20', 'regimen'];
    if (scenario === 'outliers') return ['obs', 'x', 'y'];
    if (scenario === 'multiple') return ['obs','x','z','y'];
    if (scenario === 'multicolinealidad') return ['obs', 'x1', 'x2', 'x3', 'y'];
    if (scenario === 'ar1') return ['periodo', 'valor'];
    if (scenario === 'binario') return ['obs', 'ingreso', 'edad', 'compra'];
    if (scenario === 'iv_educ') return ['obs', 'wage', 'lwage', 'educ', 'exper', 'nearc4'];
    if (scenario === 'clusters') return ['obs', 'x1', 'x2'];
    if (scenario === 'cobb_douglas') return ['obs', 'L', 'K', 'Y'];
    return ['obs', 'ingreso', 'consumo'];
  }
  if (node.type === 'join_series') {
    const key = String(node.parameters.key ?? 'periodo').trim() || 'periodo';
    const leftName = String(node.parameters.left_name ?? 'serie_a').trim() || 'serie_a';
    const rightName = String(node.parameters.right_name ?? 'serie_b').trim() || 'serie_b';
    return [key, leftName, rightName];
  }
  return [];
}

export function getUpstreamNumericColumns(
  project: Project,
  targetNodeId: string,
  run: ExecutionRun | null
): string[] {
  const incoming = project.edges.find((e) => e.target === targetNodeId && e.target_port === 'data');
  if (!incoming) return [];
  const srcNode = project.nodes.find((n) => n.id === incoming.source);
  if (!srcNode) return [];
  return inferNodeNumericColumns(srcNode, incoming.source_port, run);
}

/**
 * Chooses valid default dependent (y) and explanatory (x) columns for simple OLS,
 * avoiding time/index columns (periodo/obs) whenever at least 2 real indicators exist.
 */
export function resolveOLSColumns(
  numericColumns: string[],
  rawY: unknown,
  rawX: unknown
): { y: string; x: string } {
  if (numericColumns.length === 0) {
    return { y: String(rawY ?? ''), x: String(rawX ?? '') };
  }
  const nonIndex = numericColumns.filter((c) => !isIndexColumn(c));
  const yCandidate = typeof rawY === 'string' && numericColumns.includes(rawY) ? rawY : '';
  const xCandidate = typeof rawX === 'string' && numericColumns.includes(rawX) ? rawX : '';

  const y =
    yCandidate ||
    (nonIndex.length >= 2
      ? nonIndex[0]
      : nonIndex[0] ?? numericColumns[numericColumns.length - 1] ?? numericColumns[0]);

  const x =
    xCandidate && xCandidate !== y
      ? xCandidate
      : nonIndex.find((c) => c !== y) ??
        numericColumns.find((c) => c !== y) ??
        numericColumns[0];

  return { y, x };
}

/**
 * Chooses valid dependent (y) and explanatory (x_cols) columns for OLS múltiple,
 * automatically selecting all real Banco Mundial / dataset indicators (excluding periodo/obs)
 * when the current parameters do not match the connected upstream table.
 */
export function resolveMultipleOLSColumns(
  numericColumns: string[],
  rawY: unknown,
  rawXCols: unknown
): { y: string; xs: string[] } {
  if (numericColumns.length === 0) {
    return { y: String(rawY ?? ''), xs: [] };
  }
  const nonIndex = numericColumns.filter((c) => !isIndexColumn(c));
  const y =
    typeof rawY === 'string' && numericColumns.includes(rawY)
      ? rawY
      : nonIndex[0] ?? numericColumns[0];

  const parsedXs = typeof rawXCols === 'string'
    ? rawXCols
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
    : [];

  let xs = Array.from(
    new Set(parsedXs.filter((c) => numericColumns.includes(c) && c !== y))
  );

  if (xs.length === 0) {
    const preferred = nonIndex.filter((c) => c !== y);
    xs = preferred.length > 0 ? preferred.slice(0, 12) : numericColumns.filter((c) => c !== y).slice(0, 12);
  }

  return { y, xs };
}
