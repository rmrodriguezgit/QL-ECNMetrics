import yfinanceCatalogRaw from '../data/yfinanceCatalog.json';
import { sanitizeAlias } from './worldbank';
import { DataRow, Dataset, NodeParams } from './types';

export interface YFinanceTickerSpec {
  ticker: string;
  name: string;
  alias: string;
}

export interface YFinanceCatalogItem {
  ticker: string;
  alias: string;
  name: string;
  group: string;
}

interface RawCatalog {
  indices: { ticker: string; alias: string; name: string; region: string }[];
  assets: { ticker: string; alias: string; name: string; group: string }[];
}

const rawCatalog = yfinanceCatalogRaw as RawCatalog;

export const YFINANCE_CATALOG: YFinanceCatalogItem[] = [
  ...rawCatalog.indices.map((i) => ({
    ticker: i.ticker,
    alias: i.alias,
    name: `${i.name} (${i.region})`,
    group: 'Índices',
  })),
  ...rawCatalog.assets.map((a) => ({
    ticker: a.ticker,
    alias: a.alias,
    name: a.name,
    group: a.group,
  })),
];

export const YFINANCE_GROUPS: string[] = Array.from(
  new Set(YFINANCE_CATALOG.map((item) => item.group))
);

export const KNOWN_YF_TICKERS: Record<string, { name: string; alias: string }> = Object.fromEntries(
  YFINANCE_CATALOG.map((item) => [item.ticker.toUpperCase(), { name: item.name, alias: item.alias }])
);

export const DEFAULT_YF_TICKER: YFinanceTickerSpec = {
  ticker: '^GSPC',
  name: KNOWN_YF_TICKERS['^GSPC']?.name ?? 'S&P 500 (EE. UU.)',
  alias: KNOWN_YF_TICKERS['^GSPC']?.alias ?? 'sp500',
};

export function suggestTickerAlias(ticker: string, name?: string): string {
  const upper = ticker.trim().toUpperCase();
  if (KNOWN_YF_TICKERS[upper]) return KNOWN_YF_TICKERS[upper].alias;
  const cleaned = sanitizeAlias(upper.replace(/^\^/, ''), 'precio');
  if (cleaned && cleaned !== 'valor') return cleaned.slice(0, 24);
  if (name) return sanitizeAlias(name, 'precio').slice(0, 24);
  return 'precio';
}

export function ensureUniqueTickerAliases(items: YFinanceTickerSpec[]): YFinanceTickerSpec[] {
  const used = new Set<string>(['periodo', 'fecha']);
  return items.map((item) => {
    const base = sanitizeAlias(item.alias || suggestTickerAlias(item.ticker, item.name), item.ticker);
    let candidate = base;
    let suffix = 2;
    while (used.has(candidate)) {
      candidate = `${base}_${suffix}`;
      suffix += 1;
    }
    used.add(candidate);
    return { ...item, ticker: item.ticker.trim().toUpperCase(), alias: candidate };
  });
}

export function parseYFinanceTickers(params: NodeParams): YFinanceTickerSpec[] {
  const rawList = params.tickers;
  if (typeof rawList === 'string' && rawList.trim()) {
    try {
      const parsed = JSON.parse(rawList);
      if (Array.isArray(parsed) && parsed.length > 0) {
        const cleaned: YFinanceTickerSpec[] = parsed
          .filter(
            (item): item is Record<string, unknown> =>
              Boolean(item && typeof item === 'object' && typeof item.ticker === 'string' && item.ticker.trim())
          )
          .map((item) => {
            const ticker = String(item.ticker).trim().toUpperCase();
            const known = KNOWN_YF_TICKERS[ticker];
            const name =
              typeof item.name === 'string' && item.name.trim()
                ? item.name.trim()
                : known?.name || ticker;
            const alias = typeof item.alias === 'string' ? item.alias : suggestTickerAlias(ticker, name);
            return { ticker, name, alias };
          });
        if (cleaned.length > 0) return cleaned;
      }
    } catch {
      // Fall back to legacy single ticker param below
    }
  }

  const single = String(params.ticker || DEFAULT_YF_TICKER.ticker).trim().toUpperCase() || DEFAULT_YF_TICKER.ticker;
  const known = KNOWN_YF_TICKERS[single];
  const name = known?.name || single;
  const alias =
    typeof params.alias === 'string' && params.alias.trim()
      ? params.alias.trim()
      : suggestTickerAlias(single, name);
  return [{ ticker: single, name, alias }];
}

export function serializeYFinanceTickers(items: YFinanceTickerSpec[]): string {
  return JSON.stringify(
    items.map((i) => ({
      ticker: i.ticker.trim().toUpperCase(),
      name: i.name.trim() || i.ticker.trim().toUpperCase(),
      alias: i.alias,
    }))
  );
}

export interface YFinanceSeriesResult {
  spec: YFinanceTickerSpec;
  displayName?: string;
  currency?: string;
  rows: { fecha: string; periodo: number; valor: number | null }[];
}

export function mergeYFinanceSeries(
  seriesList: YFinanceSeriesResult[],
  start: string,
  end: string,
  interval: string,
  field: string
): Dataset {
  if (seriesList.length === 0) {
    throw new Error('Selecciona al menos un ticker de Yahoo Finance.');
  }

  const uniqueSpecs = ensureUniqueTickerAliases(
    seriesList.map((s) => ({
      ...s.spec,
      name: s.displayName || s.spec.name,
    }))
  );

  const dateSet = new Set<string>();
  const maps = seriesList.map((s) => {
    const m = new Map<string, number | null>();
    for (const r of s.rows) {
      if (r.fecha) {
        dateSet.add(r.fecha);
        m.set(r.fecha, r.valor);
      }
    }
    return m;
  });

  const dates = Array.from(dateSet).sort();
  const aliases = uniqueSpecs.map((s) => s.alias);

  const rows: DataRow[] = dates.map((fecha, idx) => {
    const row: DataRow = { periodo: idx + 1, fecha };
    uniqueSpecs.forEach((spec, sIdx) => {
      const val = maps[sIdx].has(fecha) ? maps[sIdx].get(fecha)! : null;
      row[spec.alias] = val === null ? null : Number(val.toFixed(4));
    });
    return row;
  });

  const tickers = uniqueSpecs.map((s) => s.ticker).join(', ');
  const name =
    uniqueSpecs.length === 1
      ? `${uniqueSpecs[0].ticker} (${uniqueSpecs[0].name})`
      : `Yahoo Finance · ${uniqueSpecs.length} tickers (${aliases.join(', ')})`;

  return {
    name,
    source: `Yahoo Finance · ${tickers} · ${interval} · ${field}`,
    columns: ['periodo', 'fecha', ...aliases],
    numericColumns: ['periodo', ...aliases],
    rows,
    meta: {
      tickers,
      start,
      end,
      interval,
      field,
    },
  };
}
