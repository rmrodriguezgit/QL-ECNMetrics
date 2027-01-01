import fredCatalogRaw from '../data/fredCatalog.json';
import { DataRow, Dataset, NodeParams } from './types';
import { sanitizeAlias } from './worldbank';

export interface FredCatalogItem {
  id: string;
  alias: string;
  title: string;
  title_en?: string;
  units: string;
  frequency: string;
  seasonal?: string;
  group: string;
  last_observation?: string;
}

export interface FredSeriesSpec {
  id: string;
  name: string;
  alias: string;
}

interface RawFredCatalog {
  groups: Record<string, string>;
  items: FredCatalogItem[];
}

const rawCatalog = fredCatalogRaw as RawFredCatalog;

export const FRED_GROUPS: Record<string, string> = rawCatalog.groups;
export const FRED_ITEMS: FredCatalogItem[] = rawCatalog.items;

export const KNOWN_FRED_SERIES: Record<string, FredCatalogItem> = Object.fromEntries(
  FRED_ITEMS.map((item) => [item.id.toUpperCase(), item])
);

export const DEFAULT_FRED_SERIES: FredSeriesSpec = {
  id: 'DGS10',
  name: KNOWN_FRED_SERIES['DGS10']?.title ?? 'Rendimiento del Tesoro a 10 años',
  alias: KNOWN_FRED_SERIES['DGS10']?.alias ?? 'bono_10y',
};

export function suggestFredAlias(id: string, name?: string): string {
  const upper = id.trim().toUpperCase();
  const known = KNOWN_FRED_SERIES[upper];
  if (known?.alias) return sanitizeAlias(known.alias, upper).slice(0, 24);
  const cleaned = sanitizeAlias(upper, 'serie');
  if (cleaned && cleaned !== 'valor') return cleaned.slice(0, 24);
  if (name) return sanitizeAlias(name, 'serie').slice(0, 24);
  return 'serie';
}

export function ensureUniqueFredAliases(items: FredSeriesSpec[]): FredSeriesSpec[] {
  const used = new Set<string>(['periodo', 'fecha']);
  return items.map((item) => {
    const base = sanitizeAlias(item.alias || suggestFredAlias(item.id, item.name), item.id);
    let candidate = base;
    let suffix = 2;
    while (used.has(candidate)) {
      candidate = `${base}_${suffix}`;
      suffix += 1;
    }
    used.add(candidate);
    return { ...item, id: item.id.trim().toUpperCase(), alias: candidate };
  });
}

export function parseFredSeries(params: NodeParams): FredSeriesSpec[] {
  const rawList = params.series_list;
  if (typeof rawList === 'string' && rawList.trim()) {
    try {
      const parsed = JSON.parse(rawList);
      if (Array.isArray(parsed) && parsed.length > 0) {
        const cleaned: FredSeriesSpec[] = parsed
          .filter(
            (item): item is Record<string, unknown> =>
              Boolean(item && typeof item === 'object' && typeof item.id === 'string' && item.id.trim())
          )
          .map((item) => {
            const id = String(item.id).trim().toUpperCase();
            const known = KNOWN_FRED_SERIES[id];
            const name =
              typeof item.name === 'string' && item.name.trim()
                ? item.name.trim()
                : known?.title || id;
            const alias = typeof item.alias === 'string' ? item.alias : suggestFredAlias(id, name);
            return { id, name, alias };
          });
        if (cleaned.length > 0) return cleaned;
      }
    } catch {
      // Fall back to legacy single series parameter
    }
  }

  const single = String(params.series || DEFAULT_FRED_SERIES.id).trim().toUpperCase() || DEFAULT_FRED_SERIES.id;
  const known = KNOWN_FRED_SERIES[single];
  const name = known?.title || single;
  const alias =
    typeof params.alias === 'string' && params.alias.trim()
      ? params.alias.trim()
      : suggestFredAlias(single, name);
  return [{ id: single, name, alias }];
}

export function serializeFredSeries(items: FredSeriesSpec[]): string {
  return JSON.stringify(
    items.map((i) => ({
      id: i.id.trim().toUpperCase(),
      name: i.name.trim() || i.id.trim().toUpperCase(),
      alias: i.alias,
    }))
  );
}

export interface FredSeriesResult {
  spec: FredSeriesSpec;
  frequencyLabel?: string;
  rows: { periodo: number; fecha?: string; valor: number | null }[];
}

export function mergeFredSeries(
  seriesList: FredSeriesResult[],
  frequency: string,
  start: number,
  end: number
): Dataset {
  if (seriesList.length === 0) {
    throw new Error('Selecciona al menos una serie de FRED.');
  }

  const uniqueSpecs = ensureUniqueFredAliases(seriesList.map((s) => s.spec));
  const aliases = uniqueSpecs.map((s) => s.alias);
  const ids = uniqueSpecs.map((s) => s.id).join(', ');
  const freqLabel = seriesList[0]?.frequencyLabel || frequency;

  // For raw observations with explicit dates, align strictly by fecha across series
  const hasDates = frequency === 'raw' && seriesList.every((s) => s.rows.every((r) => Boolean(r.fecha)));
  if (hasDates) {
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
    const rows: DataRow[] = dates.map((fecha, idx) => {
      const row: DataRow = { periodo: idx + 1, fecha };
      uniqueSpecs.forEach((spec, sIdx) => {
        const val = maps[sIdx].has(fecha) ? maps[sIdx].get(fecha)! : null;
        row[spec.alias] = val === null ? null : Number(val.toFixed(4));
      });
      return row;
    });
    return {
      name:
        uniqueSpecs.length === 1
          ? `${uniqueSpecs[0].id} · ${freqLabel} (FRED)`
          : `FRED · ${uniqueSpecs.length} series (${aliases.join(', ')})`,
      source: `FRED · Reserva Federal de St. Louis · ${ids}`,
      columns: ['periodo', 'fecha', ...aliases],
      numericColumns: ['periodo', ...aliases],
      rows,
      meta: { series: ids, frequency, start, end },
    };
  }

  const periodSet = new Set<number>();
  const maps = seriesList.map((s) => {
    const m = new Map<number, number | null>();
    for (const r of s.rows) {
      if (Number.isFinite(r.periodo)) {
        periodSet.add(r.periodo);
        m.set(r.periodo, r.valor);
      }
    }
    return m;
  });
  const periods = Array.from(periodSet).sort((a, b) => a - b);

  const rows: DataRow[] = periods.map((periodo) => {
    const row: DataRow = { periodo };
    uniqueSpecs.forEach((spec, sIdx) => {
      const val = maps[sIdx].has(periodo) ? maps[sIdx].get(periodo)! : null;
      row[spec.alias] = val === null ? null : Number(val.toFixed(4));
    });
    return row;
  });

  return {
    name:
      uniqueSpecs.length === 1
        ? `${uniqueSpecs[0].id} · ${freqLabel} (FRED)`
        : `FRED · ${uniqueSpecs.length} series (${aliases.join(', ')})`,
    source: `FRED · Reserva Federal de St. Louis · ${ids}`,
    columns: ['periodo', ...aliases],
    numericColumns: ['periodo', ...aliases],
    rows,
    meta: { series: ids, frequency, start, end },
  };
}
