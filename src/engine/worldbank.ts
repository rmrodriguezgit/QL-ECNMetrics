import { DataRow, Dataset, NodeParams } from './types';

export interface WorldBankIndicatorSpec {
  code: string;
  name: string;
  alias: string;
}

export interface WorldBankTopic {
  id: string;
  name: string;
}

export interface WorldBankIndicatorItem {
  id: string;
  name: string;
  unit: string;
  sourceNote: string;
  topics: WorldBankTopic[];
}

export const KNOWN_WB_INDICATORS: Record<string, { name: string; alias: string }> = {
  'NY.GDP.PCAP.KD': {
    name: 'PIB per cápita (US$ a precios constantes de 2015)',
    alias: 'pib_pc',
  },
  'NY.GDP.MKTP.KD.ZG': {
    name: 'Crecimiento del PIB (% anual)',
    alias: 'crec_pib',
  },
  'NY.GDP.MKTP.CD': {
    name: 'PIB (US$ a precios actuales)',
    alias: 'pib_usd',
  },
  'FP.CPI.TOTL.ZG': {
    name: 'Inflación, precios al consumidor (% anual)',
    alias: 'inflacion',
  },
  'FR.INR.LEND': {
    name: 'Tasa de interés activa (%)',
    alias: 'tasa_interes',
  },
  'NE.CON.PRVT.PC.KD': {
    name: 'Gasto de consumo final de los hogares per cápita (US$ const. 2015)',
    alias: 'consumo_pc',
  },
  'SL.UEM.TOTL.ZS': {
    name: 'Desempleo, total (% de la fuerza laboral total)',
    alias: 'desempleo',
  },
  'BX.KLT.DINV.WD.GD.ZS': {
    name: 'Inversión extranjera directa, entrada neta (% del PIB)',
    alias: 'ied_pib',
  },
  'GC.DOD.TOTL.GD.ZS': {
    name: 'Deuda del gobierno central, total (% del PIB)',
    alias: 'deuda_pib',
  },
  'SP.POP.TOTL': {
    name: 'Población, total',
    alias: 'poblacion',
  },
  'NE.EXP.GNFS.ZS': {
    name: 'Exportaciones de bienes y servicios (% del PIB)',
    alias: 'exportaciones_pib',
  },
  'NE.IMP.GNFS.ZS': {
    name: 'Importaciones de bienes y servicios (% del PIB)',
    alias: 'importaciones_pib',
  },
  'PA.NUS.FCRF': {
    name: 'Tipo de cambio oficial (UMN por US$, promedio)',
    alias: 'tipo_cambio',
  },
};

export const DEFAULT_WB_INDICATOR: WorldBankIndicatorSpec = {
  code: 'NY.GDP.PCAP.KD',
  name: KNOWN_WB_INDICATORS['NY.GDP.PCAP.KD'].name,
  alias: KNOWN_WB_INDICATORS['NY.GDP.PCAP.KD'].alias,
};

const STOP_WORDS = new Set([
  'de', 'del', 'la', 'el', 'los', 'las', 'en', 'por', 'al', 'y', 'o', 'a', 'para', 'con', 'sin', 'sobre', 'total',
]);

export function sanitizeAlias(raw: string, fallbackCode: string): string {
  const clean = (s: string) =>
    s
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .replace(/_+/g, '_');

  let out = clean(raw);
  if (!out) out = clean(fallbackCode);
  if (!out || out === 'periodo') out = 'valor';
  if (/^[0-9]/.test(out)) out = `ind_${out}`;
  return out.slice(0, 32);
}

export function suggestAlias(code: string, name?: string): string {
  const upper = code.trim().toUpperCase();
  if (KNOWN_WB_INDICATORS[upper]) {
    return KNOWN_WB_INDICATORS[upper].alias;
  }
  if (name) {
    const base = name.split(/[(\[,]/)[0] || name;
    const words = base
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9\s]/g, ' ')
      .split(/\s+/)
      .filter((w) => w.length >= 2 && !STOP_WORDS.has(w))
      .slice(0, 3);
    if (words.length > 0) {
      return sanitizeAlias(words.join('_'), upper).slice(0, 24);
    }
  }
  return sanitizeAlias(upper, 'valor').slice(0, 24);
}

export function ensureUniqueAliases(items: WorldBankIndicatorSpec[]): WorldBankIndicatorSpec[] {
  const used = new Set<string>(['periodo']);
  return items.map((item) => {
    const base = sanitizeAlias(item.alias || suggestAlias(item.code, item.name), item.code);
    let candidate = base;
    let suffix = 2;
    while (used.has(candidate)) {
      candidate = `${base}_${suffix}`;
      suffix += 1;
    }
    used.add(candidate);
    return { ...item, code: item.code.trim(), alias: candidate };
  });
}

export function parseWorldBankIndicators(params: NodeParams): WorldBankIndicatorSpec[] {
  const rawList = params.indicators;
  if (typeof rawList === 'string' && rawList.trim()) {
    try {
      const parsed = JSON.parse(rawList);
      if (Array.isArray(parsed) && parsed.length > 0) {
        const cleaned: WorldBankIndicatorSpec[] = parsed
          .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object' && typeof item.code === 'string' && item.code.trim()))
          .map((item) => {
            const code = String(item.code).trim();
            const upper = code.toUpperCase();
            const known = KNOWN_WB_INDICATORS[upper];
            const name = typeof item.name === 'string' && item.name.trim()
              ? item.name.trim()
              : known?.name || code;
            const alias = typeof item.alias === 'string' ? item.alias : suggestAlias(code, name);
            return { code, name, alias };
          });
        if (cleaned.length > 0) return cleaned;
      }
    } catch {
      // Fall back to legacy single indicator param below
    }
  }

  const legacyCode = String(params.indicator || DEFAULT_WB_INDICATOR.code).trim() || DEFAULT_WB_INDICATOR.code;
  const known = KNOWN_WB_INDICATORS[legacyCode.toUpperCase()];
  const name = known?.name || legacyCode;
  const alias = typeof params.alias === 'string' && params.alias.trim()
    ? params.alias.trim()
    : suggestAlias(legacyCode, name);
  return [{ code: legacyCode, name, alias }];
}

export function serializeWorldBankIndicators(items: WorldBankIndicatorSpec[]): string {
  return JSON.stringify(
    items.map((i) => ({
      code: i.code.trim(),
      name: i.name.trim() || i.code.trim(),
      alias: i.alias,
    }))
  );
}

export interface WorldBankSeriesResult {
  spec: WorldBankIndicatorSpec;
  indicatorName?: string;
  rows: { periodo: number; valor: number | null }[];
  offlineFallback?: boolean;
}

export function mergeWorldBankSeries(
  seriesList: WorldBankSeriesResult[],
  country: string,
  start: number,
  end: number
): Dataset {
  if (seriesList.length === 0) {
    throw new Error('Selecciona al menos un indicador del Banco Mundial.');
  }

  const uniqueSpecs = ensureUniqueAliases(
    seriesList.map((s) => ({
      ...s.spec,
      name: s.indicatorName || s.spec.name,
    }))
  );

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
  const aliases = uniqueSpecs.map((s) => s.alias);

  const rows: DataRow[] = periods.map((periodo) => {
    const row: DataRow = { periodo };
    uniqueSpecs.forEach((spec, idx) => {
      row[spec.alias] = maps[idx].has(periodo) ? maps[idx].get(periodo)! : null;
    });
    return row;
  });

  const anyFallback = seriesList.some((s) => s.offlineFallback);
  const codes = uniqueSpecs.map((s) => s.code).join(', ');
  const datasetName =
    uniqueSpecs.length === 1
      ? `${uniqueSpecs[0].name} (${country})`
      : `${country} · ${uniqueSpecs.length} indicadores (${aliases.join(', ')})`;

  return {
    name: datasetName,
    source: anyFallback
      ? `Serie de referencia incluida · ${country} · ${codes}`
      : `Banco Mundial · ${country} · ${codes}`,
    columns: ['periodo', ...aliases],
    numericColumns: ['periodo', ...aliases],
    rows,
    meta: {
      country,
      indicator: uniqueSpecs[0].code,
      indicators: codes,
      start,
      end,
      ...(anyFallback ? { offlineFallback: 'true' } : {}),
    },
  };
}
