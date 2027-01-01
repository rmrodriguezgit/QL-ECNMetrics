import { useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  FileSpreadsheet,
  Pencil,
  Play,
  Plus,
  RotateCcw,
  Search,
  Shuffle,
  Sigma,
  Sparkles,
  Star,
  Trash2,
  X,
} from 'lucide-react';
import * as XLSX from 'xlsx';
import countriesData from '../data/worldbankCountries.json';
import { getNextTools, NODE_CATALOG } from '../engine/catalog';
import {
  NodeExecutionResult,
  NodeKind,
  ParamValue,
  ProjectNode,
  WorldBankCountry,
} from '../engine/types';
import {
  parseWorldBankIndicators,
  sanitizeAlias,
  serializeWorldBankIndicators,
  suggestAlias,
  WorldBankIndicatorSpec,
} from '../engine/worldbank';
import {
  FredSeriesSpec,
  parseFredSeries,
  serializeFredSeries,
  suggestFredAlias,
} from '../engine/fred';
import {
  parseYFinanceTickers,
  serializeYFinanceTickers,
  suggestTickerAlias,
  YFinanceTickerSpec,
} from '../engine/yfinance';
import { getRandomDistSpec, RANDOM_DISTRIBUTIONS } from '../engine/randomGen';
import { getWooldridgeMeta, WOOLDRIDGE_CATALOG } from '../engine/wooldridgeCatalog';
import { ResultView } from './ResultView';
import { WorldBankIndicatorModal } from './WorldBankIndicatorModal';
import { FredSeriesModal } from './FredSeriesModal';
import { YahooFinanceTickerModal } from './YahooFinanceTickerModal';
import { WooldridgeDatasetModal } from './WooldridgeDatasetModal';
import { GameTheoryControls } from './GameTheoryControls';

const COUNTRIES = countriesData as WorldBankCountry[];
const FAV_KEY = 'ql_wb_favorites_v1';
const excelWorkbooks = new Map<string, XLSX.WorkBook>();

function parseExcelSheetNames(raw: unknown): string[] {
  if (typeof raw !== 'string' || !raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((s): s is string => typeof s === 'string') : [];
  } catch {
    return [];
  }
}

function summarizeTabularText(raw: string): { rows: number; cols: number } {
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0) return { rows: 0, cols: 0 };
  const header = lines[0];
  const tabs = (header.match(/\t/g) || []).length;
  const semis = (header.match(/;/g) || []).length;
  const commas = (header.match(/,/g) || []).length;
  const sep = tabs > commas && tabs >= semis ? '\t' : semis > commas ? ';' : ',';
  const cols = header.split(sep).filter((c) => c.trim().length > 0).length;
  return { rows: Math.max(0, lines.length - 1), cols };
}

function loadFavs(): string[] {
  try {
    const raw = localStorage.getItem(FAV_KEY);
    return raw ? JSON.parse(raw) : ['MEX', 'USA', 'ESP'];
  } catch {
    return ['MEX', 'USA', 'ESP'];
  }
}

interface InspectorPanelProps {
  node: ProjectNode | null;
  availableColumns: string[];
  result?: NodeExecutionResult;
  isRunning: boolean;
  onUpdateParam: (nodeId: string, key: string, value: ParamValue) => void;
  onUpdateLabel: (nodeId: string, label: string) => void;
  onRunUpTo: (nodeId: string) => void;
  onDeleteNode: (nodeId: string) => void;
  onOpenEquation: (nodeId: string) => void;
  onOpenAI: (nodeId: string) => void;
  onAddConnectedTool: (sourceId: string, sourcePort: string, targetKind: NodeKind, targetPort: string) => void;
}

export function InspectorPanel({
  node,
  availableColumns,
  result,
  isRunning,
  onUpdateParam,
  onUpdateLabel,
  onRunUpTo,
  onDeleteNode,
  onOpenEquation,
  onOpenAI,
  onAddConnectedTool,
}: InspectorPanelProps) {
  const [countryQuery, setCountryQuery] = useState('');
  const [showCountries, setShowCountries] = useState(false);
  const [wbModalState, setWbModalState] = useState<{ mode: 'replace' | 'add'; index?: number } | null>(null);
  const [fredModalState, setFredModalState] = useState<{ mode: 'replace' | 'add'; index?: number } | null>(null);
  const [yfModalState, setYfModalState] = useState<{ mode: 'replace' | 'add'; index?: number } | null>(null);
  const [showWooldridgeModal, setShowWooldridgeModal] = useState(false);
  const [favorites, setFavorites] = useState<string[]>(loadFavs);
  const [fileError, setFileError] = useState<string | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const toggleFav = (code: string) => {
    const next = favorites.includes(code) ? favorites.filter((f) => f !== code) : [...favorites, code];
    setFavorites(next);
    try {
      localStorage.setItem(FAV_KEY, JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
  };

  const filteredCountries = useMemo(() => {
    const q = countryQuery.trim().toLowerCase();
    const list = COUNTRIES.filter(
      (c) =>
        !q ||
        c.name.toLowerCase().includes(q) ||
        c.id.toLowerCase().includes(q) ||
        c.region.toLowerCase().includes(q)
    );
    return list.sort((a, b) => {
      const af = favorites.includes(a.id) ? 0 : 1;
      const bf = favorites.includes(b.id) ? 0 : 1;
      return af - bf || a.name.localeCompare(b.name, 'es');
    });
  }, [countryQuery, favorites]);

  if (!node) {
    return (
      <aside className="h-full flex flex-col justify-center items-center text-center p-6 text-[#98b0c7] border-l border-[#243549] bg-[#101824]">
        <p className="text-sm font-medium text-[#e4edf5] mb-1">Selecciona un nodo</p>
        <p className="text-xs leading-relaxed max-w-[240px]">
          Haz clic en cualquier herramienta del lienzo para editar parámetros, cargar variables, ejecutar su rama o pedir una interpretación con IA.
        </p>
      </aside>
    );
  }

  const def = NODE_CATALOG[node.type];
  if (!def) {
    return (
      <aside className="w-[300px] lg:w-[320px] shrink-0 border-l border-[#243549] bg-[#101824] p-5 text-xs text-[#98b0c7] space-y-2">
        <div className="text-sm font-semibold text-[#e4edf5]">Nodo desconocido</div>
        <p className="leading-relaxed">
          La herramienta <code className="text-[#facc15]">{String(node.type)}</code> no está registrada en el catálogo actual.
        </p>
      </aside>
    );
  }
  const primaryOutPort = Object.keys(def.outputs)[0];
  const suggestions = primaryOutPort ? getNextTools(node.type, primaryOutPort).slice(0, 6) : [];
  const hasModel = result?.model != null;

  const processImportedFile = async (file: File) => {
    setFileError(null);
    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    const baseName = file.name.replace(/\.(csv|tsv|txt|xlsx|xls)$/i, '').trim() || 'Datos importados';

    try {
      if (ext === 'xlsx' || ext === 'xls') {
        const buf = await file.arrayBuffer();
        const wb = XLSX.read(buf, { type: 'array' });
        if (!wb.SheetNames.length) {
          setFileError('El archivo Excel no contiene hojas válidas.');
          return;
        }
        excelWorkbooks.set(node.id, wb);
        const firstSheet = wb.SheetNames[0];
        const csvText = XLSX.utils.sheet_to_csv(wb.Sheets[firstSheet]);
        onUpdateParam(node.id, 'name', baseName);
        onUpdateParam(node.id, 'excel_sheets', JSON.stringify(wb.SheetNames));
        onUpdateParam(node.id, 'sheet_name', firstSheet);
        onUpdateParam(node.id, 'file_name', file.name);
        onUpdateParam(node.id, 'csv_text', csvText);
        return;
      }

      if (ext === 'csv' || ext === 'tsv' || ext === 'txt' || file.type.includes('csv') || file.type.includes('text')) {
        const text = await file.text();
        excelWorkbooks.delete(node.id);
        onUpdateParam(node.id, 'name', baseName);
        onUpdateParam(node.id, 'excel_sheets', '');
        onUpdateParam(node.id, 'sheet_name', '');
        onUpdateParam(node.id, 'file_name', file.name);
        onUpdateParam(node.id, 'csv_text', text);
        return;
      }

      setFileError('Formato no soportado. Usa .csv, .tsv, .txt, .xlsx o .xls.');
    } catch (err) {
      setFileError(err instanceof Error ? err.message : 'No se pudo leer el archivo seleccionado.');
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) void processImportedFile(file);
    e.target.value = '';
  };

  const handleSheetChange = (sheetName: string) => {
    const wb = excelWorkbooks.get(node.id);
    onUpdateParam(node.id, 'sheet_name', sheetName);
    if (wb && wb.Sheets[sheetName]) {
      onUpdateParam(node.id, 'csv_text', XLSX.utils.sheet_to_csv(wb.Sheets[sheetName]));
    }
  };

  return (
    <aside className="h-full flex flex-col border-l border-[#243549] bg-[#101824] overflow-hidden">
      <div className="p-4 border-b border-[#243549] space-y-2.5 shrink-0">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 flex-1 space-y-1">
            <div className="text-[11px] text-[#8fa8c1]">{def.category} · Ref. {def.references.join(', ')}</div>
            <div className="flex items-center gap-1.5 rounded-md border border-[#243549] bg-[#0d1520] px-2 py-1 focus-within:border-[#6cc9ac] transition-colors">
              <Pencil className="w-3 h-3 shrink-0 text-[#6e88a1]" />
              <input
                type="text"
                aria-label="Nombre del nodo"
                placeholder={def.label}
                value={node.label ?? def.label}
                onChange={(e) => onUpdateLabel(node.id, e.target.value)}
                className="w-full bg-transparent text-sm font-semibold text-[#e4edf5] placeholder:text-[#6e88a1] focus:outline-none"
              />
              {node.label && node.label !== def.label && (
                <button
                  type="button"
                  onClick={() => onUpdateLabel(node.id, def.label)}
                  title={`Restaurar nombre original: ${def.label}`}
                  aria-label={`Restaurar nombre de ${def.label}`}
                  className="shrink-0 p-0.5 rounded text-[#8fa8c1] hover:text-[#6cc9ac] hover:bg-[#1a352c] transition-colors"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>
              )}
            </div>
            {node.label && node.label !== def.label && (
              <div className="text-[10px] text-[#6e88a1] truncate">Tipo base: {def.label}</div>
            )}
          </div>
          <button
            type="button"
            onClick={() => onDeleteNode(node.id)}
            aria-label={`Eliminar nodo ${node.label ?? def.label}`}
            className="p-1.5 rounded-md text-[#98b0c7] hover:text-[#f87171] hover:bg-[#2a1a1d] transition-colors"
          >
            <Trash2 className="w-4 h-4" />
          </button>
        </div>
        <p className="text-xs text-[#98b0c7] leading-relaxed">{def.explanation}</p>

        <div className="flex flex-wrap gap-2 pt-1">
          <button
            type="button"
            disabled={isRunning}
            onClick={() => onRunUpTo(node.id)}
            className="flex-1 min-w-[120px] inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-md bg-[#6cc9ac] text-[#0d141e] text-xs font-semibold hover:bg-[#7dd6ba] disabled:opacity-50 transition-colors whitespace-nowrap"
          >
            <Play className="w-3.5 h-3.5" />
            Ejecutar rama
          </button>
          {hasModel && (
            <button
              type="button"
              onClick={() => onOpenEquation(node.id)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#354c66] bg-[#172334] text-[#e4edf5] text-xs font-medium hover:border-[#6cc9ac] transition-colors whitespace-nowrap"
            >
              <Sigma className="w-3.5 h-3.5" />
              Ecuación
            </button>
          )}
          {result?.output && (
            <button
              type="button"
              onClick={() => onOpenAI(node.id)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#4c3e75] bg-[#1e1a30] text-[#d6c8ff] text-xs font-medium hover:border-[#a78bfa] transition-colors whitespace-nowrap"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Analizar IA
            </button>
          )}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-4 pb-20 space-y-5">
        {/* Parameters */}
        {node.type === 'game_theory' ? (
          <GameTheoryControls node={node} onUpdateParam={onUpdateParam} />
        ) : def.params.length > 0 && (
          <div className="space-y-3.5">
            <h3 className="text-xs font-semibold text-[#cbd5e1]">Parámetros</h3>
            {def.params.map((schema) => {
              const val = node.parameters[schema.key] ?? '';

              // Special searchable World Bank country selector
              if (node.type === 'worldbank' && schema.key === 'country') {
                const currentCountry = COUNTRIES.find((c) => c.id === String(val).toUpperCase());
                return (
                  <div key={schema.key} className="space-y-1.5">
                    <label className="block text-xs text-[#98b0c7]">País o economía (217)</label>
                    <button
                      type="button"
                      onClick={() => setShowCountries((s) => !s)}
                      className="w-full text-left px-3 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] hover:border-[#6cc9ac] transition-colors"
                    >
                      {currentCountry ? `${currentCountry.name} (${currentCountry.id})` : String(val || 'Seleccionar país')}
                    </button>
                    {showCountries && (
                      <div className="rounded-md border border-[#354c66] bg-[#0d1520] p-2 space-y-2">
                        <input
                          type="text"
                          value={countryQuery}
                          onChange={(e) => setCountryQuery(e.target.value)}
                          placeholder="Buscar país o código ISO3..."
                          aria-label="Buscar país"
                          className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#121c2a] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                        />
                        <div className="max-h-44 overflow-y-auto divide-y divide-[#1a2636]">
                          {filteredCountries.slice(0, 60).map((c) => {
                            const fav = favorites.includes(c.id);
                            return (
                              <div key={c.id} className="flex items-center justify-between gap-2 py-1.5 px-1 text-xs">
                                <button
                                  type="button"
                                  onClick={() => {
                                    onUpdateParam(node.id, 'country', c.id);
                                    setShowCountries(false);
                                  }}
                                  className="text-left flex-1 truncate text-[#cbd5e1] hover:text-[#6cc9ac]"
                                >
                                  {c.name} <span className="font-mono text-[#6e88a1]">({c.id})</span>
                                </button>
                                <button
                                  type="button"
                                  aria-label={fav ? `Quitar ${c.name} de favoritos` : `Marcar ${c.name} como favorito`}
                                  onClick={() => toggleFav(c.id)}
                                  className={`p-1 ${fav ? 'text-[#facc15]' : 'text-[#6e88a1] hover:text-[#cbd5e1]'}`}
                                >
                                  <Star className="w-3.5 h-3.5" fill={fav ? 'currentColor' : 'none'} />
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                );
              }

              // Floating modal selector + alias + "+ Añadir otro indicador" for World Bank
              if (node.type === 'worldbank' && schema.key === 'indicator') {
                const specs = parseWorldBankIndicators(node.parameters);
                const countryCode = String(node.parameters.country ?? 'MEX').toUpperCase();
                const currentCountry = COUNTRIES.find((c) => c.id === countryCode);

                const commitSpecs = (next: WorldBankIndicatorSpec[]) => {
                  onUpdateParam(node.id, 'indicators', serializeWorldBankIndicators(next));
                };

                const handleSelectIndicator = (picked: { code: string; name: string }) => {
                  if (!wbModalState) return;
                  if (wbModalState.mode === 'add') {
                    const existingAliases = new Set(specs.map((s) => s.alias.toLowerCase()));
                    let alias = suggestAlias(picked.code, picked.name);
                    if (existingAliases.has(alias.toLowerCase())) {
                      let n = 2;
                      while (existingAliases.has(`${alias}_${n}`.toLowerCase())) n += 1;
                      alias = `${alias}_${n}`;
                    }
                    commitSpecs([...specs, { code: picked.code, name: picked.name, alias }]);
                  } else {
                    const idx = wbModalState.index ?? 0;
                    const next = specs.map((item, i) =>
                      i === idx
                        ? {
                            code: picked.code,
                            name: picked.name,
                            alias: suggestAlias(picked.code, picked.name),
                          }
                        : item
                    );
                    commitSpecs(next);
                  }
                };

                const handleAliasChange = (idx: number, rawAlias: string) => {
                  const next = specs.map((item, i) => (i === idx ? { ...item, alias: rawAlias } : item));
                  commitSpecs(next);
                };

                const handleAliasBlur = (idx: number) => {
                  const item = specs[idx];
                  if (!item) return;
                  const clean = sanitizeAlias(item.alias || suggestAlias(item.code, item.name), item.code);
                  if (clean !== item.alias) {
                    const next = specs.map((s, i) => (i === idx ? { ...s, alias: clean } : s));
                    commitSpecs(next);
                  }
                };

                const handleRemoveIndicator = (idx: number) => {
                  if (specs.length <= 1) return;
                  commitSpecs(specs.filter((_, i) => i !== idx));
                };

                return (
                  <div key={schema.key} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-[#98b0c7]">
                        {specs.length === 1 ? 'Indicador' : `Indicadores (${specs.length})`}
                      </span>
                      <span className="text-[11px] text-[#6e88a1]">Catálogo en vivo</span>
                    </div>

                    <div className="space-y-2.5">
                      {specs.map((spec, idx) => (
                        <div
                          key={`${idx}-${spec.code}`}
                          className="rounded-md border border-[#2b3f57] bg-[#141f2e] p-2.5 space-y-2"
                        >
                          <div className="flex items-start gap-1.5">
                            <button
                              type="button"
                              onClick={() => setWbModalState({ mode: 'replace', index: idx })}
                              aria-label={`Cambiar indicador ${spec.code}`}
                              className="flex-1 min-w-0 text-left group"
                            >
                              <div className="flex items-center gap-1.5">
                                <span className="font-mono text-xs font-semibold text-[#6cc9ac] group-hover:underline truncate">
                                  {spec.code}
                                </span>
                                <Search className="w-3 h-3 text-[#6e88a1] group-hover:text-[#6cc9ac] shrink-0" />
                              </div>
                              <div className="text-[11px] text-[#b8cce1] leading-snug line-clamp-2 mt-0.5">
                                {spec.name}
                              </div>
                            </button>
                            {specs.length > 1 && (
                              <button
                                type="button"
                                onClick={() => handleRemoveIndicator(idx)}
                                aria-label={`Quitar indicador ${spec.code}`}
                                className="p-1 rounded text-[#6e88a1] hover:text-[#f87171] hover:bg-[#2a1a1d] transition-colors shrink-0"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>

                          <label className="block space-y-1 pt-1 border-t border-[#223246]">
                            <span className="block text-[11px] text-[#8fa8c1]">Alias (columna)</span>
                            <input
                              type="text"
                              value={spec.alias}
                              onChange={(e) => handleAliasChange(idx, e.target.value)}
                              onBlur={() => handleAliasBlur(idx)}
                              placeholder="ej. pib_pc, inflacion"
                              aria-label={`Alias para ${spec.code}`}
                              className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#0d1520] text-xs font-mono text-[#e4edf5] placeholder:text-[#5d7791] focus:border-[#6cc9ac] focus:outline-none"
                            />
                          </label>
                        </div>
                      ))}
                    </div>

                    <button
                      type="button"
                      onClick={() => setWbModalState({ mode: 'add' })}
                      className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-md border border-dashed border-[#35516d] bg-[#101a28] text-xs font-medium text-[#6cc9ac] hover:border-[#6cc9ac] hover:bg-[#152536] transition-colors"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      Añadir otro indicador
                    </button>

                    {wbModalState && (
                      <WorldBankIndicatorModal
                        countryCode={countryCode}
                        countryName={currentCountry?.name ?? countryCode}
                        mode={wbModalState.mode}
                        currentCode={
                          wbModalState.mode === 'replace' && wbModalState.index !== undefined
                            ? specs[wbModalState.index]?.code
                            : undefined
                        }
                        existingCodes={specs.map((s) => s.code)}
                        onSelect={handleSelectIndicator}
                        onClose={() => setWbModalState(null)}
                      />
                    )}
                  </div>
                );
              }

              // Place Año inicial and Año final side-by-side for World Bank
              if (node.type === 'worldbank' && schema.key === 'end') {
                return null;
              }
              if (node.type === 'worldbank' && schema.key === 'start') {
                const endVal = node.parameters.end ?? 2024;
                return (
                  <div key="wb-years" className="grid grid-cols-2 gap-2">
                    <label className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">Año inicial</span>
                      <input
                        type="number"
                        value={val}
                        min={1960}
                        max={2025}
                        step={1}
                        onChange={(e) => {
                          const num = Number(e.target.value);
                          onUpdateParam(node.id, 'start', Number.isFinite(num) ? num : 2000);
                        }}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                    <label className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">Año final</span>
                      <input
                        type="number"
                        value={endVal}
                        min={1965}
                        max={2026}
                        step={1}
                        onChange={(e) => {
                          const num = Number(e.target.value);
                          onUpdateParam(node.id, 'end', Number.isFinite(num) ? num : 2024);
                        }}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                  </div>
                );
              }

              // Floating modal multi-series selector + alias + "+ Añadir otra serie" for FRED
              if (node.type === 'fred' && schema.key === 'series') {
                const specs = parseFredSeries(node.parameters);

                const commitSeries = (next: FredSeriesSpec[]) => {
                  onUpdateParam(node.id, 'series_list', serializeFredSeries(next));
                  if (next[0]) onUpdateParam(node.id, 'series', next[0].id);
                };

                const handleSelectSeries = (picked: { id: string; name: string }) => {
                  if (!fredModalState) return;
                  if (fredModalState.mode === 'add') {
                    const existingAliases = new Set(specs.map((s) => s.alias.toLowerCase()));
                    let alias = suggestFredAlias(picked.id, picked.name);
                    if (existingAliases.has(alias.toLowerCase())) {
                      let n = 2;
                      while (existingAliases.has(`${alias}_${n}`.toLowerCase())) n += 1;
                      alias = `${alias}_${n}`;
                    }
                    commitSeries([...specs, { id: picked.id, name: picked.name, alias }]);
                  } else {
                    const idx = fredModalState.index ?? 0;
                    const next = specs.map((item, i) =>
                      i === idx
                        ? {
                            id: picked.id,
                            name: picked.name,
                            alias: suggestFredAlias(picked.id, picked.name),
                          }
                        : item
                    );
                    commitSeries(next);
                  }
                };

                const handleAliasChange = (idx: number, rawAlias: string) => {
                  const next = specs.map((item, i) => (i === idx ? { ...item, alias: rawAlias } : item));
                  commitSeries(next);
                };

                const handleAliasBlur = (idx: number) => {
                  const item = specs[idx];
                  if (!item) return;
                  const clean = sanitizeAlias(item.alias || suggestFredAlias(item.id, item.name), item.id);
                  if (clean !== item.alias) {
                    const next = specs.map((s, i) => (i === idx ? { ...s, alias: clean } : s));
                    commitSeries(next);
                  }
                };

                const handleRemoveSeries = (idx: number) => {
                  if (specs.length <= 1) return;
                  commitSeries(specs.filter((_, i) => i !== idx));
                };

                return (
                  <div key={schema.key} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-[#98b0c7]">
                        {specs.length === 1 ? 'Serie FRED' : `Series FRED (${specs.length})`}
                      </span>
                      <span className="text-[11px] text-[#6e88a1]">Catálogo en vivo</span>
                    </div>

                    <div className="space-y-2.5">
                      {specs.map((spec, idx) => (
                        <div
                          key={`${idx}-${spec.id}`}
                          className="rounded-md border border-[#2b3f57] bg-[#141f2e] p-2.5 space-y-2"
                        >
                          <div className="flex items-start gap-1.5">
                            <button
                              type="button"
                              onClick={() => setFredModalState({ mode: 'replace', index: idx })}
                              aria-label={`Cambiar serie ${spec.id}`}
                              className="flex-1 min-w-0 text-left group"
                            >
                              <div className="flex items-center gap-1.5">
                                <span className="font-mono text-xs font-semibold text-[#6cc9ac] group-hover:underline truncate">
                                  {spec.id}
                                </span>
                                <Search className="w-3 h-3 text-[#6e88a1] group-hover:text-[#6cc9ac] shrink-0" />
                              </div>
                              <div className="text-[11px] text-[#b8cce1] leading-snug line-clamp-2 mt-0.5">
                                {spec.name}
                              </div>
                            </button>
                            {specs.length > 1 && (
                              <button
                                type="button"
                                onClick={() => handleRemoveSeries(idx)}
                                aria-label={`Quitar serie ${spec.id}`}
                                className="p-1 rounded text-[#6e88a1] hover:text-[#f87171] hover:bg-[#2a1a1d] transition-colors shrink-0"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>

                          <label className="block space-y-1 pt-1 border-t border-[#223246]">
                            <span className="block text-[11px] text-[#8fa8c1]">Alias (columna)</span>
                            <input
                              type="text"
                              value={spec.alias}
                              onChange={(e) => handleAliasChange(idx, e.target.value)}
                              onBlur={() => handleAliasBlur(idx)}
                              placeholder="ej. tbond_10y, desempleo"
                              aria-label={`Alias para ${spec.id}`}
                              className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#0d1520] text-xs font-mono text-[#e4edf5] placeholder:text-[#5d7791] focus:border-[#6cc9ac] focus:outline-none"
                            />
                          </label>
                        </div>
                      ))}
                    </div>

                    <button
                      type="button"
                      onClick={() => setFredModalState({ mode: 'add' })}
                      className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-md border border-dashed border-[#35516d] bg-[#101a28] text-xs font-medium text-[#6cc9ac] hover:border-[#6cc9ac] hover:bg-[#152536] transition-colors"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      Añadir otra serie
                    </button>

                    {fredModalState && (
                      <FredSeriesModal
                        mode={fredModalState.mode}
                        currentId={
                          fredModalState.mode === 'replace' && fredModalState.index !== undefined
                            ? specs[fredModalState.index]?.id
                            : undefined
                        }
                        existingIds={specs.map((s) => s.id)}
                        onSelect={handleSelectSeries}
                        onClose={() => setFredModalState(null)}
                      />
                    )}
                  </div>
                );
              }

              // Place Año inicial and Año final side-by-side for FRED
              if (node.type === 'fred' && schema.key === 'end') {
                return null;
              }
              if (node.type === 'fred' && schema.key === 'start') {
                const endVal = node.parameters.end ?? 2025;
                return (
                  <div key="fred-years" className="grid grid-cols-2 gap-2">
                    <label className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">Año inicial</span>
                      <input
                        type="number"
                        value={val}
                        min={1950}
                        max={2025}
                        step={1}
                        onChange={(e) => {
                          const num = Number(e.target.value);
                          onUpdateParam(node.id, 'start', Number.isFinite(num) ? num : 2000);
                        }}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                    <label className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">Año final</span>
                      <input
                        type="number"
                        value={endVal}
                        min={1960}
                        max={2026}
                        step={1}
                        onChange={(e) => {
                          const num = Number(e.target.value);
                          onUpdateParam(node.id, 'end', Number.isFinite(num) ? num : 2025);
                        }}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                  </div>
                );
              }

              // Floating modal multi-ticker selector + alias + "+ Añadir otro ticker" for Yahoo Finance
              if (node.type === 'yfinance' && schema.key === 'ticker') {
                const specs = parseYFinanceTickers(node.parameters);

                const commitTickers = (next: YFinanceTickerSpec[]) => {
                  onUpdateParam(node.id, 'tickers', serializeYFinanceTickers(next));
                  if (next[0]) onUpdateParam(node.id, 'ticker', next[0].ticker);
                };

                const handleSelectTicker = (picked: { ticker: string; name: string }) => {
                  if (!yfModalState) return;
                  if (yfModalState.mode === 'add') {
                    const existingAliases = new Set(specs.map((s) => s.alias.toLowerCase()));
                    let alias = suggestTickerAlias(picked.ticker, picked.name);
                    if (existingAliases.has(alias.toLowerCase())) {
                      let n = 2;
                      while (existingAliases.has(`${alias}_${n}`.toLowerCase())) n += 1;
                      alias = `${alias}_${n}`;
                    }
                    commitTickers([...specs, { ticker: picked.ticker, name: picked.name, alias }]);
                  } else {
                    const idx = yfModalState.index ?? 0;
                    const next = specs.map((item, i) =>
                      i === idx
                        ? {
                            ticker: picked.ticker,
                            name: picked.name,
                            alias: suggestTickerAlias(picked.ticker, picked.name),
                          }
                        : item
                    );
                    commitTickers(next);
                  }
                };

                const handleAliasChange = (idx: number, rawAlias: string) => {
                  const next = specs.map((item, i) => (i === idx ? { ...item, alias: rawAlias } : item));
                  commitTickers(next);
                };

                const handleAliasBlur = (idx: number) => {
                  const item = specs[idx];
                  if (!item) return;
                  const clean = sanitizeAlias(item.alias || suggestTickerAlias(item.ticker, item.name), item.ticker);
                  if (clean !== item.alias) {
                    const next = specs.map((s, i) => (i === idx ? { ...s, alias: clean } : s));
                    commitTickers(next);
                  }
                };

                const handleRemoveTicker = (idx: number) => {
                  if (specs.length <= 1) return;
                  commitTickers(specs.filter((_, i) => i !== idx));
                };

                return (
                  <div key={schema.key} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-[#98b0c7]">
                        {specs.length === 1 ? 'Ticker' : `Tickers (${specs.length})`}
                      </span>
                      <span className="text-[11px] text-[#6e88a1]">Cotizaciones en vivo</span>
                    </div>

                    <div className="space-y-2.5">
                      {specs.map((spec, idx) => (
                        <div
                          key={`${idx}-${spec.ticker}`}
                          className="rounded-md border border-[#2b3f57] bg-[#141f2e] p-2.5 space-y-2"
                        >
                          <div className="flex items-start gap-1.5">
                            <button
                              type="button"
                              onClick={() => setYfModalState({ mode: 'replace', index: idx })}
                              aria-label={`Cambiar ticker ${spec.ticker}`}
                              className="flex-1 min-w-0 text-left group"
                            >
                              <div className="flex items-center gap-1.5">
                                <span className="font-mono text-xs font-semibold text-[#6cc9ac] group-hover:underline truncate">
                                  {spec.ticker}
                                </span>
                                <Search className="w-3 h-3 text-[#6e88a1] group-hover:text-[#6cc9ac] shrink-0" />
                              </div>
                              <div className="text-[11px] text-[#b8cce1] leading-snug line-clamp-2 mt-0.5">
                                {spec.name}
                              </div>
                            </button>
                            {specs.length > 1 && (
                              <button
                                type="button"
                                onClick={() => handleRemoveTicker(idx)}
                                aria-label={`Quitar ticker ${spec.ticker}`}
                                className="p-1 rounded text-[#6e88a1] hover:text-[#f87171] hover:bg-[#2a1a1d] transition-colors shrink-0"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>

                          <label className="block space-y-1 pt-1 border-t border-[#223246]">
                            <span className="block text-[11px] text-[#8fa8c1]">Alias (columna)</span>
                            <input
                              type="text"
                              value={spec.alias}
                              onChange={(e) => handleAliasChange(idx, e.target.value)}
                              onBlur={() => handleAliasBlur(idx)}
                              placeholder="ej. sp500, aapl, btc"
                              aria-label={`Alias para ${spec.ticker}`}
                              className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#0d1520] text-xs font-mono text-[#e4edf5] placeholder:text-[#5d7791] focus:border-[#6cc9ac] focus:outline-none"
                            />
                          </label>
                        </div>
                      ))}
                    </div>

                    <button
                      type="button"
                      onClick={() => setYfModalState({ mode: 'add' })}
                      className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-md border border-dashed border-[#35516d] bg-[#101a28] text-xs font-medium text-[#6cc9ac] hover:border-[#6cc9ac] hover:bg-[#152536] transition-colors"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      Añadir otro ticker
                    </button>

                    {yfModalState && (
                      <YahooFinanceTickerModal
                        mode={yfModalState.mode}
                        currentTicker={
                          yfModalState.mode === 'replace' && yfModalState.index !== undefined
                            ? specs[yfModalState.index]?.ticker
                            : undefined
                        }
                        existingTickers={specs.map((s) => s.ticker)}
                        onSelect={handleSelectTicker}
                        onClose={() => setYfModalState(null)}
                      />
                    )}
                  </div>
                );
              }

              // Side-by-side dates for Yahoo Finance
              if (node.type === 'yfinance' && schema.key === 'end') {
                return null;
              }
              if (node.type === 'yfinance' && schema.key === 'start') {
                const endVal = String(node.parameters.end ?? new Date().toISOString().slice(0, 10));
                return (
                  <div key="yf-dates" className="grid grid-cols-2 gap-2">
                    <label className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">Fecha inicial</span>
                      <input
                        type="date"
                        value={String(val || '2022-01-01')}
                        onChange={(e) => onUpdateParam(node.id, 'start', e.target.value)}
                        className="w-full px-2 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-[11px] font-mono text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                    <label className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">Fecha final</span>
                      <input
                        type="date"
                        value={endVal}
                        onChange={(e) => onUpdateParam(node.id, 'end', e.target.value)}
                        className="w-full px-2 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-[11px] font-mono text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                  </div>
                );
              }

              // Floating modal picker for all 115 Wooldridge datasets
              if (node.type === 'wooldridge' && schema.key === 'dataset') {
                const currentId = String(val || 'wage1');
                const meta = getWooldridgeMeta(currentId) ?? WOOLDRIDGE_CATALOG[0];
                return (
                  <div key={schema.key} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-[#98b0c7]">Conjunto seleccionado</span>
                      <span className="text-[11px] text-[#6e88a1]">{WOOLDRIDGE_CATALOG.length} disponibles</span>
                    </div>
                    <div className="rounded-md border border-[#2b3f57] bg-[#141f2e] p-3 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-xs font-semibold text-[#6cc9ac]">{meta.id}</span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#0d1520] border border-[#243549] text-[#8fa8c1]">
                          {meta.chapter} · n={meta.n}
                        </span>
                      </div>
                      <div className="text-xs font-medium text-[#e4edf5]">{meta.title}</div>
                      <p className="text-[11px] text-[#98b0c7] leading-snug">{meta.description}</p>
                      <div className="text-[10px] font-mono text-[#7693b0] truncate" title={meta.columns.join(', ')}>
                        Variables clave: {meta.columns.join(', ')}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setShowWooldridgeModal(true)}
                      className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-md border border-[#35516d] bg-[#101a28] text-xs font-medium text-[#6cc9ac] hover:border-[#6cc9ac] hover:bg-[#152536] transition-colors"
                    >
                      <BookOpen className="w-3.5 h-3.5" />
                      Explorar catálogo ({WOOLDRIDGE_CATALOG.length} conjuntos)
                    </button>
                    {showWooldridgeModal && (
                      <WooldridgeDatasetModal
                        currentId={currentId}
                        onSelect={(id) => onUpdateParam(node.id, 'dataset', id)}
                        onClose={() => setShowWooldridgeModal(false)}
                      />
                    )}
                  </div>
                );
              }

              // Dynamic distribution picker, parameters, n/cols, and seed shuffle for random_gen
              if (node.type === 'random_gen') {
                const distSpec = getRandomDistSpec(String(node.parameters.distribution ?? 'normal'));

                if (schema.key === 'distribution') {
                  return (
                    <div key={schema.key} className="space-y-1.5">
                      <label className="block space-y-1">
                        <span className="block text-xs text-[#98b0c7]">Distribución de probabilidad</span>
                        <select
                          value={distSpec.id}
                          onChange={(e) => {
                            const nextSpec = getRandomDistSpec(e.target.value);
                            onUpdateParam(node.id, 'distribution', nextSpec.id);
                            onUpdateParam(node.id, 'param1', nextSpec.params[0]?.defaultValue ?? 0);
                            if (nextSpec.params[1]) {
                              onUpdateParam(node.id, 'param2', nextSpec.params[1].defaultValue);
                            }
                          }}
                          className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                        >
                          {RANDOM_DISTRIBUTIONS.map((d) => (
                            <option key={d.id} value={d.id}>
                              {d.label}
                            </option>
                          ))}
                        </select>
                      </label>
                      <div className="text-[11px] font-mono text-[#6cc9ac] bg-[#0d1520] border border-[#223246] rounded px-2.5 py-1.5">
                        {distSpec.formula}
                      </div>
                    </div>
                  );
                }

                if (schema.key === 'param1') {
                  const p1Field = distSpec.params[0];
                  if (!p1Field) return null;
                  return (
                    <label key={schema.key} className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">{p1Field.label}</span>
                      <input
                        type="number"
                        value={val === '' ? p1Field.defaultValue : val}
                        min={p1Field.min}
                        max={p1Field.max}
                        step={p1Field.step ?? 'any'}
                        onChange={(e) => {
                          const num = Number(e.target.value);
                          onUpdateParam(node.id, 'param1', Number.isFinite(num) ? num : p1Field.defaultValue);
                        }}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                  );
                }

                if (schema.key === 'param2') {
                  const p2Field = distSpec.params[1];
                  if (!p2Field) return null;
                  return (
                    <label key={schema.key} className="block space-y-1">
                      <span className="block text-xs text-[#98b0c7]">{p2Field.label}</span>
                      <input
                        type="number"
                        value={val === '' ? p2Field.defaultValue : val}
                        min={p2Field.min}
                        max={p2Field.max}
                        step={p2Field.step ?? 'any'}
                        onChange={(e) => {
                          const num = Number(e.target.value);
                          onUpdateParam(node.id, 'param2', Number.isFinite(num) ? num : p2Field.defaultValue);
                        }}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    </label>
                  );
                }

                if (schema.key === 'cols') {
                  return null;
                }

                if (schema.key === 'n') {
                  const colsVal = node.parameters.cols ?? 1;
                  return (
                    <div key="rand-n-cols" className="grid grid-cols-2 gap-2">
                      <label className="block space-y-1">
                        <span className="block text-xs text-[#98b0c7]">Observaciones (n)</span>
                        <input
                          type="number"
                          value={val}
                          min={5}
                          max={5000}
                          step={10}
                          onChange={(e) => {
                            const num = Number(e.target.value);
                            onUpdateParam(node.id, 'n', Number.isFinite(num) ? num : 200);
                          }}
                          className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                        />
                      </label>
                      <label className="block space-y-1">
                        <span className="block text-xs text-[#98b0c7]">Columnas</span>
                        <input
                          type="number"
                          value={colsVal}
                          min={1}
                          max={10}
                          step={1}
                          onChange={(e) => {
                            const num = Number(e.target.value);
                            onUpdateParam(node.id, 'cols', Number.isFinite(num) ? num : 1);
                          }}
                          className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                        />
                      </label>
                    </div>
                  );
                }

                if (schema.key === 'seed') {
                  return (
                    <div key={schema.key} className="space-y-1">
                      <span className="block text-xs text-[#98b0c7]">Semilla aleatoria</span>
                      <div className="flex items-center gap-2">
                        <input
                          type="number"
                          value={val}
                          min={1}
                          max={999999}
                          step={1}
                          onChange={(e) => {
                            const num = Number(e.target.value);
                            onUpdateParam(node.id, 'seed', Number.isFinite(num) ? num : 123);
                          }}
                          className="flex-1 px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                        />
                        <button
                          type="button"
                          onClick={() =>
                            onUpdateParam(node.id, 'seed', Math.floor(Math.random() * 99999) + 1)
                          }
                          title="Generar nueva semilla"
                          aria-label="Nueva semilla"
                          className="inline-flex items-center gap-1 px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#cbd5e1] hover:border-[#6cc9ac] hover:text-[#6cc9ac] transition-colors shrink-0"
                        >
                          <Shuffle className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                }
              }

              if (schema.type === 'select') {
                return (
                  <label key={schema.key} className="block space-y-1">
                    <span className="block text-xs text-[#98b0c7]">{schema.label}</span>
                    <select
                      value={String(val)}
                      onChange={(e) => onUpdateParam(node.id, schema.key, e.target.value)}
                      className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                    >
                      {schema.options?.map((o) => (
                        <option key={o.value} value={o.value}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </label>
                );
              }

              if (schema.type === 'column') {
                return (
                  <label key={schema.key} className="block space-y-1">
                    <span className="flex items-center justify-between gap-2 text-xs text-[#98b0c7]">
                      <span>{schema.label}</span>
                      {availableColumns.length > 0 && (
                        <span className="text-[10px] font-mono text-[#6e88a1] tabular-nums">
                          {availableColumns.length} vars
                        </span>
                      )}
                    </span>
                    {availableColumns.length > 0 ? (
                      <select
                        value={String(val)}
                        onChange={(e) => onUpdateParam(node.id, schema.key, e.target.value)}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none font-mono"
                      >
                        {!availableColumns.includes(String(val)) && val !== '' && (
                          <option value={String(val)}>{String(val)}</option>
                        )}
                        {availableColumns.map((col) => (
                          <option key={col} value={col}>
                            {col}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type="text"
                        value={String(val)}
                        onChange={(e) => onUpdateParam(node.id, schema.key, e.target.value)}
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] font-mono focus:border-[#6cc9ac] focus:outline-none"
                      />
                    )}
                  </label>
                );
              }

              if (schema.type === 'columns') {
                const selectedCols = String(val)
                  .split(',')
                  .map((s) => s.trim())
                  .filter(Boolean);
                const validSelected = availableColumns.length
                  ? selectedCols.filter((c) => availableColumns.includes(c))
                  : selectedCols;
                const yCol = String(node.parameters.y ?? '');
                const toggleCol = (col: string) => {
                  const base = validSelected;
                  const next = base.includes(col)
                    ? base.filter((c) => c !== col)
                    : [...base, col];
                  onUpdateParam(node.id, schema.key, next.join(','));
                };
                const selectAllIndicators = () => {
                  const candidates = availableColumns.filter(
                    (c) => c !== yCol && !['periodo', 'obs', 'index', 'year', 'anio'].includes(c.toLowerCase())
                  );
                  const fallback = availableColumns.filter((c) => c !== yCol);
                  const chosen = candidates.length > 0 ? candidates : fallback;
                  onUpdateParam(node.id, schema.key, chosen.join(','));
                };
                return (
                  <div key={schema.key} className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="block text-xs text-[#98b0c7]">
                        {schema.label}
                        {availableColumns.length > 0 && (
                          <span className="ml-1.5 text-[10px] font-mono text-[#6e88a1] tabular-nums">
                            ({validSelected.length}/{availableColumns.length})
                          </span>
                        )}
                      </span>
                      {availableColumns.length > 1 && (
                        <div className="flex items-center gap-2 shrink-0">
                          <button
                            type="button"
                            onClick={selectAllIndicators}
                            className="text-[11px] text-[#6cc9ac] hover:underline"
                          >
                            Usar todas
                          </button>
                          {validSelected.length > 0 && (
                            <button
                              type="button"
                              onClick={() => onUpdateParam(node.id, schema.key, '')}
                              className="text-[11px] text-[#8fa8c1] hover:text-[#e4edf5] hover:underline"
                            >
                              Limpiar
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                    {availableColumns.length > 0 ? (
                      <>
                        <div className="flex flex-wrap gap-1.5 max-h-52 overflow-y-auto pr-1">
                          {availableColumns.map((col) => {
                            const active = validSelected.includes(col);
                            const isY = schema.key === 'x_cols' && col === yCol;
                            return (
                              <button
                                key={col}
                                type="button"
                                disabled={isY}
                                onClick={() => toggleCol(col)}
                                title={isY ? 'Ya está seleccionada como variable dependiente (y)' : undefined}
                                className={`px-2 py-1 rounded text-[11px] font-mono border transition-colors ${
                                  isY
                                    ? 'border-[#1f2d3f] bg-[#0e1520] text-[#4f6780] cursor-not-allowed line-through'
                                    : active
                                      ? 'border-[#6cc9ac] bg-[#1c3a32] text-[#6cc9ac]'
                                      : 'border-[#2b3f57] bg-[#141f2e] text-[#98b0c7] hover:text-[#e4edf5]'
                                }`}
                              >
                                {col}
                              </button>
                            );
                          })}
                        </div>
                        {validSelected.length === 0 && (
                          <p className="text-[11px] text-[#8fa8c1]">
                            Al ejecutar se tomarán automáticamente las demás variables numéricas disponibles.
                          </p>
                        )}
                      </>
                    ) : (
                      <input
                        type="text"
                        value={String(val)}
                        onChange={(e) => onUpdateParam(node.id, schema.key, e.target.value)}
                        placeholder="col1, col2"
                        className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                      />
                    )}
                  </div>
                );
              }

              if (schema.type === 'number') {
                return (
                  <label key={schema.key} className="block space-y-1">
                    <span className="block text-xs text-[#98b0c7]">{schema.label}</span>
                    <input
                      type="number"
                      value={val}
                      min={schema.min}
                      max={schema.max}
                      step={schema.step ?? 'any'}
                      onChange={(e) => {
                        const num = Number(e.target.value);
                        onUpdateParam(node.id, schema.key, Number.isFinite(num) ? num : 0);
                      }}
                      className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                    />
                  </label>
                );
              }

              if (schema.type === 'color') {
                return (
                  <label key={schema.key} className="flex items-center justify-between gap-2 text-xs text-[#98b0c7]">
                    <span>{schema.label}</span>
                    <input
                      type="color"
                      value={String(val || '#6cc9ac')}
                      onChange={(e) => onUpdateParam(node.id, schema.key, e.target.value)}
                      className="w-9 h-7 rounded border border-[#2b3f57] bg-transparent cursor-pointer"
                    />
                  </label>
                );
              }

              if (schema.type === 'textarea') {
                const sheets = parseExcelSheetNames(node.parameters.excel_sheets);
                const activeSheet = String(node.parameters.sheet_name ?? sheets[0] ?? '');
                const fileName = String(node.parameters.file_name ?? '');
                const summary = summarizeTabularText(String(val));
                const canSwitchSheet = sheets.length > 1 && excelWorkbooks.has(node.id);

                return (
                  <div key={schema.key} className="space-y-2.5">
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setIsDraggingFile(true);
                      }}
                      onDragLeave={() => setIsDraggingFile(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setIsDraggingFile(false);
                        const dropped = e.dataTransfer.files?.[0];
                        if (dropped) void processImportedFile(dropped);
                      }}
                      onClick={() => fileRef.current?.click()}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          fileRef.current?.click();
                        }
                      }}
                      className={`w-full rounded-md border border-dashed px-3 py-3 text-center cursor-pointer transition-colors ${
                        isDraggingFile
                          ? 'border-[#6cc9ac] bg-[#163038]'
                          : 'border-[#35516d] bg-[#101a28] hover:border-[#6cc9ac] hover:bg-[#152536]'
                      }`}
                    >
                      <div className="flex flex-col items-center gap-1">
                        <FileSpreadsheet className="w-5 h-5 text-[#6cc9ac]" />
                        <div className="text-xs font-medium text-[#e4edf5]">
                          {fileName ? fileName : 'Importar CSV o Excel'}
                        </div>
                        <div className="text-[11px] text-[#8fa8c1]">
                          Arrastra un archivo o haz clic (.csv, .tsv, .xlsx, .xls)
                        </div>
                      </div>
                      <input
                        ref={fileRef}
                        type="file"
                        accept=".csv,.tsv,.txt,.xlsx,.xls,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,application/vnd.ms-excel"
                        onChange={handleFileUpload}
                        className="hidden"
                      />
                    </div>

                    {fileError && (
                      <div className="rounded border border-[#6e2f36] bg-[#261418] px-2.5 py-1.5 text-[11px] text-[#fca5a5]">
                        {fileError}
                      </div>
                    )}

                    {sheets.length > 1 && (
                      <label className="block space-y-1">
                        <span className="block text-xs text-[#98b0c7]">
                          Hoja de Excel ({sheets.length})
                        </span>
                        <select
                          value={activeSheet}
                          disabled={!canSwitchSheet}
                          onChange={(e) => handleSheetChange(e.target.value)}
                          className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] disabled:opacity-60 focus:border-[#6cc9ac] focus:outline-none"
                        >
                          {sheets.map((s) => (
                            <option key={s} value={s}>
                              {s}
                            </option>
                          ))}
                        </select>
                        {!canSwitchSheet && (
                          <span className="block text-[10px] text-[#6e88a1]">
                            Vuelve a cargar el archivo Excel si deseas cambiar de hoja.
                          </span>
                        )}
                      </label>
                    )}

                    <div className="flex items-center justify-between text-[11px] text-[#8fa8c1]">
                      <span>{schema.label}</span>
                      <span className="font-mono text-[#6cc9ac]">
                        {summary.rows} filas · {summary.cols} cols
                      </span>
                    </div>

                    <textarea
                      rows={5}
                      value={String(val)}
                      onChange={(e) => onUpdateParam(node.id, schema.key, e.target.value)}
                      placeholder={schema.placeholder}
                      className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#0d1520] text-[11px] font-mono text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                    />
                  </div>
                );
              }

              return (
                <label key={schema.key} className="block space-y-1">
                  <span className="block text-xs text-[#98b0c7]">{schema.label}</span>
                  <input
                    type="text"
                    value={String(val)}
                    placeholder={schema.placeholder}
                    onChange={(e) => onUpdateParam(node.id, schema.key, e.target.value)}
                    className="w-full px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                  />
                </label>
              );
            })}
          </div>
        )}

        {/* Inline Error or Output preview */}
        {result?.status === 'failed' && (
          <div className="p-3 rounded-md border border-[#6e2f36] bg-[#261418] text-xs text-[#fca5a5] leading-relaxed">
            <strong className="block mb-1 font-medium">Error en este nodo</strong>
            {result.error}
          </div>
        )}

        {result?.output && (
          <div className="pt-4 border-t border-[#243549] space-y-2">
            <h3 className="text-xs font-semibold text-[#cbd5e1]">Vista rápida de salida</h3>
            <ResultView output={result.output} compact />
          </div>
        )}

        {/* Next step suggestions */}
        {suggestions.length > 0 && primaryOutPort && (
          <div className="pt-4 border-t border-[#243549] space-y-2">
            <h3 className="text-xs font-semibold text-[#cbd5e1]">Conectar siguiente herramienta</h3>
            <div className="grid grid-cols-1 gap-1.5">
              {suggestions.map(({ tool, targetPort }) => (
                <button
                  key={tool.kind}
                  type="button"
                  onClick={() => onAddConnectedTool(node.id, primaryOutPort, tool.kind, targetPort)}
                  className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-md border border-[#243549] bg-[#141f2e] text-left hover:border-[#6cc9ac] transition-colors"
                >
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-[#e4edf5] truncate">{tool.label}</div>
                    <div className="text-[11px] text-[#6e88a1] truncate">{tool.detail}</div>
                  </div>
                  <Plus className="w-3.5 h-3.5 text-[#6cc9ac] shrink-0" />
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
