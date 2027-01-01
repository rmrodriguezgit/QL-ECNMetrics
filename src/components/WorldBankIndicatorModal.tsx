import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Globe,
  LoaderCircle,
  Search,
  X,
} from 'lucide-react';
import { WorldBankIndicatorItem, WorldBankTopic } from '../engine/worldbank';

interface AvailabilityEntry {
  year: string;
  value: number;
}

interface WorldBankIndicatorModalProps {
  countryCode: string;
  countryName: string;
  mode: 'replace' | 'add';
  currentCode?: string;
  existingCodes: string[];
  onSelect: (item: { code: string; name: string }) => void;
  onClose: () => void;
}

const PER_PAGE = 12;

function formatLatestValue(val: number): string {
  const abs = Math.abs(val);
  if (abs >= 1_000_000_000) return `${(val / 1_000_000_000).toFixed(2)}B`;
  if (abs >= 1_000_000) return `${(val / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return val.toLocaleString('es-MX', { maximumFractionDigits: 1 });
  if (abs >= 10) return val.toFixed(2);
  return val.toFixed(3);
}

export function WorldBankIndicatorModal({
  countryCode,
  countryName,
  mode,
  currentCode,
  existingCodes,
  onSelect,
  onClose,
}: WorldBankIndicatorModalProps) {
  const [query, setQuery] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [topic, setTopic] = useState('');
  const [scope, setScope] = useState<'wdi' | 'all'>('wdi');
  const [page, setPage] = useState(1);

  const [items, setItems] = useState<WorldBankIndicatorItem[]>([]);
  const [topics, setTopics] = useState<WorldBankTopic[]>([]);
  const [total, setTotal] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [availability, setAvailability] = useState<Record<string, AvailabilityEntry | null>>({});
  const [availLoading, setAvailLoading] = useState(false);

  const inputRef = useRef<HTMLInputElement>(null);

  // Focus search input & handle Escape key
  useEffect(() => {
    inputRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  // Debounce search text and reset to page 1
  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedQuery(query.trim());
      setPage(1);
    }, 220);
    return () => clearTimeout(t);
  }, [query]);

  // Fetch paginated indicator catalog
  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams({
          country: countryCode,
          q: debouncedQuery,
          topic,
          scope,
          page: String(page),
          perPage: String(PER_PAGE),
        });
        const res = await fetch(`/api/worldbank/indicators?${params.toString()}`);
        const data = await res.json().catch(() => ({}));
        if (cancelled) return;
        if (!res.ok) {
          throw new Error(data.error || `Error HTTP ${res.status} al consultar el catálogo.`);
        }
        setItems(Array.isArray(data.items) ? data.items : []);
        if (Array.isArray(data.topics) && data.topics.length > 0) {
          setTopics(data.topics);
        }
        setTotal(Number(data.total || 0));
        setTotalPages(Math.max(1, Number(data.totalPages || 1)));
        if (Number(data.page) && Number(data.page) !== page) {
          setPage(Number(data.page));
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'No se pudo cargar el listado de indicadores.');
          setItems([]);
          setTotal(0);
          setTotalPages(1);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [countryCode, debouncedQuery, topic, scope, page]);

  // Non-blocking latest-value availability check per country for visible page
  useEffect(() => {
    if (items.length === 0) return;
    let cancelled = false;
    const ids = items.map((i) => i.id).join(';');
    const loadAvail = async () => {
      setAvailLoading(true);
      try {
        const params = new URLSearchParams({ country: countryCode, indicators: ids });
        const res = await fetch(`/api/worldbank/availability?${params.toString()}`);
        if (!res.ok || cancelled) return;
        const payload = await res.json();
        if (!cancelled && payload?.data && typeof payload.data === 'object') {
          setAvailability((prev) => ({ ...prev, ...payload.data }));
        }
      } catch {
        // Silently ignore availability errors so selection always stays fast
      } finally {
        if (!cancelled) setAvailLoading(false);
      }
    };
    loadAvail();
    return () => {
      cancelled = true;
    };
  }, [countryCode, items]);

  const startIdx = total === 0 ? 0 : (page - 1) * PER_PAGE + 1;
  const endIdx = Math.min(total, page * PER_PAGE);
  const existingSet = new Set(existingCodes.map((c) => c.toUpperCase()));

  const modal = (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={mode === 'add' ? 'Añadir indicador del Banco Mundial' : 'Seleccionar indicador del Banco Mundial'}
        className="w-full max-w-3xl max-h-[86vh] flex flex-col rounded-xl border border-[#2d445f] bg-[#101824] shadow-2xl overflow-hidden"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 px-5 py-4 border-b border-[#243549] bg-[#0d1520] shrink-0">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-[#6cc9ac]">
              <Globe className="w-4 h-4 shrink-0" />
              <h2 className="text-sm font-semibold text-[#e4edf5] truncate">
                {mode === 'add' ? 'Añadir indicador del Banco Mundial' : 'Seleccionar indicador del Banco Mundial'}
              </h2>
            </div>
            <p className="mt-1 text-xs text-[#8fa8c1]">
              País activo:{' '}
              <span className="text-[#e4edf5] font-medium">{countryName}</span>{' '}
              <span className="font-mono text-[#6cc9ac]">({countryCode})</span>
              {' · '}
              Se muestra el último dato disponible para este país cuando existe en WDI.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar selector de indicadores"
            className="p-1.5 rounded-md text-[#8fa8c1] hover:text-[#e4edf5] hover:bg-[#1a2636] transition-colors shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Search & Filters */}
        <div className="px-5 py-3 border-b border-[#243549] bg-[#121c2a] space-y-2.5 shrink-0">
          <div className="flex flex-col sm:flex-row gap-2">
            <div className="relative flex-1">
              <Search className="w-3.5 h-3.5 text-[#6e88a1] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Buscar por código o nombre: inflación, PIB, FP.CPI, desempleo..."
                aria-label="Buscar indicador del Banco Mundial"
                className="w-full pl-8 pr-8 py-2 rounded-md border border-[#2b3f57] bg-[#0d1520] text-xs text-[#e4edf5] placeholder:text-[#5d7791] focus:border-[#6cc9ac] focus:outline-none"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery('')}
                  aria-label="Limpiar búsqueda"
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#6e88a1] hover:text-[#e4edf5]"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            <select
              value={topic}
              onChange={(e) => {
                setTopic(e.target.value);
                setPage(1);
              }}
              aria-label="Filtrar por tema"
              className="sm:w-52 px-2.5 py-2 rounded-md border border-[#2b3f57] bg-[#0d1520] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
            >
              <option value="">Todos los temas</option>
              {topics.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#8fa8c1]">
            <div className="inline-flex rounded-md border border-[#2b3f57] bg-[#0d1520] overflow-hidden">
              <button
                type="button"
                onClick={() => {
                  setScope('wdi');
                  setPage(1);
                }}
                className={`px-2.5 py-1 transition-colors ${
                  scope === 'wdi'
                    ? 'bg-[#1c3a32] text-[#6cc9ac] font-medium'
                    : 'text-[#8fa8c1] hover:text-[#e4edf5]'
                }`}
              >
                WDI (1,498)
              </button>
              <button
                type="button"
                onClick={() => {
                  setScope('all');
                  setPage(1);
                }}
                className={`px-2.5 py-1 border-l border-[#2b3f57] transition-colors ${
                  scope === 'all'
                    ? 'bg-[#1c3a32] text-[#6cc9ac] font-medium'
                    : 'text-[#8fa8c1] hover:text-[#e4edf5]'
                }`}
              >
                Catálogo completo
              </button>
            </div>

            <span>
              {scope === 'all' && debouncedQuery
                ? 'La búsqueda por texto recorre WDI; si escribes un código exacto se busca en todo el Banco Mundial.'
                : `Mostrando ${total === 0 ? 0 : `${startIdx}–${endIdx}`} de ${total.toLocaleString('es-MX')} indicadores`}
            </span>
          </div>
        </div>

        {/* Paginated list */}
        <div className="flex-1 overflow-y-auto divide-y divide-[#1c2a3c]">
          {loading ? (
            <div className="py-16 flex flex-col items-center justify-center gap-2 text-xs text-[#8fa8c1]">
              <LoaderCircle className="w-5 h-5 animate-spin text-[#6cc9ac]" />
              <span>Consultando indicadores del Banco Mundial…</span>
            </div>
          ) : error ? (
            <div className="m-5 p-4 rounded-lg border border-[#6e2f36] bg-[#261418] text-xs text-[#fca5a5]">
              {error}
            </div>
          ) : items.length === 0 ? (
            <div className="py-14 px-6 text-center space-y-1.5">
              <p className="text-sm font-medium text-[#e4edf5]">Sin coincidencias</p>
              <p className="text-xs text-[#8fa8c1]">
                Prueba otro término en español (ej. «inflación», «PIB», «pobreza») o escribe el código exacto del indicador.
              </p>
            </div>
          ) : (
            items.map((item) => {
              const upper = item.id.toUpperCase();
              const isCurrent = mode === 'replace' && currentCode?.toUpperCase() === upper;
              const isAdded = existingSet.has(upper) && !isCurrent;
              const availKnown = Object.prototype.hasOwnProperty.call(availability, item.id);
              const avail = availability[item.id];
              const topicLabel = item.topics[0]?.name;

              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelect({ code: item.id, name: item.name });
                    onClose();
                  }}
                  className={`w-full text-left px-5 py-3 flex items-start justify-between gap-4 transition-colors ${
                    isCurrent
                      ? 'bg-[#152d2a] hover:bg-[#193531]'
                      : 'hover:bg-[#162233]'
                  }`}
                >
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                      <span className="font-mono text-xs font-medium text-[#6cc9ac]">{item.id}</span>
                      {topicLabel && (
                        <span className="text-[11px] text-[#7c97b3] truncate">{topicLabel}</span>
                      )}
                      {isCurrent && (
                        <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-[#6cc9ac]">
                          <Check className="w-3 h-3" />
                          Actual
                        </span>
                      )}
                      {isAdded && (
                        <span className="text-[10px] font-medium text-[#98b0c7]">
                          · Ya seleccionado
                        </span>
                      )}
                    </div>
                    <div className="text-xs font-medium text-[#e4edf5] leading-snug">{item.name}</div>
                    {item.sourceNote && (
                      <div className="text-[11px] text-[#7792ad] line-clamp-1">{item.sourceNote}</div>
                    )}
                  </div>

                  <div className="shrink-0 text-right space-y-1 min-w-[96px]">
                    <div className="text-[11px] font-mono tabular-nums text-[#cbd5e1]">
                      {availKnown ? (
                        avail ? (
                          <span>
                            <span className="text-[#7c97b3]">{avail.year}:</span>{' '}
                            <span className="text-[#e4edf5]">{formatLatestValue(avail.value)}</span>
                          </span>
                        ) : (
                          <span className="text-[#5d7791] font-sans">Sin dato en {countryCode}</span>
                        )
                      ) : availLoading ? (
                        <span className="text-[#5d7791] font-sans">Consultando…</span>
                      ) : (
                        <span className="text-[#5d7791] font-sans">—</span>
                      )}
                    </div>
                    <div className="text-[11px] font-medium text-[#6cc9ac]">
                      {isCurrent ? 'Seleccionado' : mode === 'add' ? 'Añadir →' : 'Elegir →'}
                    </div>
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Footer Pagination */}
        <div className="px-5 py-3 border-t border-[#243549] bg-[#0d1520] flex items-center justify-between gap-3 shrink-0">
          <span className="text-xs text-[#8fa8c1] tabular-nums">
            Página <span className="text-[#e4edf5] font-medium">{page}</span> de{' '}
            <span className="text-[#e4edf5] font-medium">{totalPages.toLocaleString('es-MX')}</span>
          </span>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page <= 1 || loading}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] hover:border-[#6cc9ac] disabled:opacity-40 disabled:hover:border-[#2b3f57] transition-colors"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              Anterior
            </button>
            <button
              type="button"
              disabled={page >= totalPages || loading}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] hover:border-[#6cc9ac] disabled:opacity-40 disabled:hover:border-[#2b3f57] transition-colors"
            >
              Siguiente
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );

  return createPortal(modal, document.body);
}
