import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  LoaderCircle,
  Plus,
  Search,
  TrendingUp,
  X,
} from 'lucide-react';
import {
  YFINANCE_CATALOG,
  YFINANCE_GROUPS,
  YFinanceCatalogItem,
} from '../engine/yfinance';

interface LiveSearchItem {
  ticker: string;
  name: string;
  group: string;
  exchange?: string;
}

interface YahooFinanceTickerModalProps {
  mode: 'replace' | 'add';
  currentTicker?: string;
  existingTickers: string[];
  onSelect: (item: { ticker: string; name: string }) => void;
  onClose: () => void;
}

const PER_PAGE = 12;

export function YahooFinanceTickerModal({
  mode,
  currentTicker,
  existingTickers,
  onSelect,
  onClose,
}: YahooFinanceTickerModalProps) {
  const [query, setQuery] = useState('');
  const [group, setGroup] = useState('');
  const [page, setPage] = useState(1);
  const [liveItems, setLiveItems] = useState<LiveSearchItem[]>([]);
  const [liveLoading, setLiveLoading] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const existingSet = useMemo(
    () => new Set(existingTickers.map((t) => t.toUpperCase())),
    [existingTickers]
  );

  // Instant filter across curated local catalog
  const localMatches = useMemo(() => {
    const q = query.trim().toLowerCase();
    return YFINANCE_CATALOG.filter((item) => {
      if (group && item.group !== group) return false;
      if (!q) return true;
      return (
        item.ticker.toLowerCase().includes(q) ||
        item.name.toLowerCase().includes(q) ||
        item.alias.toLowerCase().includes(q) ||
        item.group.toLowerCase().includes(q)
      );
    });
  }, [query, group]);

  // Debounced live search on Yahoo Finance for arbitrary tickers
  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) {
      setLiveItems([]);
      setLiveError(null);
      setLiveLoading(false);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(async () => {
      setLiveLoading(true);
      setLiveError(null);
      try {
        const res = await fetch(`/api/yfinance/search?q=${encodeURIComponent(q)}`);
        const data = await res.json().catch(() => ({}));
        if (cancelled) return;
        if (!res.ok) {
          throw new Error(data.error || `Error HTTP ${res.status}`);
        }
        setLiveItems(Array.isArray(data.items) ? data.items : []);
      } catch (err) {
        if (!cancelled) {
          setLiveItems([]);
          setLiveError(err instanceof Error ? err.message : 'Sin resultados en vivo.');
        }
      } finally {
        if (!cancelled) setLiveLoading(false);
      }
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [query]);

  // Merge local + live matches when searching (no duplicate tickers)
  const combinedItems: (YFinanceCatalogItem & { exchange?: string; isLive?: boolean })[] = useMemo(() => {
    const seen = new Set<string>();
    const out: (YFinanceCatalogItem & { exchange?: string; isLive?: boolean })[] = [];
    for (const item of localMatches) {
      const k = item.ticker.toUpperCase();
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(item);
    }
    if (query.trim().length >= 2 && !group) {
      for (const live of liveItems) {
        const k = live.ticker.toUpperCase();
        if (seen.has(k)) continue;
        seen.add(k);
        out.push({
          ticker: k,
          alias: k.toLowerCase(),
          name: live.name,
          group: live.group,
          exchange: live.exchange,
          isLive: true,
        });
      }
    }
    return out;
  }, [localMatches, liveItems, query, group]);

  const total = combinedItems.length;
  const totalPages = Math.max(1, Math.ceil(total / PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const pageItems = combinedItems.slice((safePage - 1) * PER_PAGE, safePage * PER_PAGE);

  const manualTicker = query.trim().toUpperCase().replace(/[^A-Za-z0-9.^=_-]/g, '');
  const showManualAdd =
    manualTicker.length >= 1 &&
    manualTicker.length <= 20 &&
    !combinedItems.some((i) => i.ticker.toUpperCase() === manualTicker);

  return createPortal(
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={mode === 'add' ? 'Añadir ticker de Yahoo Finance' : 'Seleccionar ticker de Yahoo Finance'}
        className="w-full max-w-2xl max-h-[85vh] flex flex-col rounded-xl border border-[#2f455e] bg-[#101824] shadow-2xl overflow-hidden"
      >
        <header className="flex items-start justify-between gap-3 px-5 py-4 border-b border-[#243549] bg-[#0d1520]">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="p-2 rounded-lg bg-[#162738] text-[#6cc9ac] border border-[#264156] shrink-0">
              <TrendingUp className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-[#e4edf5]">
                {mode === 'add' ? 'Añadir ticker de Yahoo Finance' : 'Seleccionar ticker de Yahoo Finance'}
              </h2>
              <p className="text-xs text-[#8fa8c1] truncate">
                Catálogo curado ({YFINANCE_CATALOG.length} activos) + búsqueda en vivo en Yahoo Finance
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar ventana"
            className="p-1.5 rounded-md text-[#8fa8c1] hover:text-white hover:bg-[#1e2d42] transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </header>

        <div className="p-4 border-b border-[#1c2b3d] space-y-2.5 bg-[#0f1723]">
          <div className="relative">
            <Search className="w-4 h-4 text-[#6e88a1] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              ref={inputRef}
              type="search"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Buscar ^GSPC, AAPL, WALMEX.MX, BTC-USD, MXN=X, petróleo..."
              className="w-full pl-9 pr-9 py-2 rounded-lg border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] placeholder:text-[#6e88a1] focus:border-[#6cc9ac] focus:outline-none"
            />
            {liveLoading && (
              <LoaderCircle className="w-3.5 h-3.5 text-[#6cc9ac] animate-spin absolute right-3 top-1/2 -translate-y-1/2" />
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                setGroup('');
                setPage(1);
              }}
              className={`px-2 py-1 rounded text-[11px] border transition-colors ${
                group === ''
                  ? 'border-[#6cc9ac] bg-[#1c3a32] text-[#6cc9ac] font-medium'
                  : 'border-[#243549] bg-[#131d2b] text-[#98b0c7] hover:text-[#e4edf5]'
              }`}
            >
              Todos
            </button>
            {YFINANCE_GROUPS.map((g) => (
              <button
                key={g}
                type="button"
                onClick={() => {
                  setGroup(g);
                  setPage(1);
                }}
                className={`px-2 py-1 rounded text-[11px] border transition-colors ${
                  group === g
                    ? 'border-[#6cc9ac] bg-[#1c3a32] text-[#6cc9ac] font-medium'
                    : 'border-[#243549] bg-[#131d2b] text-[#98b0c7] hover:text-[#e4edf5]'
                }`}
              >
                {g}
              </button>
            ))}
          </div>

          {showManualAdd && (
            <button
              type="button"
              onClick={() => {
                onSelect({ ticker: manualTicker, name: manualTicker });
                onClose();
              }}
              className="w-full flex items-center justify-between gap-2 px-3 py-2 rounded-md border border-dashed border-[#3b6e61] bg-[#122423] text-xs text-[#6cc9ac] hover:border-[#6cc9ac] transition-colors"
            >
              <span className="inline-flex items-center gap-1.5 font-mono font-semibold">
                <Plus className="w-3.5 h-3.5" />
                Usar ticker manual: {manualTicker}
              </span>
              <span className="text-[11px]">Elegir →</span>
            </button>
          )}
        </div>

        <div className="flex-1 overflow-y-auto divide-y divide-[#1a2636]">
          {pageItems.length === 0 ? (
            <div className="p-8 text-center text-xs text-[#8fa8c1] space-y-1">
              <p>No se encontraron activos para «{query}».</p>
              {liveError && <p className="text-[#f59e0b]">{liveError}</p>}
            </div>
          ) : (
            pageItems.map((item) => {
              const isCurrent = currentTicker?.toUpperCase() === item.ticker.toUpperCase();
              const isAlreadyAdded = existingSet.has(item.ticker.toUpperCase());
              return (
                <button
                  key={item.ticker}
                  type="button"
                  onClick={() => {
                    onSelect({ ticker: item.ticker, name: item.name });
                    onClose();
                  }}
                  className="w-full px-5 py-2.5 text-left flex items-center justify-between gap-3 hover:bg-[#162233] transition-colors"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-[#6cc9ac]">{item.ticker}</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#182536] text-[#8fa8c1] border border-[#243549]">
                        {item.group}
                      </span>
                      {item.isLive && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#1a2b25] text-[#6cc9ac] border border-[#285042]">
                          En vivo{item.exchange ? ` · ${item.exchange}` : ''}
                        </span>
                      )}
                      {isAlreadyAdded && !isCurrent && (
                        <span className="text-[10px] text-[#facc15]">Ya añadido</span>
                      )}
                    </div>
                    <div className="text-xs text-[#cbd5e1] truncate mt-0.5">{item.name}</div>
                  </div>
                  <div className="shrink-0 text-[11px] font-medium text-[#6cc9ac] inline-flex items-center gap-1">
                    {isCurrent ? (
                      <>
                        <Check className="w-3.5 h-3.5" />
                        Actual
                      </>
                    ) : mode === 'add' ? (
                      'Añadir →'
                    ) : (
                      'Elegir →'
                    )}
                  </div>
                </button>
              );
            })
          )}
        </div>

        <footer className="flex items-center justify-between gap-3 px-5 py-2.5 border-t border-[#243549] bg-[#0d1520] text-xs text-[#8fa8c1]">
          <span className="tabular-nums">
            {total} resultado{total === 1 ? '' : 's'} · Página {safePage} de {totalPages}
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              aria-label="Página anterior"
              className="p-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-[#cbd5e1] disabled:opacity-40 hover:border-[#6cc9ac]"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              aria-label="Página siguiente"
              className="p-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-[#cbd5e1] disabled:opacity-40 hover:border-[#6cc9ac]"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </footer>
      </div>
    </div>,
    document.body
  );
}
