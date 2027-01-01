import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Landmark,
  Plus,
  Search,
  X,
} from 'lucide-react';
import { FRED_GROUPS, FRED_ITEMS } from '../engine/fred';

interface FredSeriesModalProps {
  mode: 'replace' | 'add';
  currentId?: string;
  existingIds: string[];
  onSelect: (item: { id: string; name: string }) => void;
  onClose: () => void;
}

const PER_PAGE = 12;

export function FredSeriesModal({
  mode,
  currentId,
  existingIds,
  onSelect,
  onClose,
}: FredSeriesModalProps) {
  const [query, setQuery] = useState('');
  const [group, setGroup] = useState('');
  const [page, setPage] = useState(1);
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
    () => new Set(existingIds.map((t) => t.toUpperCase())),
    [existingIds]
  );

  const groupEntries = useMemo(() => Object.entries(FRED_GROUPS), []);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    return FRED_ITEMS.filter((item) => {
      if (group && item.group !== group) return false;
      if (!q) return true;
      return (
        item.id.toLowerCase().includes(q) ||
        item.title.toLowerCase().includes(q) ||
        (item.title_en ?? '').toLowerCase().includes(q) ||
        item.alias.toLowerCase().includes(q) ||
        item.units.toLowerCase().includes(q) ||
        (FRED_GROUPS[item.group] ?? '').toLowerCase().includes(q)
      );
    });
  }, [query, group]);

  const total = matches.length;
  const totalPages = Math.max(1, Math.ceil(total / PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const pageItems = matches.slice((safePage - 1) * PER_PAGE, safePage * PER_PAGE);

  const manualId = query.trim().toUpperCase().replace(/[^A-Z0-9_]/g, '');
  const canAddManual =
    manualId.length >= 2 &&
    manualId.length <= 32 &&
    !FRED_ITEMS.some((i) => i.id.toUpperCase() === manualId);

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
        aria-label="Catálogo de series FRED"
        className="w-full max-w-2xl max-h-[85vh] flex flex-col rounded-xl border border-[#2f455e] bg-[#101824] shadow-2xl overflow-hidden"
      >
        <header className="flex items-start justify-between gap-3 px-5 py-4 border-b border-[#243549] bg-[#0d1520]">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="p-2 rounded-lg bg-[#162738] text-[#6cc9ac] border border-[#264156] shrink-0">
              <Landmark className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-[#e4edf5]">
                {mode === 'add' ? 'Añadir serie FRED' : 'Seleccionar serie FRED'} ({FRED_ITEMS.length})
              </h2>
              <p className="text-xs text-[#8fa8c1] truncate">
                Busca por clave (DGS10, UNRATE, CPIAUCSL...), tema, país o agrega cualquier ID válido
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

        <div className="px-5 py-3 border-b border-[#243549] space-y-2.5 bg-[#101824]">
          <div className="relative">
            <Search className="w-4 h-4 text-[#6e88a1] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Buscar DGS10, inflación, desempleo, PIB, México, S&P..."
              aria-label="Buscar serie FRED"
              className="w-full pl-9 pr-8 py-2 rounded-md border border-[#2b3f57] bg-[#0d1520] text-xs text-[#e4edf5] placeholder:text-[#5d7791] focus:border-[#6cc9ac] focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => {
                  setQuery('');
                  setPage(1);
                }}
                aria-label="Limpiar búsqueda"
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#6e88a1] hover:text-white"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <div className="flex flex-wrap gap-1.5 max-h-20 overflow-y-auto">
            <button
              type="button"
              onClick={() => {
                setGroup('');
                setPage(1);
              }}
              className={`px-2 py-1 rounded text-[11px] border transition-colors ${
                group === ''
                  ? 'border-[#6cc9ac] bg-[#1c3a32] text-[#6cc9ac]'
                  : 'border-[#243549] bg-[#141f2e] text-[#98b0c7] hover:text-[#e4edf5]'
              }`}
            >
              Todas
            </button>
            {groupEntries.map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => {
                  setGroup(key);
                  setPage(1);
                }}
                className={`px-2 py-1 rounded text-[11px] border transition-colors ${
                  group === key
                    ? 'border-[#6cc9ac] bg-[#1c3a32] text-[#6cc9ac]'
                    : 'border-[#243549] bg-[#141f2e] text-[#98b0c7] hover:text-[#e4edf5]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {canAddManual && (
            <button
              type="button"
              onClick={() => {
                onSelect({ id: manualId, name: manualId });
                onClose();
              }}
              className="w-full flex items-center justify-between gap-2 px-3 py-2 rounded-md border border-dashed border-[#35516d] bg-[#132234] text-xs text-[#6cc9ac] hover:border-[#6cc9ac] transition-colors"
            >
              <span className="inline-flex items-center gap-1.5 truncate">
                <Plus className="w-3.5 h-3.5 shrink-0" />
                Usar clave personalizada <strong className="font-mono">{manualId}</strong>
              </span>
              <span className="text-[10px] text-[#8fa8c1] shrink-0">Directo desde FRED</span>
            </button>
          )}
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-3 divide-y divide-[#1b293b]">
          {pageItems.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#8fa8c1]">
              No se encontraron series en el catálogo local para &ldquo;{query}&rdquo;.
              {canAddManual && ' Usa el botón superior para consultar la clave directamente en FRED.'}
            </div>
          ) : (
            pageItems.map((item) => {
              const isCurrent = currentId?.toUpperCase() === item.id.toUpperCase();
              const isAlreadyAdded = mode === 'add' && existingSet.has(item.id.toUpperCase());
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelect({ id: item.id, name: item.title });
                    onClose();
                  }}
                  className={`w-full text-left py-2.5 px-2.5 rounded-md transition-colors flex items-start justify-between gap-3 ${
                    isCurrent ? 'bg-[#173035]' : 'hover:bg-[#162233]'
                  }`}
                >
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-[#6cc9ac]">
                        {item.id}
                      </span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#0d1520] border border-[#243549] text-[#8fa8c1]">
                        {FRED_GROUPS[item.group] ?? item.group}
                      </span>
                      <span className="text-[10px] text-[#6e88a1]">
                        {item.frequency} · {item.units}
                      </span>
                    </div>
                    <div className="text-xs text-[#e4edf5] leading-snug">{item.title}</div>
                  </div>
                  {(isCurrent || isAlreadyAdded) && (
                    <span className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-[#1c3a32] text-[#6cc9ac] border border-[#2f6656] shrink-0">
                      <Check className="w-3 h-3" />
                      {isCurrent ? 'Actual' : 'Agregada'}
                    </span>
                  )}
                </button>
              );
            })
          )}
        </div>

        <footer className="flex items-center justify-between gap-2 px-5 py-3 border-t border-[#243549] bg-[#0d1520] text-xs text-[#8fa8c1]">
          <span>
            {total} {total === 1 ? 'serie' : 'series'} · Página {safePage} de {totalPages}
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
