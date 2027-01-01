import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  BookOpen,
  Check,
  ChevronLeft,
  ChevronRight,
  Search,
  X,
} from 'lucide-react';
import {
  WOOLDRIDGE_CATALOG,
  WOOLDRIDGE_CATEGORIES,
} from '../engine/wooldridgeCatalog';

interface WooldridgeDatasetModalProps {
  currentId: string;
  onSelect: (id: string) => void;
  onClose: () => void;
}

const PER_PAGE = 10;

export function WooldridgeDatasetModal({
  currentId,
  onSelect,
  onClose,
}: WooldridgeDatasetModalProps) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('');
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

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    return WOOLDRIDGE_CATALOG.filter((d) => {
      if (category && d.category !== category) return false;
      if (!q) return true;
      return (
        d.id.toLowerCase().includes(q) ||
        d.title.toLowerCase().includes(q) ||
        d.description.toLowerCase().includes(q) ||
        d.category.toLowerCase().includes(q) ||
        d.chapter.toLowerCase().includes(q) ||
        d.columns.some((c) => c.toLowerCase().includes(q))
      );
    });
  }, [query, category]);

  const total = matches.length;
  const totalPages = Math.max(1, Math.ceil(total / PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const pageItems = matches.slice((safePage - 1) * PER_PAGE, safePage * PER_PAGE);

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
        aria-label="Catálogo de conjuntos Wooldridge"
        className="w-full max-w-2xl max-h-[85vh] flex flex-col rounded-xl border border-[#2f455e] bg-[#101824] shadow-2xl overflow-hidden"
      >
        <header className="flex items-start justify-between gap-3 px-5 py-4 border-b border-[#243549] bg-[#0d1520]">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="p-2 rounded-lg bg-[#162738] text-[#6cc9ac] border border-[#264156] shrink-0">
              <BookOpen className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-[#e4edf5]">
                Conjuntos de datos Wooldridge ({WOOLDRIDGE_CATALOG.length})
              </h2>
              <p className="text-xs text-[#8fa8c1] truncate">
                Busca por nombre, capítulo, variable o tema econométrico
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
              placeholder="Buscar wage1, hprice1, card, phillips, DiD, lwage..."
              className="w-full pl-9 pr-3 py-2 rounded-lg border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] placeholder:text-[#6e88a1] focus:border-[#6cc9ac] focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                setCategory('');
                setPage(1);
              }}
              className={`px-2 py-1 rounded text-[11px] border transition-colors ${
                category === ''
                  ? 'border-[#6cc9ac] bg-[#1c3a32] text-[#6cc9ac] font-medium'
                  : 'border-[#243549] bg-[#131d2b] text-[#98b0c7] hover:text-[#e4edf5]'
              }`}
            >
              Todos ({WOOLDRIDGE_CATALOG.length})
            </button>
            {WOOLDRIDGE_CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => {
                  setCategory(cat);
                  setPage(1);
                }}
                className={`px-2 py-1 rounded text-[11px] border transition-colors ${
                  category === cat
                    ? 'border-[#6cc9ac] bg-[#1c3a32] text-[#6cc9ac] font-medium'
                    : 'border-[#243549] bg-[#131d2b] text-[#98b0c7] hover:text-[#e4edf5]'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto divide-y divide-[#1a2636]">
          {pageItems.length === 0 ? (
            <div className="p-8 text-center text-xs text-[#8fa8c1]">
              No hay conjuntos que coincidan con «{query}».
            </div>
          ) : (
            pageItems.map((d) => {
              const active = d.id === currentId;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => {
                    onSelect(d.id);
                    onClose();
                  }}
                  className={`w-full px-5 py-3 text-left flex items-start justify-between gap-3 hover:bg-[#162233] transition-colors ${
                    active ? 'bg-[#132229]' : ''
                  }`}
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-[#6cc9ac]">{d.id}</span>
                      <span className="text-xs font-medium text-[#e4edf5]">{d.title}</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#182536] text-[#8fa8c1] border border-[#243549]">
                        {d.category} · {d.chapter}
                      </span>
                      <span className="text-[10px] font-mono text-[#6e88a1] tabular-nums">n={d.n}</span>
                    </div>
                    <p className="text-[11px] text-[#98b0c7] leading-snug">{d.description}</p>
                    <div className="text-[10px] font-mono text-[#6e88a1] truncate">
                      Variables: {d.columns.join(', ')}
                    </div>
                  </div>
                  <div className="shrink-0 text-[11px] font-medium text-[#6cc9ac] inline-flex items-center gap-1 pt-0.5">
                    {active ? (
                      <>
                        <Check className="w-3.5 h-3.5" />
                        Actual
                      </>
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
            {total} conjunto{total === 1 ? '' : 's'} · Página {safePage} de {totalPages}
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
