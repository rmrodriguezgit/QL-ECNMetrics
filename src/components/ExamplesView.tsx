import { useMemo, useState } from 'react';
import { ArrowRight, Search } from 'lucide-react';
import { EXAMPLE_PROJECTS, ExampleMeta } from '../engine/examples';

export function ExamplesView({ onLoadExample }: { onLoadExample: (ex: ExampleMeta) => void }) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('Todos');

  const categories = useMemo(
    () => ['Todos', ...Array.from(new Set(EXAMPLE_PROJECTS.map((e) => e.category)))],
    []
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return EXAMPLE_PROJECTS.filter((e) => {
      const catOk = category === 'Todos' || e.category === category;
      const qOk =
        !q ||
        e.title.toLowerCase().includes(q) ||
        e.module.toLowerCase().includes(q) ||
        e.description.toLowerCase().includes(q) ||
        e.tools.some((t) => t.toLowerCase().includes(q));
      return catOk && qOk;
    });
  }, [query, category]);

  return (
    <div className="max-w-6xl mx-auto p-6 md:p-8 space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-[#243549] pb-5">
        <div>
          <h1 className="text-2xl font-semibold text-[#e4edf5]">Catálogo de ejemplos ejecutables</h1>
          <p className="text-sm text-[#98b0c7] mt-1 max-w-2xl">
            Flujos conectados adaptados del currículo de Quantlabs-Econometrics. Cada módulo abre su grafo completo y se ejecuta en la aplicación.
          </p>
        </div>
        <div className="relative w-full md:w-72">
          <Search className="w-4 h-4 text-[#6e88a1] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Buscar módulo o método..."
            aria-label="Buscar ejemplo"
            className="w-full pl-9 pr-3 py-2 rounded-md border border-[#2b3f57] bg-[#121c2a] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
          />
        </div>
      </div>

      <div className="flex flex-wrap gap-1 p-1 bg-[#121c2a] border border-[#243549] rounded-lg w-fit">
        {categories.map((cat) => (
          <button
            key={cat}
            type="button"
            onClick={() => setCategory(cat)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
              category === cat ? 'bg-[#1e2d42] text-[#e4edf5]' : 'text-[#98b0c7] hover:text-[#e4edf5]'
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      {filtered.length === 0 ? (
        <div className="py-12 text-center text-sm text-[#98b0c7]">
          No hay ejemplos que coincidan con "{query}".
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {filtered.map((ex) => (
            <article
              key={ex.id}
              className="flex flex-col justify-between p-5 rounded-lg border border-[#243549] bg-[#121c2a] hover:border-[#3b5775] transition-colors"
            >
              <div className="space-y-2">
                <div className="text-xs text-[#8fa8c1]">
                  {ex.module} · {ex.category} · {ex.project.nodes.length} nodos
                </div>
                <h2 className="text-base font-semibold text-[#e4edf5] leading-snug">{ex.title}</h2>
                <p className="text-xs text-[#98b0c7] leading-relaxed">{ex.description}</p>
                <div className="text-[11px] text-[#6e88a1] pt-1">
                  {ex.tools.join(' · ')}
                </div>
              </div>
              <div className="pt-4 mt-4 border-t border-[#1e2d42] flex justify-between items-center">
                <span className="text-[11px] text-[#6cc9ac]">
                  {ex.project.lesson ? 'Con guía paso a paso' : 'Flujo listo'}
                </span>
                <button
                  type="button"
                  onClick={() => onLoadExample(ex)}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-[#e4edf5] hover:text-[#6cc9ac] transition-colors whitespace-nowrap"
                >
                  Abrir en canvas
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
