import { useEffect, useState } from 'react';
import { CheckCircle2, CircleAlert, LoaderCircle, Play, Wrench, X } from 'lucide-react';
import { repairProject } from '../engine/repair';
import { Project, RepairResult } from '../engine/types';

const showVal = (v: unknown) => (v === null || v === undefined || v === '' ? '—' : String(v));

interface RepairPanelProps {
  project: Project;
  onApply: (next: Project, run: boolean) => void;
  onClose: () => void;
}

export function RepairPanel({ project, onApply, onClose }: RepairPanelProps) {
  const [result, setResult] = useState<RepairResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    repairProject(project)
      .then((res) => {
        if (active) setResult(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, [project]);

  const pending = !result && !error;
  const fixed = result?.status === 'succeeded';
  const okCount = result ? Object.values(result.nodes).filter((s) => s === 'succeeded').length : 0;
  const totalCount = result ? Object.keys(result.nodes).length : 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/72 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="repair-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl max-h-[85vh] rounded-xl border border-[#4a3d66] bg-[#101824] flex flex-col overflow-hidden shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="px-5 py-4 border-b border-[#243549] flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-lg bg-[#231c33] text-[#c49af8] flex items-center justify-center shrink-0">
              <Wrench className="w-4.5 h-4.5" />
            </div>
            <div>
              <div className="text-[11px] font-medium text-[#c49af8]">
                CEREBRO CONSTRUCTOR · REPARAR FLUJO
              </div>
              <h2 id="repair-title" className="text-base font-semibold text-[#e4edf5]">
                {pending
                  ? 'Revisando el flujo del canvas…'
                  : fixed
                    ? 'Flujo reparado'
                    : result
                      ? 'Reparación parcial'
                      : 'No se pudo reparar'}
              </h2>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar reparación"
            className="p-1.5 rounded-md text-[#98b0c7] hover:text-white hover:bg-[#1e2d42]"
          >
            <X className="w-4 h-4" />
          </button>
        </header>

        <div className="flex-1 overflow-y-auto p-5 space-y-4 text-xs">
          {pending && (
            <div className="py-10 flex items-center justify-center gap-2 text-[#cbd5e1]">
              <LoaderCircle className="w-4 h-4 animate-spin text-[#c49af8]" />
              <span>Ejecutando copia del flujo, localizando errores y probando correcciones…</span>
            </div>
          )}

          {error && (
            <div className="rounded-md border border-[#6e2f36] bg-[#261418] p-3 text-[#fca5a5]">
              {error}
            </div>
          )}

          {result && (
            <>
              <p className="text-[#98b0c7] leading-relaxed">
                Se trabajó sobre una copia de tu flujo (mismos nodos, sin reemplazar tu proyecto).{' '}
                {result.changes.length
                  ? `${result.changes.length} cambio${result.changes.length === 1 ? '' : 's'} propuesto${result.changes.length === 1 ? '' : 's'}.`
                  : 'No fue necesario modificar parámetros.'}{' '}
                {result.executed && `Tras la verificación, ${okCount} de ${totalCount} nodos se ejecutan bien.`}
              </p>

              {result.changes.length > 0 && (
                <div className="overflow-x-auto rounded-lg border border-[#243549]">
                  <table className="w-full text-left border-collapse">
                    <thead className="bg-[#141f2e] text-[11px] text-[#98b0c7]">
                      <tr>
                        <th className="px-3 py-2 font-medium">Nodo</th>
                        <th className="px-3 py-2 font-medium">Campo</th>
                        <th className="px-3 py-2 font-medium">Antes</th>
                        <th className="px-3 py-2 font-medium">Después</th>
                        <th className="px-3 py-2 font-medium">Motivo</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1c2b3d] text-[#cbd5e1]">
                      {result.changes.map((ch, idx) => (
                        <tr key={idx}>
                          <td className="px-3 py-2 font-medium text-[#e4edf5]">{ch.label}</td>
                          <td className="px-3 py-2 font-mono text-[11px] text-[#c49af8]">{ch.field}</td>
                          <td className="px-3 py-2 font-mono text-[11px] text-[#fca5a5]">{showVal(ch.before)}</td>
                          <td className="px-3 py-2 font-mono text-[11px] text-[#6cc9ac] font-semibold">
                            {showVal(ch.after)}
                          </td>
                          <td className="px-3 py-2 text-[11px]">{ch.reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {result.unresolved.length > 0 && (
                <div className="rounded-lg border border-[#574a32] bg-[#2a251b] p-3.5 space-y-1.5 text-[#e6cb94]">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <CircleAlert className="w-4 h-4" />
                    Requiere revisión manual
                  </div>
                  {result.unresolved.map((u, idx) => (
                    <p key={idx}>
                      <strong>{u.label}:</strong> {u.message}
                    </p>
                  ))}
                </div>
              )}

              {fixed && (
                <div className="flex items-center gap-2 rounded-lg border border-[#315347] bg-[#172c27] p-3 text-[#a5dfcc]">
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                  <span>Todos los nodos se ejecutan sin error con estos ajustes.</span>
                </div>
              )}
            </>
          )}
        </div>

        <footer className="px-5 py-3.5 border-t border-[#243549] flex items-center justify-end gap-2 shrink-0">
          <button
            type="button"
            onClick={onClose}
            className="px-3 py-1.5 rounded-md border border-[#354c66] text-xs text-[#cbd5e1] hover:bg-[#172334]"
          >
            Cancelar
          </button>
          <button
            type="button"
            disabled={!result?.changes.length}
            onClick={() => result && onApply(result.project, false)}
            className="px-3 py-1.5 rounded-md border border-[#5b4b7a] bg-[#231c33] text-xs font-medium text-[#e9ddff] hover:border-[#c49af8] disabled:opacity-40"
          >
            Aplicar cambios
          </button>
          <button
            type="button"
            disabled={!result?.changes.length}
            onClick={() => result && onApply(result.project, true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-[#6cc9ac] text-[#0d141e] text-xs font-semibold hover:bg-[#7dd6ba] disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Aplicar y ejecutar
          </button>
        </footer>
      </div>
    </div>
  );
}
