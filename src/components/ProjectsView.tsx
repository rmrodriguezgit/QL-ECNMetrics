import { useRef, useState } from 'react';
import { Download, FolderOpen, RotateCcw, Save, Trash2, Upload } from 'lucide-react';
import { Project, SavedProjectRecord } from '../engine/types';

interface ProjectsViewProps {
  currentProject: Project;
  savedProjects: SavedProjectRecord[];
  onSaveCurrent: (title: string) => void;
  onOpenProject: (record: SavedProjectRecord) => void;
  onDeleteProject: (id: string) => void;
  onRestoreProject: (id: string) => void;
  onPurgeProject: (id: string) => void;
  onImportProjectJSON: (text: string) => void;
  onExportProjectJSON: (project: Project) => void;
}

export function ProjectsView({
  currentProject,
  savedProjects,
  onSaveCurrent,
  onOpenProject,
  onDeleteProject,
  onRestoreProject,
  onPurgeProject,
  onImportProjectJSON,
  onExportProjectJSON,
}: ProjectsViewProps) {
  const [title, setTitle] = useState(currentProject.title);
  const [tab, setTab] = useState<'active' | 'trash'>('active');
  const [importError, setImportError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const active = savedProjects.filter((p) => !p.deletedAt);
  const trash = savedProjects.filter((p) => Boolean(p.deletedAt));

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = title.trim();
    if (!clean) return;
    onSaveCurrent(clean);
  };

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImportError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        if (typeof reader.result === 'string') onImportProjectJSON(reader.result);
      } catch (err) {
        setImportError(err instanceof Error ? err.message : 'Archivo JSON inválido.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="max-w-5xl mx-auto p-6 md:p-8 space-y-6">
      <div className="border-b border-[#243549] pb-5">
        <h1 className="text-2xl font-semibold text-[#e4edf5]">Mis proyectos</h1>
        <p className="text-sm text-[#98b0c7] mt-1">
          Guarda borradores en este navegador, exporta proyectos como JSON o recupera elementos desde la papelera.
        </p>
      </div>

      <form onSubmit={handleSave} className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-end p-4 rounded-lg border border-[#243549] bg-[#121c2a]">
        <label className="flex-1 space-y-1">
          <span className="text-xs text-[#98b0c7]">Guardar proyecto actual como</span>
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Nombre del proyecto..."
            className="w-full px-3 py-2 rounded-md border border-[#2b3f57] bg-[#0d1520] text-sm text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
          />
        </label>
        <button
          type="submit"
          className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-[#6cc9ac] text-[#0d141e] text-xs font-semibold hover:bg-[#7dd6ba] transition-colors whitespace-nowrap"
        >
          <Save className="w-4 h-4" />
          Guardar proyecto
        </button>
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md border border-[#354c66] bg-[#172334] text-xs font-medium text-[#e4edf5] hover:border-[#6cc9ac] transition-colors whitespace-nowrap"
        >
          <Upload className="w-4 h-4" />
          Importar JSON
        </button>
        <input ref={fileRef} type="file" accept=".json,application/json" onChange={handleFile} className="hidden" />
      </form>

      {importError && (
        <div className="p-3 rounded-md border border-[#6e2f36] bg-[#261418] text-xs text-[#fca5a5]">
          {importError}
        </div>
      )}

      <div className="flex items-center gap-1 p-1 bg-[#121c2a] border border-[#243549] rounded-lg w-fit">
        <button
          type="button"
          onClick={() => setTab('active')}
          className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
            tab === 'active' ? 'bg-[#1e2d42] text-[#e4edf5]' : 'text-[#98b0c7] hover:text-[#e4edf5]'
          }`}
        >
          Guardados ({active.length})
        </button>
        <button
          type="button"
          onClick={() => setTab('trash')}
          className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
            tab === 'trash' ? 'bg-[#1e2d42] text-[#e4edf5]' : 'text-[#98b0c7] hover:text-[#e4edf5]'
          }`}
        >
          Papelera ({trash.length})
        </button>
      </div>

      {tab === 'active' ? (
        active.length === 0 ? (
          <div className="py-12 text-center text-sm text-[#98b0c7] border border-dashed border-[#243549] rounded-lg">
            Aún no has guardado proyectos. Usa el formulario superior para conservar tu flujo actual.
          </div>
        ) : (
          <div className="divide-y divide-[#243549] border border-[#243549] rounded-lg bg-[#121c2a]">
            {active.map((rec) => (
              <div key={rec.id} className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4">
                <div>
                  <div className="text-sm font-semibold text-[#e4edf5]">{rec.title}</div>
                  <div className="text-xs text-[#98b0c7] tabular-nums">
                    {rec.project.nodes.length} nodos · {rec.project.edges.length} conexiones · Actualizado {new Date(rec.updatedAt).toLocaleString('es-ES')}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onOpenProject(rec)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#1c3a32] border border-[#3b6f5e] text-xs font-medium text-[#6cc9ac] hover:bg-[#23483e] whitespace-nowrap"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                    Abrir
                  </button>
                  <button
                    type="button"
                    onClick={() => onExportProjectJSON(rec.project)}
                    aria-label={`Exportar ${rec.title}`}
                    className="p-1.5 rounded-md border border-[#2b3f57] text-[#98b0c7] hover:text-[#e4edf5]"
                  >
                    <Download className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onDeleteProject(rec.id)}
                    aria-label={`Mover ${rec.title} a la papelera`}
                    className="p-1.5 rounded-md border border-[#2b3f57] text-[#98b0c7] hover:text-[#f87171]"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )
      ) : trash.length === 0 ? (
        <div className="py-12 text-center text-sm text-[#98b0c7] border border-dashed border-[#243549] rounded-lg">
          La papelera está vacía.
        </div>
      ) : (
        <div className="divide-y divide-[#243549] border border-[#243549] rounded-lg bg-[#121c2a]">
          {trash.map((rec) => (
            <div key={rec.id} className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4">
              <div>
                <div className="text-sm font-medium text-[#cbd5e1]">{rec.title}</div>
                <div className="text-xs text-[#6e88a1]">Eliminado {rec.deletedAt ? new Date(rec.deletedAt).toLocaleString('es-ES') : ''}</div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => onRestoreProject(rec.id)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#354c66] text-xs text-[#6cc9ac] hover:border-[#6cc9ac] whitespace-nowrap"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Recuperar
                </button>
                <button
                  type="button"
                  onClick={() => onPurgeProject(rec.id)}
                  className="px-3 py-1.5 rounded-md border border-[#6e2f36] text-xs text-[#fca5a5] hover:bg-[#261418] whitespace-nowrap"
                >
                  Borrar definitivo
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
