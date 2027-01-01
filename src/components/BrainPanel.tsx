import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  CircleAlert,
  FolderOpen,
  History,
  LoaderCircle,
  Play,
  ThumbsDown,
  ThumbsUp,
  Upload,
  Workflow,
  Wrench,
  X,
} from 'lucide-react';
import { isCloudAIEnabled } from '../engine/aiStatus';
import { buildBlueprintFromJson, buildRuleBlueprint, validateAndLayoutBlueprint } from '../engine/brain';
import { NODE_CATALOG } from '../engine/catalog';
import { repairProject } from '../engine/repair';
import { executeProject } from '../engine/runner';
import {
  BrainHistoryItem,
  BrainPlanResponse,
  Project,
} from '../engine/types';

const HISTORY_KEY = 'ql_brain_history_v1';

const EXAMPLE_PROMPTS: Array<{ domain: string; text: string }> = [
  {
    domain: 'Portafolio',
    text: 'Optimiza un portafolio Markowitz con AAPL, MSFT, NVDA y GLD (benchmark SPY) con riesgo VaR/CVaR y Monte Carlo',
  },
  {
    domain: 'Volatilidad',
    text: 'Modela la volatilidad de BTC-USD con EGARCH t de Student y pruebas ARCH-LM',
  },
  {
    domain: 'SARIMAX + TA',
    text: 'Pronostica SPY con SARIMAX usando RSI y volumen como exógenas 2022-2026',
  },
  {
    domain: 'RL Mercado',
    text: 'Construye un agente RL con Q-learning y SARSA sobre QQQ (5 pb y 50 pb) 2020-2026',
  },
  {
    domain: 'Deep Learning',
    text: 'Construye una red multicapa capa por capa para clasificación binaria frente a Logit',
  },
  {
    domain: 'QL Cuantílico',
    text: 'Modelo QL de regresión cuantílica P05/P50/P95 sobre NVDA con Bollinger y RSI',
  },
  {
    domain: 'ML Clásico',
    text: 'Predice SPY con Machine Learning Random Forest comparado contra Ridge',
  },
  {
    domain: 'Econometría',
    text: 'Con wage1 de Wooldridge estima una regresión múltiple del salario y audita el VIF',
  },
];

function loadHistory(): BrainHistoryItem[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveHistory(items: BrainHistoryItem[]) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 20)));
  } catch {
    // ignore storage errors
  }
}

interface BrainPanelProps {
  initialPrompt?: string;
  onOpen: (project: Project) => void;
  onRun: (project: Project) => void;
  onRepair: () => void;
  onClose: () => void;
}

export function BrainPanel({ initialPrompt = '', onOpen, onRun, onRepair, onClose }: BrainPanelProps) {
  const [tab, setTab] = useState<'plan' | 'history'>('plan');
  const [prompt, setPrompt] = useState(initialPrompt);
  const [engineMode, setEngineMode] = useState<'auto' | 'rules'>('auto');
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<BrainPlanResponse | null>(null);
  const [verifiedNodes, setVerifiedNodes] = useState<Record<string, { status: string; error?: string }>>({});
  const [history, setHistory] = useState<BrainHistoryItem[]>(loadHistory);
  const [feedback, setFeedback] = useState<'up' | 'down' | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (initialPrompt) setPrompt(initialPrompt);
  }, [initialPrompt]);

  const runBuild = async (rawPrompt?: string) => {
    const text = (rawPrompt ?? prompt).trim();
    if (!text) return;
    setPrompt(text);
    setPending(true);
    setError(null);
    setFeedback(null);
    setTab('plan');

    try {
      let plan: BrainPlanResponse | null = null;
      const looksLikeJson = text.startsWith('{') || text.startsWith('[');
      if (looksLikeJson) {
        plan = buildBlueprintFromJson(text);
      } else {
        const cloudEnabled = engineMode === 'auto' ? await isCloudAIEnabled() : false;
        if (engineMode === 'auto' && cloudEnabled) {
        const tools = Object.values(NODE_CATALOG).map((t) => ({
          tool: t.kind,
          label: t.label,
          category: t.category,
          inputs: t.inputs,
          outputs: t.outputs,
          defaults: t.defaults,
        }));
        try {
          const res = await fetch('/api/brain/plan', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: text, tools }),
          });
          if (res.ok) {
            const raw = await res.json();
            if (Array.isArray(raw.nodes) && raw.nodes.length > 0) {
              plan = validateAndLayoutBlueprint(
                raw.nodes,
                Array.isArray(raw.edges) ? raw.edges : [],
                raw.title || 'Blueprint IA',
                text,
                'gemini',
                raw.model || 'gemini-helium',
                null,
                Array.isArray(raw.notes) ? raw.notes : []
              );
            }
          } else {
            const errData = await res.json().catch(() => ({}));
            plan = buildRuleBlueprint(text, errData.error || 'Motor IA no disponible');
          }
        } catch {
          plan = buildRuleBlueprint(text, 'Sin conexión al endpoint IA; se usó el constructor local.');
        }
        } else {
          plan = buildRuleBlueprint(text, null);
        }
      }

      if (!plan || plan.project.nodes.length === 0) {
        plan = buildRuleBlueprint(text, 'No se obtuvieron nodos válidos del modelo; se usó el plan local.');
      }

      // Verify immediately by executing on the real TypeScript DAG engine (with auto-repair loop)
      const vMap: Record<string, { status: string; error?: string }> = {};
      try {
        let exec = await executeProject(plan.project);
        const failedCount = Object.values(exec.nodes).filter((r) => r.status === 'failed').length;
        if (failedCount > 0) {
          const repairRes = await repairProject(plan.project, executeProject);
          if (repairRes.changes.length > 0) {
            plan = {
              ...plan,
              project: repairRes.project,
              repaired: true,
              repairCount: repairRes.changes.length,
              trace: [
                ...(plan.trace ?? []),
                `Auto-reparación aplicada: ${repairRes.changes.length} ajuste(s) para resolver nodos fallidos.`,
              ],
            };
            exec = await executeProject(plan.project);
          }
        }
        for (const n of plan.project.nodes) {
          const r = exec.nodes[n.id];
          vMap[n.id] = { status: r?.status ?? 'skipped', error: r?.error };
        }
      } catch (execErr) {
        setError(execErr instanceof Error ? execErr.message : String(execErr));
      }

      setVerifiedNodes(vMap);
      setResult(plan);

      const item: BrainHistoryItem = {
        id: plan.blueprintId,
        prompt: text,
        title: plan.project.title,
        engine: plan.engine,
        createdAt: new Date().toISOString(),
        nodeTypes: plan.project.nodes.map((n) => n.type),
        feedback: null,
        project: plan.project,
      };
      const nextHist = [item, ...history].slice(0, 20);
      setHistory(nextHist);
      saveHistory(nextHist);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo construir el blueprint.');
    } finally {
      setPending(false);
    }
  };

  const handleFeedback = (val: 'up' | 'down') => {
    setFeedback(val);
    if (!result) return;
    const next = history.map((h) => (h.id === result.blueprintId ? { ...h, feedback: val } : h));
    setHistory(next);
    saveHistory(next);
  };

  const allOk =
    result &&
    result.project.nodes.length > 0 &&
    Object.values(verifiedNodes).length > 0 &&
    Object.values(verifiedNodes).every((n) => n.status === 'succeeded');

  const okCount = Object.values(verifiedNodes).filter((n) => n.status === 'succeeded').length;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/72 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="brain-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl max-h-[88vh] rounded-xl border border-[#4a3d66] bg-[#101824] flex flex-col overflow-hidden shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="px-5 py-4 border-b border-[#243549] flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-lg bg-[#231c33] text-[#c49af8] flex items-center justify-center shrink-0">
              <Workflow className="w-5 h-5" />
            </div>
            <div className="min-w-0">
              <div className="text-[11px] font-medium text-[#c49af8] tracking-wide">
                CEREBRO CONSTRUCTOR · SEGUNDO CEREBRO
              </div>
              <h2 id="brain-title" className="text-base font-semibold text-[#e4edf5] truncate">
                Construye un flujo econométrico desde un enunciado
              </h2>
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setTab('plan')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                tab === 'plan'
                  ? 'bg-[#231c33] text-[#e9ddff] border border-[#5b4b7a]'
                  : 'text-[#98b0c7] hover:text-[#e4edf5]'
              }`}
            >
              Constructor
            </button>
            <button
              type="button"
              onClick={() => setTab('history')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                tab === 'history'
                  ? 'bg-[#231c33] text-[#e9ddff] border border-[#5b4b7a]'
                  : 'text-[#98b0c7] hover:text-[#e4edf5]'
              }`}
            >
              <History className="w-3.5 h-3.5" />
              Historial ({history.length})
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Cerrar Cerebro Constructor"
              className="p-1.5 rounded-md text-[#98b0c7] hover:text-white hover:bg-[#1e2d42]"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </header>

        <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-[330px_1fr] overflow-hidden">
          {/* Left prompt column */}
          <div className="p-4 border-b md:border-b-0 md:border-r border-[#243549] overflow-y-auto space-y-4 bg-[#0e1621]">
            <div className="space-y-2">
              <label htmlFor="brain-prompt-input" className="block text-xs font-medium text-[#cbd5e1]">
                Describe qué quieres analizar
              </label>
              <textarea
                id="brain-prompt-input"
                rows={4}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Ej. Analiza la tasa del Tesoro a 10 años de FRED con gráfico temporal, ADF y AR(1)..."
                className="w-full rounded-md border border-[#33435a] bg-[#0b121b] p-3 text-xs leading-relaxed text-[#e4edf5] focus:border-[#c49af8] focus:outline-none resize-y"
              />
              <div className="flex items-center justify-between gap-2">
                <select
                  aria-label="Motor del constructor"
                  value={engineMode}
                  onChange={(e) => setEngineMode(e.target.value as 'auto' | 'rules')}
                  className="flex-1 px-2.5 py-1.5 rounded border border-[#33435a] bg-[#0b121b] text-xs text-[#cbd5e1] focus:border-[#c49af8] focus:outline-none"
                >
                  <option value="auto">Automático (Gemini IA o reglas)</option>
                  <option value="rules">Solo constructor local por reglas</option>
                </select>
              </div>
              <button
                type="button"
                disabled={pending || !prompt.trim()}
                onClick={() => void runBuild()}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-[#c49af8] text-[#160f24] text-xs font-semibold hover:bg-[#d2affb] disabled:opacity-50 transition-colors"
              >
                {pending ? <LoaderCircle className="w-3.5 h-3.5 animate-spin" /> : <Workflow className="w-3.5 h-3.5" />}
                {pending ? 'Construyendo y verificando...' : 'Construir blueprint'}
              </button>
              <label className="w-full inline-flex items-center justify-center gap-2 px-3 py-1.5 rounded-md border border-[#354c66] bg-[#121c2a] text-[11px] font-medium text-[#cbd5e1] hover:border-[#c49af8] hover:text-white cursor-pointer transition-colors">
                <Upload className="w-3.5 h-3.5 text-[#c49af8]" />
                Construir nuevo desde archivo JSON
                <input
                  type="file"
                  accept=".json,application/json"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    const reader = new FileReader();
                    reader.onload = () => {
                      const content = String(reader.result ?? '');
                      if (content.trim()) void runBuild(content);
                    };
                    reader.readAsText(file);
                    e.target.value = '';
                  }}
                />
              </label>
            </div>

            <div className="space-y-1.5 pt-2 border-t border-[#1e2c3e]">
              <div className="text-[11px] font-medium text-[#8fa8c1]">Enunciados por dominio</div>
              <div className="space-y-1.5">
                {EXAMPLE_PROMPTS.map((ex) => (
                  <button
                    key={ex.text}
                    type="button"
                    onClick={() => setPrompt(ex.text)}
                    className="w-full text-left px-2.5 py-2 rounded border border-[#243549] bg-[#121c2a] text-[11px] leading-snug text-[#b8cce1] hover:border-[#c49af8] hover:text-[#e4edf5] transition-colors"
                  >
                    <span className="block text-[10px] font-semibold uppercase tracking-wide text-[#c49af8] mb-0.5">
                      {ex.domain}
                    </span>
                    {ex.text}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Right result / history column */}
          <div className="p-5 overflow-y-auto min-h-0">
            {tab === 'history' ? (
              history.length === 0 ? (
                <div className="py-16 text-center text-xs text-[#98b0c7]">
                  Aún no has generado blueprints en esta sesión.
                </div>
              ) : (
                <div className="divide-y divide-[#243549]">
                  {history.map((item) => (
                    <div key={item.id} className="py-3.5 flex items-start justify-between gap-4">
                      <div className="min-w-0 space-y-1">
                        <div className="text-[11px] text-[#8fa8c1]">
                          {new Date(item.createdAt).toLocaleString('es-ES')} · {item.engine === 'gemini' ? 'Gemini IA' : 'Reglas'}
                        </div>
                        <div className="text-sm font-medium text-[#e4edf5]">{item.title}</div>
                        <div className="text-xs text-[#98b0c7] truncate">{item.prompt}</div>
                      </div>
                      <button
                        type="button"
                        onClick={() => onRun(item.project)}
                        className="shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-[#354c66] bg-[#172334] text-xs text-[#e4edf5] hover:border-[#c49af8]"
                      >
                        <Play className="w-3 h-3" />
                        Abrir y ejecutar
                      </button>
                    </div>
                  ))}
                </div>
              )
            ) : !result && !pending ? (
              <div className="h-full flex flex-col items-center justify-center text-center py-14 space-y-3">
                <Workflow className="w-9 h-9 text-[#c49af8]" />
                <h3 className="text-base font-semibold text-[#e4edf5]">Del enunciado al grafo ejecutable</h3>
                <p className="text-xs text-[#98b0c7] max-w-md leading-relaxed">
                  Escribe qué deseas investigar y el Cerebro Constructor seleccionará fuentes reales (Banco Mundial, FRED, Wooldridge o simulación), modelos y diagnósticos conectados entre sí, verificando la ejecución antes de abrir el canvas.
                </p>
              </div>
            ) : pending ? (
              <div className="h-full flex flex-col items-center justify-center py-16 space-y-3 text-xs text-[#cbd5e1]">
                <LoaderCircle className="w-6 h-6 text-[#c49af8] animate-spin" />
                <p>Armando grafo DAG y verificando la ejecución de cada nodo...</p>
              </div>
            ) : result ? (
              <div className="space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#243549] pb-4">
                  <div className="space-y-1">
                    <div className="text-[11px] font-medium text-[#c49af8]">
                      {result.engine === 'gemini'
                        ? `Generado con ${result.model || 'Gemini IA'}`
                        : 'Compuesto por reglas con el catálogo local'}
                    </div>
                    <h3 className="text-lg font-semibold text-[#e4edf5]">{result.project.title}</h3>
                    <p className="text-xs text-[#98b0c7]">
                      {result.project.nodes.length} nodos · {result.project.edges.length} conexiones
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onOpen(result.project)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#354c66] bg-[#172334] text-xs font-medium text-[#e4edf5] hover:border-[#c49af8]"
                    >
                      <FolderOpen className="w-3.5 h-3.5" />
                      Abrir en canvas
                    </button>
                    <button
                      type="button"
                      onClick={() => onRun(result.project)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-[#6cc9ac] text-[#0d141e] text-xs font-semibold hover:bg-[#7dd6ba]"
                    >
                      <Play className="w-3.5 h-3.5 fill-current" />
                      Abrir y ejecutar
                    </button>
                  </div>
                </div>

                {result.fallbackReason && (
                  <div className="flex items-start gap-2 rounded-md border border-[#574a32] bg-[#2a251b] px-3 py-2 text-[11px] text-[#e6cb94]">
                    <CircleAlert className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{result.fallbackReason}</span>
                  </div>
                )}

                {error && (
                  <div className="flex items-start justify-between gap-2 rounded-md border border-[#6e2f36] bg-[#261418] px-3 py-2 text-[11px] text-[#fca5a5]">
                    <span>{error}</span>
                    <button
                      type="button"
                      onClick={onRepair}
                      className="inline-flex items-center gap-1 underline whitespace-nowrap"
                    >
                      <Wrench className="w-3 h-3" /> Reparar
                    </button>
                  </div>
                )}

                {Object.keys(verifiedNodes).length > 0 && (
                  <div
                    className={`flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
                      allOk
                        ? 'border-[#315347] bg-[#172c27] text-[#a5dfcc]'
                        : 'border-[#574a32] bg-[#2a251b] text-[#e6cb94]'
                    }`}
                  >
                    {allOk ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <CircleAlert className="w-4 h-4 shrink-0" />}
                    <span>
                      Verificación: {okCount} de {result.project.nodes.length} nodos se ejecutaron correctamente
                      {result.repaired && result.repairCount
                        ? ` (auto-reparado con ${result.repairCount} ajuste${result.repairCount > 1 ? 's' : ''}).`
                        : '.'}
                    </span>
                  </div>
                )}

                {(result.domain || (result.extractedParams && Object.keys(result.extractedParams).length > 0) || (result.trace && result.trace.length > 0)) && (
                  <div className="rounded-lg border border-[#2b3b52] bg-[#121b28] p-3 space-y-2 text-[11px]">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-[#c49af8]">
                        {result.domain || 'Planificación del agente'}
                      </span>
                      {result.extractedParams && Object.keys(result.extractedParams).length > 0 && (
                        <div className="flex flex-wrap gap-x-3 gap-y-1 text-[#9db6ce]">
                          {Object.entries(result.extractedParams).map(([k, v]) => (
                            <span key={k}>
                              <span className="text-[#7892ab]">{k}:</span>{' '}
                              <span className="text-[#e4edf5] font-medium">{v}</span>
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                    {result.trace && result.trace.length > 0 && (
                      <ul className="space-y-0.5 text-[#9db6ce]">
                        {result.trace.map((line, idx) => (
                          <li key={idx}>• {line}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}

                <ol className="space-y-2">
                  {result.steps.map((step, i) => {
                    const v = verifiedNodes[step.nodeId];
                    const statusBorder =
                      v?.status === 'succeeded'
                        ? 'border-[#2f5b4b]'
                        : v?.status === 'failed'
                          ? 'border-[#7c353d]'
                          : 'border-[#243549]';
                    return (
                      <li
                        key={step.nodeId}
                        className={`flex items-start gap-3 p-3 rounded-lg border bg-[#141f2e] ${statusBorder}`}
                      >
                        <span className="w-6 h-6 rounded-full bg-[#231c33] text-[#d6c4f5] text-[11px] font-semibold flex items-center justify-center shrink-0">
                          {i + 1}
                        </span>
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-xs font-semibold text-[#e4edf5]">{step.label}</span>
                            <code className="text-[10px] text-[#c49af8] bg-[#1d1729] px-1.5 py-0.5 rounded">
                              {step.tool}
                            </code>
                          </div>
                          <p className="text-[11px] text-[#9db6ce] leading-relaxed">{step.purpose}</p>
                          {v?.error && <p className="text-[11px] text-[#fca5a5] pt-0.5">{v.error}</p>}
                        </div>
                      </li>
                    );
                  })}
                </ol>

                {result.notes.length > 0 && (
                  <div className="text-[11px] text-[#8fa8c1] space-y-1 pt-1">
                    {result.notes.map((n, idx) => (
                      <p key={idx}>• {n}</p>
                    ))}
                  </div>
                )}

                <div className="flex items-center gap-2 pt-3 border-t border-[#1e2c3e] text-[11px] text-[#8fa8c1]">
                  <span>¿Te sirvió este blueprint?</span>
                  <button
                    type="button"
                    aria-label="Valorar positivamente"
                    onClick={() => handleFeedback('up')}
                    className={`p-1.5 rounded border ${
                      feedback === 'up'
                        ? 'border-[#c49af8] text-[#c49af8]'
                        : 'border-[#2b3f57] hover:text-[#e4edf5]'
                    }`}
                  >
                    <ThumbsUp className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    aria-label="Valorar negativamente"
                    onClick={() => handleFeedback('down')}
                    className={`p-1.5 rounded border ${
                      feedback === 'down'
                        ? 'border-[#c49af8] text-[#c49af8]'
                        : 'border-[#2b3f57] hover:text-[#e4edf5]'
                    }`}
                  >
                    <ThumbsDown className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}
