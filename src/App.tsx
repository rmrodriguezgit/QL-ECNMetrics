import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  Connection,
  Controls,
  Edge,
  MiniMap,
  Node,
  OnEdgesChange,
  OnNodesChange,
  ReactFlow,
  addEdge,
} from '@xyflow/react';
import {
  BookOpen, ChartNoAxesCombined, FolderOpen, FileText, LayoutDashboard,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  CircleAlert,
  Download,
  Eye,
  FilePlus2,
  Maximize2,
  Minimize2,
  PanelLeft,
  Play,
  Plus,
  Redo2,
  Search,
  Sigma,
  Sparkles,
  Undo2,
  Workflow,
  Wrench,
  X,
} from 'lucide-react';
import { BrainAssistant } from './components/BrainAssistant';
import { BrainPanel } from './components/BrainPanel';
import { ExamplesView } from './components/ExamplesView';
import { FlowNode, FlowNodeData } from './components/FlowNode';
import { InspectorPanel } from './components/InspectorPanel';
import { AIAnalystDrawer, EquationDialog } from './components/Modals';
import { ProjectsView } from './components/ProjectsView';
import { RepairPanel } from './components/RepairPanel';
import { ReportView } from './components/ReportView';
import { ResultView } from './components/ResultView';
import { APP_VERSION, CATEGORY_ORDER, getNextTools, NODE_CATALOG } from './engine/catalog';
import { createStarterProject, EXAMPLE_PROJECTS, ExampleMeta } from './engine/examples';
import { BIAS_VARIANCE_PRESETS } from './engine/biasVariancePresets';
import { executeProject, retainResults } from './engine/runner';
import {
  getUpstreamNumericColumns,
  inferNodeNumericColumns,
  resolveMultipleOLSColumns,
  resolveOLSColumns,
} from './engine/schema';
import {
  ExecutionRun,
  NodeKind,
  ParamValue,
  Project,
  ProjectNode,
  SavedProjectRecord,
} from './engine/types';

import { Studio } from './Studio';
type ActiveView = 'studio' | 'canvas' | 'results' | 'report' | 'examples' | 'projects';

const SAVED_KEY = 'ql_saved_projects_v1';
const nodeTypes = { qlNode: FlowNode };

function normalizeProject(raw: Project): { project: Project; droppedCount: number } {
  const rawNodes = Array.isArray(raw.nodes) ? raw.nodes : [];
  const validNodes: ProjectNode[] = [];
  let droppedCount = 0;
  for (const n of rawNodes) {
    if (!n || typeof n !== 'object') {
      droppedCount += 1;
      continue;
    }
    const candidateType = (n.type ?? (n as unknown as { tool?: string }).tool) as NodeKind | undefined;
    const def = candidateType ? NODE_CATALOG[candidateType] : undefined;
    if (!candidateType || !def) {
      droppedCount += 1;
      continue;
    }
    validNodes.push({
      ...n,
      type: candidateType,
      label: n.label ?? def.label,
      parameters: { ...def.defaults, ...(n.parameters ?? {}) },
      position: n.position && Number.isFinite(n.position.x) && Number.isFinite(n.position.y)
        ? n.position
        : { x: 80, y: 120 },
      visible: n.visible !== false,
    });
  }
  const aliveIds = new Set(validNodes.map((n) => n.id));
  const rawEdges = Array.isArray(raw.edges) ? raw.edges : [];
  const validEdges = rawEdges.filter((e) => e && aliveIds.has(e.source) && aliveIds.has(e.target));
  return {
    project: {
      ...raw,
      nodes: validNodes,
      edges: validEdges,
    },
    droppedCount,
  };
}

function loadSavedProjects(): SavedProjectRecord[] {
  try {
    const raw = localStorage.getItem(SAVED_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((r): r is SavedProjectRecord => Boolean(r && r.project && Array.isArray(r.project.nodes)))
      .map((r) => ({ ...r, project: normalizeProject(r.project).project }));
  } catch {
    return [];
  }
}

function downloadJSON(filename: string, value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function App() {
  const [view, setView] = useState<ActiveView>('studio');
  const [project, setProject] = useState<Project>(() => createStarterProject());
  const [history, setHistory] = useState<{ past: Project[]; future: Project[] }>({ past: [], future: [] });
  const [run, setRun] = useState<ExecutionRun | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>('model');
  const [paletteOpen, setPaletteOpen] = useState(true);
  const [paletteQuery, setPaletteQuery] = useState('');
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [equationNodeId, setEquationNodeId] = useState<string | null>(null);
  const [aiNodeId, setAiNodeId] = useState<string | null>(null);
  const [brainOpen, setBrainOpen] = useState(false);
  const [brainPrompt, setBrainPrompt] = useState('');
  const [repairOpen, setRepairOpen] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  const [lessonStepIdx, setLessonStepIdx] = useState(0);
  const [bvMenuOpen, setBvMenuOpen] = useState(false);
  const [methodNoteOpen, setMethodNoteOpen] = useState(true);
  const [toast, setToast] = useState<string | null>(null);
  const [buildMeta, setBuildMeta] = useState<{ commit: string; buildDate: string } | null>(null);
  const [savedProjects, setSavedProjects] = useState<SavedProjectRecord[]>(loadSavedProjects);
  const [measuredMap, setMeasuredMap] = useState<Record<string, { width: number; height: number }>>({});
  const [portPopover, setPortPopover] = useState<{
    sourceId: string;
    sourcePort: string;
    x: number;
    y: number;
  } | null>(null);

  const toastTimer = useRef<number | null>(null);
  const notify = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 3200);
  }, []);

  // Run project helper
  const runProject = useCallback(
    async (targetProject: Project, targetNodeId?: string, previousRun?: ExecutionRun | null) => {
      setIsRunning(true);
      try {
        const result = await executeProject(targetProject, {
          targetNodeId,
          previousRun: previousRun ?? null,
        });
        setRun(result);
        const failed = Object.values(result.nodes).filter((n) => n.status === 'failed').length;
        if (failed > 0) {
          notify(`Ejecución completada con ${failed} nodo${failed === 1 ? '' : 's'} con error.`);
        }
      } catch (err) {
        notify(err instanceof Error ? err.message : 'Error al ejecutar el flujo.');
      } finally {
        setIsRunning(false);
      }
    },
    [notify]
  );

  // Execute starter project automatically on first paint
  const initializedRef = useRef(false);
  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;
    void runProject(project);
  }, [project, runProject]);

  // Fetch build commit & date from /api/version (version itself comes directly from package.json)
  useEffect(() => {
    let alive = true;
    fetch('/api/version')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d && typeof d.commit === 'string') {
          setBuildMeta({ commit: d.commit, buildDate: String(d.buildDate || '') });
        }
      })
      .catch(() => {
        // Offline / static preview fallback
      });
    return () => {
      alive = false;
    };
  }, []);

  // Persist savedProjects in localStorage
  useEffect(() => {
    try {
      localStorage.setItem(SAVED_KEY, JSON.stringify(savedProjects));
    } catch {
      notify("Espacio local insuficiente. Exporta el proyecto como JSON antes de salir.");
    }
  }, [savedProjects, notify]);

  const commitProject = useCallback(
    (updater: (prev: Project) => Project, recordHistory = true) => {
      setProject((prev) => {
        const next = updater(prev);
        if (recordHistory) {
          setHistory((h) => ({ past: [...h.past.slice(-24), prev], future: [] }));
        }
        setRun((currentRun) => retainResults(prev, next, currentRun));
        return next;
      });
    },
    []
  );

  const handleUndo = () => {
    setHistory((h) => {
      if (!h.past.length) return h;
      const previous = h.past[h.past.length - 1];
      setProject(previous);
      setRun((r) => retainResults(project, previous, r));
      return { past: h.past.slice(0, -1), future: [project, ...h.future] };
    });
  };

  const handleRedo = () => {
    setHistory((h) => {
      if (!h.future.length) return h;
      const next = h.future[0];
      setProject(next);
      setRun((r) => retainResults(project, next, r));
      return { past: [...h.past, project], future: h.future.slice(1) };
    });
  };

  const toggleNodeVisibility = useCallback((id: string) => {
    setProject((prev) => ({
      ...prev,
      nodes: prev.nodes.map((n) => (n.id === id ? { ...n, visible: n.visible === false ? true : false } : n)),
    }));
  }, []);

  const handlePortDoubleClick = useCallback((sourceId: string, sourcePort: string, x: number, y: number) => {
    setPortPopover({ sourceId, sourcePort, x, y });
  }, []);

  const handleUpdateLabel = useCallback((nodeId: string, label: string) => {
    setProject((prev) => ({
      ...prev,
      nodes: prev.nodes.map((n) => (n.id === nodeId ? { ...n, label } : n)),
    }));
  }, []);

  const handleInspectNode = useCallback((nodeId: string) => {
    setSelectedNodeId(nodeId);
    setFocusMode(false);
  }, []);

  const activeLessonStep = project.lesson?.steps[lessonStepIdx] ?? null;

  // Convert Project to React Flow nodes & edges
  const flowNodes: Node[] = useMemo(
    () =>
      project.nodes.map((n) => ({
        id: n.id,
        type: 'qlNode',
        position: n.position,
        selected: n.id === selectedNodeId,
        measured: measuredMap[n.id],
        data: {
          kind: n.type,
          label: n.label ?? NODE_CATALOG[n.type]?.label ?? String(n.type ?? 'Nodo'),
          visible: n.visible !== false,
          result: run?.nodes[n.id],
          onToggleVisibility: toggleNodeVisibility,
          onPortDoubleClick: handlePortDoubleClick,
          onRename: handleUpdateLabel,
          onInspect: handleInspectNode,
          isActiveStep: activeLessonStep?.node_id === n.id,
        } satisfies FlowNodeData,
      })),
    [project.nodes, selectedNodeId, run, toggleNodeVisibility, handlePortDoubleClick, handleUpdateLabel, handleInspectNode, activeLessonStep, measuredMap]
  );

  const flowEdges: Edge[] = useMemo(
    () =>
      project.edges.map((e) => ({
        id: e.id,
        source: e.source,
        target: e.target,
        sourceHandle: e.source_port,
        targetHandle: e.target_port,
        animated: isRunning,
        style: {
          stroke: e.source_port === 'model' ? '#a78bfa' : '#58789a',
          strokeWidth: 1.85,
        },
      })),
    [project.edges, isRunning]
  );

  const projectRef = useRef(project);
  projectRef.current = project;

  const onNodesChange: OnNodesChange = useCallback(
    (changes) => {
      const prev = projectRef.current;
      const mapped: Node[] = prev.nodes.map((n) => ({
        id: n.id,
        position: n.position,
        measured: measuredMap[n.id],
        data: {},
      }));
      const nextMapped = changes.applyTo(mapped);
      const posMap = new Map(nextMapped.map((m) => [m.id, m.position]));
      const aliveIds = new Set(nextMapped.map((m) => m.id));
      const nextDims: Record<string, { width: number; height: number }> = {};
      let hasDimUpdate = false;
      for (const m of nextMapped) {
        if (m.measured?.width && m.measured?.height) {
          const cur = measuredMap[m.id];
          if (!cur || cur.width !== m.measured.width || cur.height !== m.measured.height) {
            nextDims[m.id] = { width: m.measured.width, height: m.measured.height };
            hasDimUpdate = true;
          }
        }
      }
      if (hasDimUpdate) {
        setMeasuredMap((cur) => ({ ...cur, ...nextDims }));
      }
      setProject((p) => {
        const nextNodes = p.nodes
          .filter((n) => aliveIds.has(n.id))
          .map((n) => ({ ...n, position: posMap.get(n.id) ?? n.position }));
        const nextEdges = p.edges.filter((e) => aliveIds.has(e.source) && aliveIds.has(e.target));
        const posChanged = nextNodes.some(
          (n, i) => !p.nodes[i] || p.nodes[i].id !== n.id || p.nodes[i].position.x !== n.position.x || p.nodes[i].position.y !== n.position.y
        );
        if (!posChanged && nextEdges.length === p.edges.length && nextNodes.length === p.nodes.length) {
          return p;
        }
        return { ...p, nodes: nextNodes, edges: nextEdges };
      });
    },
    [measuredMap]
  );

  const onEdgesChange: OnEdgesChange = useCallback((changes) => {
    setProject((prev) => {
      const currentEdges: Edge[] = prev.edges.map((e) => ({
        id: e.id,
        source: e.source,
        target: e.target,
        sourceHandle: e.source_port,
        targetHandle: e.target_port,
      }));
      const next = changes.applyTo(currentEdges);
      const kept = new Set(next.map((e) => e.id));
      return {
        ...prev,
        edges: prev.edges.filter((e) => kept.has(e.id)),
      };
    });
  }, []);

  const onConnect = useCallback(
    (connection: Connection) => {
      if (!connection.source || !connection.target) return;
      commitProject((prev) => {
        const srcNode = prev.nodes.find((n) => n.id === connection.source);
        const tgtNode = prev.nodes.find((n) => n.id === connection.target);
        if (!srcNode || !tgtNode) return prev;
        const srcPort = connection.sourceHandle ?? Object.keys(NODE_CATALOG[srcNode.type]?.outputs ?? {})[0] ?? 'data';
        const tgtPort = connection.targetHandle ?? Object.keys(NODE_CATALOG[tgtNode.type]?.inputs ?? {})[0] ?? 'data';
        const id = `${connection.source}-${srcPort}-${connection.target}-${tgtPort}`;
        const existingEdges: Edge[] = prev.edges.map((e) => ({ id: e.id, source: e.source, target: e.target }));
        const merged = addEdge({ ...connection, id }, existingEdges);
        if (merged.length === existingEdges.length) return prev;
        const upstreamCols = inferNodeNumericColumns(srcNode, srcPort, run);
        let updatedNodes = prev.nodes;
        if (upstreamCols.length > 0 && tgtPort === 'data') {
          if (tgtNode.type === 'ols') {
            const { y, x } = resolveOLSColumns(upstreamCols, tgtNode.parameters.y, tgtNode.parameters.x);
            updatedNodes = prev.nodes.map((n) =>
              n.id === tgtNode.id ? { ...n, parameters: { ...n.parameters, y, x } } : n
            );
          } else if (tgtNode.type === 'multiple_ols' || tgtNode.type === 'matrix_ols' || tgtNode.type === 'robust' || tgtNode.type === 'logit') {
            const { y, xs } = resolveMultipleOLSColumns(upstreamCols, tgtNode.parameters.y, tgtNode.parameters.x_cols);
            updatedNodes = prev.nodes.map((n) =>
              n.id === tgtNode.id ? { ...n, parameters: { ...n.parameters, y, x_cols: xs.join(',') } } : n
            );
          }
        }
        return {
          ...prev,
          nodes: updatedNodes,
          edges: [
            ...prev.edges.filter((e) => !(e.target === connection.target && e.target_port === tgtPort)),
            { id, source: connection.source, target: connection.target, source_port: srcPort, target_port: tgtPort },
          ],
        };
      });
    },
    [commitProject, run]
  );

  const handleAddNode = (kind: NodeKind) => {
    const def = NODE_CATALOG[kind];
    if (!def) {
      notify(`Herramienta "${String(kind)}" no encontrada en el catálogo.`);
      return;
    }
    const id = `${kind}_${Date.now().toString(36)}`;
    const offset = (project.nodes.length % 6) * 28;
    const newNode: ProjectNode = {
      id,
      type: kind,
      node_version: '1.0.0',
      label: def.label,
      parameters: { ...def.defaults },
      position: { x: 260 + offset, y: 120 + offset },
      visible: true,
    };
    commitProject((prev) => ({ ...prev, nodes: [...prev.nodes, newNode] }));
    setSelectedNodeId(id);
    setInspectorOpen(true);
    notify(`Nodo "${def.label}" añadido al lienzo.`);
  };

  const handleAddConnectedTool = (
    sourceId: string,
    sourcePort: string,
    targetKind: NodeKind,
    targetPort: string
  ) => {
    const src = project.nodes.find((n) => n.id === sourceId);
    if (!src) return;
    const def = NODE_CATALOG[targetKind];
    if (!def) return;
    const id = `${targetKind}_${Date.now().toString(36)}`;
    const siblingCount = project.edges.filter((e) => e.source === sourceId).length;
    const upstreamCols = inferNodeNumericColumns(src, sourcePort, run);
    const nextParams = { ...def.defaults };
    if (upstreamCols.length > 0 && targetPort === 'data') {
      if (targetKind === 'ols') {
        const { y, x } = resolveOLSColumns(upstreamCols, undefined, undefined);
        nextParams.y = y;
        nextParams.x = x;
      } else if (targetKind === 'multiple_ols' || targetKind === 'matrix_ols' || targetKind === 'robust' || targetKind === 'logit') {
        const { y, xs } = resolveMultipleOLSColumns(upstreamCols, undefined, undefined);
        nextParams.y = y;
        nextParams.x_cols = xs.join(',');
      }
    }
    const newNode: ProjectNode = {
      id,
      type: targetKind,
      node_version: '1.0.0',
      label: def.label,
      parameters: nextParams,
      position: { x: src.position.x + 290, y: src.position.y + (siblingCount % 3 - 1) * 125 },
      visible: true,
    };
    commitProject((prev) => ({
      ...prev,
      nodes: [...prev.nodes, newNode],
      edges: [
        ...prev.edges,
        { id: `${sourceId}-${id}`, source: sourceId, target: id, source_port: sourcePort, target_port: targetPort },
      ],
    }));
    setSelectedNodeId(id);
    setPortPopover(null);
    notify(`"${def.label}" conectado a "${src.label ?? NODE_CATALOG[src.type]?.label ?? src.id}".`);
  };

  const handleUpdateParam = useCallback(
    (nodeId: string, key: string, value: ParamValue) => {
      commitProject((prev) => ({
        ...prev,
        nodes: prev.nodes.map((n) =>
          n.id === nodeId ? { ...n, parameters: { ...n.parameters, [key]: value } } : n
        ),
      }));
    },
    [commitProject]
  );

  const handleDeleteNode = useCallback(
    (nodeId: string) => {
      commitProject((prev) => ({
        ...prev,
        nodes: prev.nodes.filter((n) => n.id !== nodeId),
        edges: prev.edges.filter((e) => e.source !== nodeId && e.target !== nodeId),
      }));
      setSelectedNodeId((cur) => (cur === nodeId ? null : cur));
    },
    [commitProject]
  );

  const handleNewProject = () => {
    const empty: Project = {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'Nuevo proyecto',
      nodes: [],
      edges: [],
    };
    setProject(empty);
    setRun(null);
    setSelectedNodeId(null);
    setLessonStepIdx(0);
    setView('canvas');
    notify('Proyecto nuevo creado.');
  };

  const handleLoadExample = async (ex: ExampleMeta) => {
    const cloned = JSON.parse(JSON.stringify(ex.project)) as Project;
    setProject(cloned);
    setHistory({ past: [], future: [] });
    setLessonStepIdx(0);
    setBvMenuOpen(false);
    setMethodNoteOpen(true);
    const firstModel = cloned.nodes.find(
      (n) =>
        n.type === 'viz_econometric_canvas' ||
        n.type === 'eval_bias_variance' ||
        n.type === 'multiple_ols' ||
        n.type === 'matrix_ols' ||
        n.type === 'ols' ||
        n.type === 'logit' ||
        n.type === 'iv2sls'
    );
    setSelectedNodeId(firstModel?.id ?? cloned.nodes[0]?.id ?? null);
    setView('canvas');
    await runProject(cloned);
    notify(`Ejemplo "${ex.title}" cargado y ejecutado.`);
  };

  const handleSaveCurrentProject = (title: string) => {
    const record: SavedProjectRecord = {
      id: crypto.randomUUID(),
      title,
      updatedAt: new Date().toISOString(),
      project: { ...project, title },
    };
    setProject((p) => ({ ...p, title }));
    setSavedProjects((prev) => [record, ...prev]);
    notify(`Proyecto "${title}" guardado.`);
  };

  const handleOpenSavedProject = async (rec: SavedProjectRecord) => {
    const { project: clean, droppedCount } = normalizeProject(rec.project);
    setProject(clean);
    setSelectedNodeId(clean.nodes[0]?.id ?? null);
    setLessonStepIdx(0);
    setView('canvas');
    await runProject(clean);
    notify(
      droppedCount > 0
        ? `Proyecto "${rec.title}" abierto (${droppedCount} nodo(s) obsoleto(s) omitido(s)).`
        : `Proyecto "${rec.title}" abierto.`
    );
  };

  const handleImportJSON = (text: string) => {
    const parsed = JSON.parse(text) as Project;
    if (!parsed || !Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) {
      throw new Error('Estructura de proyecto JSON inválida.');
    }
    const { project: clean, droppedCount } = normalizeProject(parsed);
    setProject(clean);
    setView('canvas');
    void runProject(clean);
    notify(
      droppedCount > 0
        ? `Proyecto "${clean.title || 'Importado'}" cargado (${droppedCount} nodo(s) no reconocido(s) omitido(s)).`
        : `Proyecto "${clean.title || 'Importado'}" cargado.`
    );
  };

  const selectedNode = useMemo(
    () => project.nodes.find((n) => n.id === selectedNodeId) ?? null,
    [project.nodes, selectedNodeId]
  );

  // Upstream numeric columns for dynamic pickers in Inspector (infers Banco Mundial aliases even before running)
  const availableColumns = useMemo(() => {
    if (!selectedNode) return [];
    const upstream = getUpstreamNumericColumns(project, selectedNode.id, run);
    if (upstream.length > 0) return upstream;
    const selfDs = run?.nodes[selectedNode.id]?.datasets?.data;
    return selfDs?.numericColumns ?? [];
  }, [selectedNode, project, run]);

  // First available fitted model for top toolbar Equation / AI buttons
  const primaryModelNode = useMemo(() => {
    if (selectedNode && run?.nodes[selectedNode.id]?.model) return selectedNode;
    return project.nodes.find((n) => run?.nodes[n.id]?.model) ?? null;
  }, [selectedNode, project.nodes, run]);

  // Filtered tool palette
  const groupedTools = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    return CATEGORY_ORDER.map((category) => ({
      category,
      items: Object.values(NODE_CATALOG).filter(
        (t) =>
          t.category === category &&
          (!q || t.label.toLowerCase().includes(q) || t.detail.toLowerCase().includes(q))
      ),
    })).filter((g) => g.items.length > 0);
  }, [paletteQuery]);

  // Visible results for Dashboard
  const visibleResults = useMemo(
    () =>
      project.nodes.filter((n) => n.visible !== false && run?.nodes[n.id]?.output),
    [project.nodes, run]
  );

  const hiddenCount = useMemo(
    () => project.nodes.filter((n) => n.visible === false && run?.nodes[n.id]?.output).length,
    [project.nodes, run]
  );

  const equationModel = equationNodeId ? run?.nodes[equationNodeId]?.model : null;
  const equationLabel = equationNodeId
    ? project.nodes.find((n) => n.id === equationNodeId)?.label ?? 'Modelo'
    : '';

  const aiTargetNode = aiNodeId ? project.nodes.find((n) => n.id === aiNodeId) : null;
  const aiTargetOutput = aiNodeId ? run?.nodes[aiNodeId]?.output : null;
  const failedCount = useMemo(
    () => (run ? Object.values(run.nodes).filter((n) => n.status === 'failed').length : 0),
    [run]
  );

  return (
    <div className="h-screen flex flex-col bg-[#0d141e] text-[#e4edf5] overflow-hidden print:h-auto print:overflow-visible print:bg-white print:text-[#0f172a]">
      <header className="topbar print:hidden">
        <button className="brand" onClick={()=>setView('studio')}><ChartNoAxesCombined/>QL-ECNMetrics <span className="version">v{APP_VERSION}</span></button>
        <nav aria-label="Secciones">
          {([
            ['studio','Explorar',LayoutDashboard],['canvas','Flujo',Workflow],
            ['results','Resultados',ChartNoAxesCombined],['report','Informe',FileText],
            ['examples','Ejemplos',BookOpen],['projects','Proyectos',FolderOpen]
          ] as const).map(([key,label,Icon])=>
            <button key={key} aria-current={view===key?'page':undefined} onClick={()=>setView(key)}><Icon size={15}/>{label}</button>)}
        </nav>
        {view==='studio'?<span className="local">● Motor Rust</span>:
          <button className="primary action" disabled={isRunning||!project.nodes.length} onClick={()=>void runProject(project)}><Play size={14}/>{isRunning?'Calculando…':'Ejecutar'}</button>}
      </header>
      {/* Secondary Workspace Toolbar (only on Canvas / Results) */}
      {(view === 'canvas' || view === 'results') && (
        <div className="h-11 shrink-0 flex items-center justify-between gap-3 px-4 border-b border-[#1c2b3d] bg-[#0e1621] overflow-x-auto">
          <div className="flex items-center gap-2 shrink-0">
            {view === 'canvas' && (
              <button
                type="button"
                onClick={() => setPaletteOpen((o) => !o)}
                aria-label="Alternar biblioteca de herramientas"
                className="p-1.5 rounded border border-[#243549] text-[#98b0c7] hover:text-[#e4edf5] hover:border-[#354c66]"
              >
                <PanelLeft className="w-3.5 h-3.5" />
              </button>
            )}
            <span className="text-xs font-medium text-[#cbd5e1] truncate max-w-[180px] sm:max-w-[260px]">
              {project.title}
            </span>
            <span className="hidden sm:inline text-xs text-[#6e88a1] tabular-nums">
              · {project.nodes.length} nodos · {project.edges.length} enlaces
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={handleUndo}
              disabled={!history.past.length}
              aria-label="Deshacer"
              className="p-1.5 rounded text-[#98b0c7] hover:text-[#e4edf5] disabled:opacity-35"
            >
              <Undo2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={handleRedo}
              disabled={!history.future.length}
              aria-label="Rehacer"
              className="p-1.5 rounded text-[#98b0c7] hover:text-[#e4edf5] disabled:opacity-35"
            >
              <Redo2 className="w-3.5 h-3.5" />
            </button>
            <div className="h-4 w-px bg-[#243549] mx-1" />
            <button
              type="button"
              onClick={handleNewProject}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs text-[#cbd5e1] hover:bg-[#172334] whitespace-nowrap"
            >
              <FilePlus2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Nuevo</span>
            </button>
            <button
              type="button"
              data-testid="bv-lab-menu-button"
              onClick={() => setBvMenuOpen((o) => !o)}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded border text-xs whitespace-nowrap transition-colors ${
                bvMenuOpen
                  ? 'border-[#6cc9ac] bg-[#1a352c] text-[#6cc9ac]'
                  : 'border-[#2b3f57] bg-[#142030] text-[#cbd5e1] hover:border-[#6cc9ac]'
              }`}
            >
              <BookOpen className="w-3.5 h-3.5" />
              <span>Bias-Variance Lab</span>
              <ChevronDown className="w-3 h-3" />
            </button>
            <button
              type="button"
              disabled={!primaryModelNode}
              onClick={() => primaryModelNode && setEquationNodeId(primaryModelNode.id)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs text-[#facc15] hover:bg-[#172334] disabled:opacity-40 whitespace-nowrap"
            >
              <Sigma className="w-3.5 h-3.5" />
              Ecuación
            </button>
            <button
              type="button"
              disabled={!primaryModelNode && !(selectedNode && run?.nodes[selectedNode.id]?.output)}
              onClick={() => {
                const target =
                  selectedNode && run?.nodes[selectedNode.id]?.output
                    ? selectedNode.id
                    : primaryModelNode?.id ?? null;
                setAiNodeId(target);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs text-[#c4b5fd] hover:bg-[#1e1a30] disabled:opacity-40 whitespace-nowrap"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Analista IA
            </button>
            <button
              type="button"
              onClick={() => downloadJSON(`${project.title.toLowerCase().replace(/\s+/g, '-')}.json`, project)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs text-[#cbd5e1] hover:bg-[#172334] whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Exportar JSON</span>
            </button>
            {view === 'canvas' && (
              <button
                type="button"
                onClick={() => setFocusMode((f) => !f)}
                aria-label={focusMode ? 'Salir de pantalla completa' : 'Expandir canvas'}
                className="hidden sm:inline-flex items-center gap-1 px-2 py-1 rounded text-xs text-[#cbd5e1] hover:bg-[#172334] whitespace-nowrap"
              >
                {focusMode ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <main className="flex-1 min-h-0 overflow-hidden print:overflow-visible">
        <div hidden={view!=='studio'} className="h-full">
          <Studio open={next=>{
            if((history.past.length || project.lesson) && !window.confirm('¿Reemplazar el flujo actual? Los cambios sin guardar se perderán.'))return;
            setHistory({past:[project],future:[]});
            setLessonStepIdx(0);
            setSelectedNodeId('model');
            setRun(null);
            handleImportJSON(JSON.stringify(next));
          }}/>
        </div>
        {view === 'canvas' && (
          <div className="h-full flex relative">
            {/* Left Tool Palette */}
            {paletteOpen && !focusMode && (
              <aside className="hidden md:flex w-[248px] shrink-0 flex-col border-r border-[#243549] bg-[#101824] overflow-hidden">
                <div className="p-3 border-b border-[#243549]">
                  <div className="relative">
                    <Search className="w-3.5 h-3.5 text-[#6e88a1] absolute left-2.5 top-1/2 -translate-y-1/2" />
                    <input
                      type="search"
                      value={paletteQuery}
                      onChange={(e) => setPaletteQuery(e.target.value)}
                      placeholder="Buscar herramienta..."
                      aria-label="Buscar herramienta"
                      className="w-full pl-8 pr-2.5 py-1.5 rounded-md border border-[#243549] bg-[#0d1520] text-xs text-[#e4edf5] focus:border-[#6cc9ac] focus:outline-none"
                    />
                  </div>
                </div>
                <div className="flex-1 overflow-y-auto p-3 space-y-4">
                  {groupedTools.map((group) => (
                    <div key={group.category} className="space-y-1">
                      <div className="text-[11px] font-medium text-[#8fa8c1] px-1.5 pb-1">
                        {group.category}
                      </div>
                      {group.items.map((tool) => (
                        <button
                          key={tool.kind}
                          type="button"
                          onClick={() => handleAddNode(tool.kind)}
                          className="w-full text-left px-2 py-1.5 rounded-md hover:bg-[#172334] transition-colors flex items-center justify-between gap-2 group"
                        >
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-[#e4edf5] truncate">
                              {tool.label}
                            </div>
                          </div>
                          <Plus className="w-3 h-3 text-[#6e88a1] opacity-0 group-hover:opacity-100 shrink-0" />
                        </button>
                      ))}
                    </div>
                  ))}
                </div>
                {/* Cerebro Constructor Dock (QL-ECNMetrics signature feature) */}
                <div className="p-2.5 border-t border-[#243549] shrink-0 bg-[#0d141e]">
                  <button
                    type="button"
                    onClick={() => {
                      setBrainPrompt('');
                      setBrainOpen(true);
                    }}
                    className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg border border-[#5b4b7a] bg-[#191428] hover:border-[#c49af8] hover:bg-[#231c33] transition-colors text-left"
                  >
                    <span className="w-7 h-7 rounded-md bg-[#2a2040] text-[#c49af8] flex items-center justify-center shrink-0">
                      <Workflow className="w-4 h-4" />
                    </span>
                    <span className="min-w-0 flex-1 leading-tight">
                      <span className="block text-xs font-semibold text-[#e9ddff] truncate">
                        Cerebro Constructor
                      </span>
                      <span className="block text-[10px] text-[#a797c7] truncate">
                        Construye un flujo
                      </span>
                    </span>
                    <ChevronRight className="w-3.5 h-3.5 text-[#a797c7] shrink-0" />
                  </button>
                </div>
              </aside>
            )}

            {/* Center DAG Canvas */}
            <div className="flex-1 min-w-0 flex flex-col relative">
              {/* Guided Lesson Banner */}
              {project.lesson && activeLessonStep && (
                <div className="shrink-0 flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-2.5 border-b border-[#2b3f57] bg-[#132030] text-xs">
                  <div className="space-y-0.5 min-w-0">
                    <div className="text-[#facc15] font-medium">
                      {project.lesson.module} · Paso {lessonStepIdx + 1} de {project.lesson.steps.length}: {activeLessonStep.title}
                    </div>
                    <p className="text-[#cbd5e1] truncate sm:whitespace-normal">{activeLessonStep.instruction}</p>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      disabled={lessonStepIdx === 0}
                      onClick={() => {
                        const prev = lessonStepIdx - 1;
                        setLessonStepIdx(prev);
                        setSelectedNodeId(project.lesson!.steps[prev].node_id);
                      }}
                      aria-label="Paso anterior"
                      className="p-1.5 rounded border border-[#2b3f57] text-[#cbd5e1] hover:border-[#6cc9ac] disabled:opacity-40"
                    >
                      <ChevronLeft className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedNodeId(activeLessonStep.node_id);
                        void runProject(project, activeLessonStep.node_id, run);
                      }}
                      className="px-2.5 py-1.5 rounded bg-[#1c3a32] border border-[#3b6f5e] text-[#6cc9ac] font-medium whitespace-nowrap"
                    >
                      Ejecutar hasta aquí
                    </button>
                    <button
                      type="button"
                      disabled={lessonStepIdx >= project.lesson.steps.length - 1}
                      onClick={() => {
                        const next = lessonStepIdx + 1;
                        setLessonStepIdx(next);
                        setSelectedNodeId(project.lesson!.steps[next].node_id);
                      }}
                      aria-label="Siguiente paso"
                      className="p-1.5 rounded border border-[#2b3f57] text-[#cbd5e1] hover:border-[#6cc9ac] disabled:opacity-40"
                    >
                      <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              )}

              {/* Collapsible Pedagogical Method Note Card */}
              {project.methodNote && (
                <div className="shrink-0 border-b border-[#2b3f57] bg-[#121e2d] text-xs">
                  <button
                    type="button"
                    onClick={() => setMethodNoteOpen((o) => !o)}
                    className="w-full flex items-center justify-between gap-2 px-4 py-2 text-left hover:bg-[#172638] transition-colors"
                  >
                    <span className="flex items-center gap-2 font-medium text-[#6cc9ac] truncate">
                      <BookOpen className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">{project.methodNote.title}</span>
                    </span>
                    {methodNoteOpen ? (
                      <ChevronUp className="w-3.5 h-3.5 text-[#8fa8c1] shrink-0" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5 text-[#8fa8c1] shrink-0" />
                    )}
                  </button>
                  {methodNoteOpen && (
                    <div className="px-4 pb-2.5 space-y-1.5 text-[11px] text-[#cbd5e1]">
                      <p className="leading-relaxed">{project.methodNote.objective}</p>
                      {project.methodNote.formula && (
                        <div className="font-mono text-[#facc15] bg-[#0d1520] border border-[#243549] rounded px-2.5 py-1 inline-block max-w-full overflow-x-auto">
                          {project.methodNote.formula}
                        </div>
                      )}
                      <ul className="list-disc pl-4 space-y-0.5 text-[#98b0c7]">
                        {project.methodNote.warnings.map((w, idx) => (
                          <li key={idx}>{w}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              <div className="flex-1 min-h-0 relative" data-testid="dag-canvas">
                {project.nodes.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center p-6 text-center space-y-4">
                    <div className="space-y-1.5 max-w-md">
                      <h2 className="text-lg font-semibold text-[#e4edf5]">Lienzo vacío</h2>
                      <p className="text-sm text-[#98b0c7]">
                        Añade una fuente de datos desde la biblioteca izquierda o comienza con el ejemplo clásico de ingreso y consumo.
                      </p>
                    </div>
                    <div className="flex flex-wrap justify-center gap-2">
                      <button
                        type="button"
                        onClick={() => handleAddNode('simulate')}
                        className="px-4 py-2 rounded-md bg-[#6cc9ac] text-[#0d141e] text-xs font-semibold hover:bg-[#7dd6ba]"
                      >
                        Añadir datos simulados
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          const starter = createStarterProject();
                          setProject(starter);
                          setSelectedNodeId('model');
                          void runProject(starter);
                        }}
                        className="px-4 py-2 rounded-md border border-[#354c66] bg-[#141f2e] text-xs font-medium text-[#e4edf5] hover:border-[#6cc9ac]"
                      >
                        Cargar Ingreso y consumo
                      </button>
                    </div>
                  </div>
                ) : (
                  <ReactFlow
                    nodes={flowNodes}
                    edges={flowEdges}
                    nodeTypes={nodeTypes}
                    onNodesChange={onNodesChange}
                    onEdgesChange={onEdgesChange}
                    onConnect={onConnect}
                    onNodeClick={(_, node) => {
                      setSelectedNodeId(node.id);
                      setInspectorOpen(true);
                    }}
                    onPaneClick={() => {
                      setPortPopover(null);
                    }}
                    fitView
                    fitViewOptions={{ padding: 0.22 }}
                    minZoom={0.35}
                    maxZoom={1.7}
                  >
                    <Background variant={BackgroundVariant.Dots} gap={22} size={1.2} color="#1f2f44" />
                    <Controls showInteractive={false} />
                    <MiniMap
                      nodeColor="#2d445f"
                      maskColor="rgba(13, 20, 30, 0.72)"
                      className="hidden sm:block"
                    />
                  </ReactFlow>
                )}

                {/* Port double-click suggestion popover */}
                {portPopover && (
                  <div
                    className="fixed z-40 w-72 max-h-80 overflow-y-auto rounded-lg border border-[#3b5775] bg-[#121c2a] shadow-2xl p-3 space-y-2"
                    style={{
                      left: Math.min(portPopover.x + 8, window.innerWidth - 300),
                      top: Math.min(portPopover.y + 8, window.innerHeight - 330),
                    }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[#e4edf5]">Añadir herramienta conectada</span>
                      <button
                        type="button"
                        onClick={() => setPortPopover(null)}
                        aria-label="Cerrar sugerencias"
                        className="text-[#98b0c7] hover:text-white"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <div className="space-y-1">
                      {getNextTools(
                        project.nodes.find((n) => n.id === portPopover.sourceId)?.type ?? 'simulate',
                        portPopover.sourcePort
                      ).map(({ tool, targetPort }) => (
                        <button
                          key={tool.kind}
                          type="button"
                          onClick={() =>
                            handleAddConnectedTool(
                              portPopover.sourceId,
                              portPopover.sourcePort,
                              tool.kind,
                              targetPort
                            )
                          }
                          className="w-full text-left px-2.5 py-2 rounded border border-[#243549] bg-[#172334] hover:border-[#6cc9ac] transition-colors"
                        >
                          <div className="text-xs font-medium text-[#e4edf5]">{tool.label}</div>
                          <div className="text-[11px] text-[#8fa8c1] truncate">{tool.detail}</div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Right Inspector Panel */}
            {inspectorOpen && !focusMode && (
              <div className="hidden lg:block w-[320px] shrink-0 h-full">
                <InspectorPanel
                  node={selectedNode}
                  availableColumns={availableColumns}
                  result={selectedNode ? run?.nodes[selectedNode.id] : undefined}
                  isRunning={isRunning}
                  onUpdateParam={handleUpdateParam}
                  onUpdateLabel={handleUpdateLabel}
                  onRunUpTo={(id) => void runProject(project, id, run)}
                  onDeleteNode={handleDeleteNode}
                  onOpenEquation={(id) => setEquationNodeId(id)}
                  onOpenAI={(id) => setAiNodeId(id)}
                  onAddConnectedTool={handleAddConnectedTool}
                />
              </div>
            )}
          </div>
        )}

        {view === 'results' && (
          <div className="h-full overflow-y-auto p-5 md:p-8">
            <div className="max-w-6xl mx-auto space-y-6">
              <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#243549] pb-4">
                <div>
                  <h1 className="text-2xl font-semibold text-[#e4edf5]">Panel de resultados</h1>
                  <p className="text-xs text-[#98b0c7] mt-1 tabular-nums">
                    {project.title} · {visibleResults.length} salidas visibles
                    {hiddenCount > 0 ? ` · ${hiddenCount} ocultas con el botón de ojo en el canvas` : ''}
                    {run ? ` · Ejecutado ${new Date(run.timestamp).toLocaleTimeString('es-ES')}` : ''}
                  </p>
                </div>
                {primaryModelNode && (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setEquationNodeId(primaryModelNode.id)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#354c66] bg-[#141f2e] text-xs text-[#facc15] hover:border-[#facc15]"
                    >
                      <Sigma className="w-3.5 h-3.5" />
                      Ver ecuación
                    </button>
                    <button
                      type="button"
                      onClick={() => setAiNodeId(primaryModelNode.id)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#4c3e75] bg-[#1e1a30] text-xs text-[#d6c8ff] hover:border-[#a78bfa]"
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      Interpretar con IA
                    </button>
                  </div>
                )}
              </div>

              {visibleResults.length === 0 ? (
                <div className="py-16 text-center space-y-3 border border-dashed border-[#243549] rounded-lg">
                  <p className="text-sm text-[#98b0c7]">
                    No hay salidas visibles todavía. Pulsa Ejecutar o activa el icono de ojo en los nodos del canvas.
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      setView('canvas');
                      void runProject(project);
                    }}
                    className="px-4 py-2 rounded-md bg-[#6cc9ac] text-[#0d141e] text-xs font-semibold"
                  >
                    Ejecutar flujo
                  </button>
                </div>
              ) : (
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
                  {visibleResults.map((node) => {
                    const res = run!.nodes[node.id]!;
                    return (
                      <section
                        key={node.id}
                        className="rounded-lg border border-[#243549] bg-[#121c2a] p-5 space-y-3 min-w-0"
                      >
                        <header className="flex items-center justify-between gap-3 border-b border-[#1c2b3d] pb-2.5">
                          <div className="min-w-0">
                            <div className="text-[11px] text-[#8fa8c1]">{NODE_CATALOG[node.type]?.category ?? 'Nodo'}</div>
                            <h2 className="text-sm font-semibold text-[#e4edf5] truncate">
                              {node.label ?? NODE_CATALOG[node.type]?.label ?? String(node.type ?? node.id)}
                            </h2>
                          </div>
                          <div className="flex items-center gap-1.5 shrink-0">
                            {res.model && (
                              <button
                                type="button"
                                onClick={() => setEquationNodeId(node.id)}
                                aria-label={`Ver ecuación de ${node.label ?? node.id}`}
                                className="p-1.5 rounded text-[#facc15] hover:bg-[#1e2d42]"
                              >
                                <Sigma className="w-3.5 h-3.5" />
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => setAiNodeId(node.id)}
                              aria-label={`Analizar ${node.label ?? node.id} con IA`}
                              className="p-1.5 rounded text-[#a78bfa] hover:bg-[#1e1a30]"
                            >
                              <Sparkles className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => toggleNodeVisibility(node.id)}
                              aria-label={`Ocultar ${node.label ?? node.id} de resultados`}
                              className="p-1.5 rounded text-[#98b0c7] hover:text-white hover:bg-[#1e2d42]"
                            >
                              <Eye className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </header>
                        <ResultView output={res.output!} />
                      </section>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {view === 'report' && (
          <ReportView
            project={project}
            run={run}
            isRunning={isRunning}
            onRunAll={() => void runProject(project)}
            onBackToCanvas={() => setView('canvas')}
          />
        )}

        {view === 'examples' && (
          <div className="h-full overflow-y-auto">
            <ExamplesView onLoadExample={(ex) => void handleLoadExample(ex)} />
          </div>
        )}

        {view === 'projects' && (
          <div className="h-full overflow-y-auto">
            <ProjectsView
              currentProject={project}
              savedProjects={savedProjects}
              onSaveCurrent={handleSaveCurrentProject}
              onOpenProject={(rec) => void handleOpenSavedProject(rec)}
              onDeleteProject={(id) =>
                setSavedProjects((prev) =>
                  prev.map((p) => (p.id === id ? { ...p, deletedAt: new Date().toISOString() } : p))
                )
              }
              onRestoreProject={(id) =>
                setSavedProjects((prev) =>
                  prev.map((p) => (p.id === id ? { ...p, deletedAt: undefined } : p))
                )
              }
              onPurgeProject={(id) =>
                setSavedProjects((prev) => prev.filter((p) => p.id !== id))
              }
              onImportProjectJSON={handleImportJSON}
              onExportProjectJSON={(p) =>
                downloadJSON(`${p.title.toLowerCase().replace(/\s+/g, '-')}.json`, p)
              }
            />
          </div>
        )}
      </main>

      {/* Modals & Drawers */}
      {equationModel && (
        <EquationDialog
          model={equationModel}
          label={equationLabel}
          onClose={() => setEquationNodeId(null)}
        />
      )}

      {aiTargetOutput && aiTargetNode && (
        <AIAnalystDrawer
          nodeLabel={aiTargetNode.label ?? NODE_CATALOG[aiTargetNode.type]?.label ?? String(aiTargetNode.type ?? aiTargetNode.id)}
          output={aiTargetOutput}
          onClose={() => setAiNodeId(null)}
        />
      )}

      {brainOpen && (
        <BrainPanel
          initialPrompt={brainPrompt}
          onRepair={() => {
            setBrainOpen(false);
            setRepairOpen(true);
          }}
          onOpen={(next) => {
            setProject(next);
            setHistory({ past: [], future: [] });
            setSelectedNodeId(next.nodes[0]?.id ?? null);
            setBrainOpen(false);
            setView('canvas');
            notify(`Blueprint "${next.title}" cargado en el canvas.`);
          }}
          onRun={(next) => {
            setProject(next);
            setHistory({ past: [], future: [] });
            setSelectedNodeId(next.nodes[0]?.id ?? null);
            setBrainOpen(false);
            setView('canvas');
            void runProject(next);
            notify(`Blueprint "${next.title}" ejecutado.`);
          }}
          onClose={() => setBrainOpen(false)}
        />
      )}

      {repairOpen && (
        <RepairPanel
          project={project}
          onApply={(next, andRun) => {
            setProject({ ...next, lesson: project.lesson });
            setRepairOpen(false);
            notify('Ajustes del Cerebro Constructor aplicados al flujo.');
            if (andRun) void runProject({ ...next, lesson: project.lesson });
          }}
          onClose={() => setRepairOpen(false)}
        />
      )}

      {bvMenuOpen && (
        <div
          className="fixed inset-0 z-50"
          onClick={() => setBvMenuOpen(false)}
        >
          <div
            role="menu"
            aria-label="Ejemplos Precargados (Bias-Variance Lab)"
            onClick={(e) => e.stopPropagation()}
            className="absolute top-[102px] right-4 sm:right-24 w-[min(92vw,420px)] rounded-xl border border-[#2d455e] bg-[#101926] shadow-2xl overflow-hidden"
          >
            <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-[#243549] bg-[#132030]">
              <div>
                <div className="text-xs font-semibold text-[#e4edf5]">
                  Ejemplos Precargados (Bias-Variance Lab)
                </div>
                <div className="text-[10px] text-[#8fa8c1]">
                  Sesgo, Varianza, Capacidad y Regularización · EUR/USD 15Y
                </div>
              </div>
              <button
                type="button"
                onClick={() => setBvMenuOpen(false)}
                aria-label="Cerrar menú Bias-Variance Lab"
                className="p-1 rounded text-[#8fa8c1] hover:text-[#e4edf5]"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="divide-y divide-[#1c2b3d] max-h-[65vh] overflow-y-auto">
              {BIAS_VARIANCE_PRESETS.map((ex) => (
                <button
                  key={ex.id}
                  type="button"
                  role="menuitem"
                  onClick={() => void handleLoadExample(ex)}
                  className="w-full text-left px-3.5 py-2.5 hover:bg-[#172638] transition-colors space-y-0.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-mono font-semibold text-[#6cc9ac] truncate">
                      {ex.title}
                    </span>
                    <span className="text-[10px] font-mono text-[#facc15] shrink-0">
                      {ex.module}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#98b0c7] leading-snug">
                    {ex.description}
                  </p>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Floating Cerebro Tutor assistant */}
      {view!=='studio' && <BrainAssistant
        selectedType={selectedNode?.type}
        onAddTool={handleAddNode}
        onOpenExample={(id) => {
          const found = EXAMPLE_PROJECTS.find((e) => e.id === id);
          if (found) void handleLoadExample(found);
        }}
        onSendToBuilder={(q) => {
          setBrainPrompt(q);
          setBrainOpen(true);
        }}
      />}

      {/* Compact QL-ECNMetrics Footer with Repair trigger on errors */}
      <footer className="h-7 shrink-0 border-t border-[#1c2b3d] bg-[#0b121b] px-4 flex items-center justify-between gap-3 text-[11px] text-[#7c94ad]">
        <div className="flex items-center gap-2 min-w-0 truncate">
          {failedCount > 0 ? (
            <>
              <span className="inline-flex items-center gap-1 text-[#fca5a5]">
                <CircleAlert className="w-3.5 h-3.5 shrink-0" />
                {failedCount} nodo{failedCount === 1 ? '' : 's'} con error
              </span>
              <button
                type="button"
                onClick={() => setRepairOpen(true)}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-[#5b4b7a] bg-[#231c33] text-[#e9ddff] hover:border-[#c49af8] whitespace-nowrap"
              >
                <Wrench className="w-3 h-3" />
                Reparar con el Constructor
              </button>
            </>
          ) : (
            <span className="truncate">
              {Object.keys(NODE_CATALOG).length} herramientas · {EXAMPLE_PROJECTS.length} recorridos · Glosario 135 términos
            </span>
          )}
        </div>
        <span className="shrink-0 font-mono text-[10px] text-[#6e88a1]">
          QL-ECNMetrics v{APP_VERSION}
          {buildMeta ? ` · ${buildMeta.commit} · ${buildMeta.buildDate}` : ''}
        </span>
      </footer>

      {/* Non-intrusive transient toast */}
      {toast && (
        <div
          role="status"
          className="fixed bottom-10 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-md border border-[#3b5775] bg-[#142030] text-xs text-[#e4edf5] shadow-xl"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
