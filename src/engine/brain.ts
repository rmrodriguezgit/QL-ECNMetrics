import glossaryRaw from '../data/glossary.json' with { type: 'json' };
import fredCatalogRaw from '../data/fredCatalog.json' with { type: 'json' };
import { APP_VERSION, NODE_CATALOG } from './catalog';
import { EXAMPLE_PROJECTS } from './examples';
import {
  BrainAction,
  BrainAskResponse,
  BrainBlueprintStep,
  BrainPlanResponse,
  BrainSource,
  NodeKind,
  ParamValue,
  Project,
  ProjectEdge,
  ProjectNode,
} from './types';

interface GlossaryEntry {
  term: string;
  what: string;
  how: string;
}

interface FredItem {
  id: string;
  title: string;
  group: string;
  units: string;
  frequency: string;
}

const GLOSSARY_TERMS = ((glossaryRaw as { terms?: Record<string, GlossaryEntry> }).terms ?? {});
const FRED_ITEMS = ((fredCatalogRaw as { items?: FredItem[] }).items ?? []);

const STOPWORDS = new Set([
  'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'de', 'del', 'al', 'y', 'o',
  'en', 'por', 'para', 'con', 'sin', 'sobre', 'que', 'qué', 'como', 'cómo', 'cual',
  'cuál', 'es', 'son', 'ser', 'se', 'su', 'sus', 'mi', 'mis', 'tu', 'tus', 'este',
  'esta', 'ese', 'esa', 'esto', 'eso', 'me', 'te', 'lo', 'le', 'mas', 'más', 'muy',
  'hay', 'use', 'uso', 'usar', 'hacer', 'hace', 'veo', 'ver', 'esta', 'está', 'están',
]);

export function foldText(text: string): string {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9_.\s-]/g, ' ');
}

export function tokenize(text: string): string[] {
  return foldText(text)
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2 && !STOPWORDS.has(t));
}

export interface RetrievalCard {
  id: string;
  kind: BrainSource['kind'];
  title: string;
  text: string;
  toolKind?: NodeKind;
  exampleId?: string;
}

let cachedCards: RetrievalCard[] | null = null;

export function getKnowledgeCards(): RetrievalCard[] {
  if (cachedCards) return cachedCards;
  const cards: RetrievalCard[] = [];

  // Tool catalog cards
  for (const def of Object.values(NODE_CATALOG)) {
    cards.push({
      id: `tool:${def.kind}`,
      kind: 'tool',
      title: def.label,
      toolKind: def.kind,
      text: `${def.label} (${def.kind}). Categoría: ${def.category}. ${def.detail}. ${def.explanation}`,
    });
  }

  // Real 135-term glossary from QL-EconometricsIA
  for (const [key, entry] of Object.entries(GLOSSARY_TERMS)) {
    cards.push({
      id: `concept:${key}`,
      kind: 'concept',
      title: entry.term,
      text: `${entry.term}: ${entry.what} Cómo interpretarlo: ${entry.how}`,
    });
  }

  // Executable examples / modules
  for (const ex of EXAMPLE_PROJECTS) {
    cards.push({
      id: `example:${ex.id}`,
      kind: 'example',
      title: `${ex.module} · ${ex.title}`,
      exampleId: ex.id,
      text: `Módulo ${ex.module}. ${ex.title} (${ex.category}). ${ex.description}. Herramientas: ${ex.tools.join(', ')}.`,
    });
  }

  cachedCards = cards;
  return cards;
}

export function retrieveCards(query: string, selectedType?: NodeKind, limit = 6): RetrievalCard[] {
  const cards = getKnowledgeCards();
  const qTokens = tokenize(query);
  const foldedQuery = foldText(query);
  const refersToSelected =
    Boolean(selectedType) && /\b(este|esta|el|la)\s+(nodo|herramienta|bloque|paso)\b/.test(foldedQuery);

  // Compute IDF across cards
  const df = new Map<string, number>();
  const cardTokenSets = cards.map((card) => {
    const tokens = tokenize(`${card.title} ${card.title} ${card.text}`);
    const unique = new Set(tokens);
    for (const tok of unique) {
      df.set(tok, (df.get(tok) ?? 0) + 1);
    }
    return { card, tokens, unique };
  });

  const N = cards.length;
  const scored = cardTokenSets.map(({ card, tokens, unique }) => {
    let score = 0;
    if (refersToSelected && card.toolKind === selectedType) {
      score += 12;
    }
    const foldedTitle = foldText(card.title);
    for (const qt of qTokens) {
      if (foldedTitle.includes(qt)) score += 3.5;
      if (unique.has(qt)) {
        const tf = tokens.filter((t) => t === qt).length;
        const idf = Math.log(1 + (N - (df.get(qt) ?? 0) + 0.5) / ((df.get(qt) ?? 0) + 0.5));
        score += idf * (1 + Math.log(1 + tf));
      } else if (foldedTitle.includes(qt.slice(0, Math.max(4, qt.length - 1))) && qt.length >= 5) {
        score += 1.2;
      }
    }
    return { card, score };
  });

  return scored
    .filter((item) => item.score > 0.4)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map((item) => item.card);
}

export function buildGroundedAnswer(
  question: string,
  selectedType?: NodeKind,
  fallbackReason: string | null = null
): BrainAskResponse {
  const hits = retrieveCards(question, selectedType, 6);
  const sources: BrainSource[] = hits.map((c) => ({
    id: c.id,
    kind: c.kind,
    title: c.title,
  }));

  const actions: BrainAction[] = [];
  const seenTools = new Set<NodeKind>();
  const seenExamples = new Set<string>();
  for (const hit of hits) {
    if (hit.toolKind && !seenTools.has(hit.toolKind) && actions.length < 3) {
      seenTools.add(hit.toolKind);
      actions.push({ type: 'add_tool', kind: hit.toolKind, label: hit.title });
    } else if (hit.exampleId && !seenExamples.has(hit.exampleId) && actions.length < 4) {
      seenExamples.add(hit.exampleId);
      actions.push({ type: 'open_example', id: hit.exampleId, label: hit.title });
    }
  }

  let answer = '';
  if (hits.length === 0) {
    answer =
      'No encontré fichas exactas para esa consulta en el catálogo, el glosario o los recorridos actuales. Prueba preguntar por un concepto (p. ej. **p-valor**, **heterocedasticidad**, **VIF**, **ARIMA**), una herramienta (**OLS**, **FRED**, **Banco Mundial**) o un módulo (**C10**, **F01**).';
  } else {
    const paragraphs: string[] = [];
    const concepts = hits.filter((h) => h.kind === 'concept').slice(0, 2);
    const tools = hits.filter((h) => h.kind === 'tool').slice(0, 2);
    const examples = hits.filter((h) => h.kind === 'example').slice(0, 2);

    for (const c of concepts) {
      paragraphs.push(`**${c.title}**: ${c.text.replace(`${c.title}: `, '')}`);
    }
    if (tools.length > 0) {
      paragraphs.push(
        tools
          .map((t) => {
            const def = t.toolKind ? NODE_CATALOG[t.toolKind] : null;
            return def ? `**${def.label}**: ${def.explanation}` : `**${t.title}**: ${t.text}`;
          })
          .join('\n\n')
      );
    }
    if (examples.length > 0 && paragraphs.length < 3) {
      paragraphs.push(
        `Recorrido relacionado: **${examples[0].title}** (${examples[0].text.split('. ').slice(2, 3).join('')}).`
      );
    }
    answer = paragraphs.join('\n\n');
  }

  const followUp = hits.some((h) => h.toolKind === 'ols' || h.toolKind === 'multiple_ols')
    ? ['¿Qué mide el VIF?', '¿Cómo interpreto Breusch–Pagan?', '¿Cuándo conviene usar HC3?']
    : hits.some((h) => h.toolKind === 'arima' || h.toolKind === 'unit_root' || h.toolKind === 'fred')
      ? ['¿Qué es una raíz unitaria?', '¿Cómo leer la función ACF?', '¿Qué series tiene FRED?']
      : ['¿Qué herramienta uso para endogeneidad?', '¿Qué es el p-valor?', '¿Cómo funciona K-means?'];

  return {
    question,
    answer,
    engine: 'rules',
    model: null,
    fallbackReason,
    sources,
    actions,
    followUp,
  };
}

export interface RawBlueprintNode {
  id: string;
  tool: string;
  label?: string;
  purpose?: string;
  parameters?: Record<string, ParamValue>;
}

export interface RawBlueprintEdge {
  source: string;
  target: string;
  source_port?: string;
  target_port?: string;
}

export interface BlueprintAgentMeta {
  domain?: string;
  extractedParams?: Record<string, string>;
  trace?: string[];
}

export function validateAndLayoutBlueprint(
  rawNodes: RawBlueprintNode[],
  rawEdges: RawBlueprintEdge[],
  title: string,
  prompt: string,
  engine: 'gemini' | 'rules',
  model: string | null = null,
  fallbackReason: string | null = null,
  notes: string[] = [],
  meta?: BlueprintAgentMeta
): BrainPlanResponse {
  const dropped: { tool: string; reason: string }[] = [];
  const validNodes: ProjectNode[] = [];
  const stepMeta = new Map<string, string>();
  const idMap = new Map<string, string>();

  rawNodes.forEach((rn, idx) => {
    const kind = rn.tool as NodeKind;
    const def = NODE_CATALOG[kind];
    if (!def) {
      dropped.push({ tool: rn.tool, reason: 'Herramienta no disponible en el catálogo actual.' });
      return;
    }
    const cleanId = `n${idx + 1}`;
    idMap.set(rn.id, cleanId);
    const params: Record<string, ParamValue> = { ...def.defaults };
    if (rn.parameters && typeof rn.parameters === 'object') {
      for (const [k, v] of Object.entries(rn.parameters)) {
        if (typeof v === 'string' || typeof v === 'number') {
          params[k] = v;
        }
      }
    }
    validNodes.push({
      id: cleanId,
      type: kind,
      node_version: '1.0.0',
      label: rn.label?.trim() || def.label,
      parameters: params,
      position: { x: 40, y: 120 },
      visible: true,
    });
    stepMeta.set(cleanId, rn.purpose || def.detail);
  });

  // Keep only type-compatible edges without self-loops or duplicates
  const nodeById = new Map(validNodes.map((n) => [n.id, n]));
  const validEdges: ProjectEdge[] = [];
  const occupiedTargets = new Set<string>();

  for (const re of rawEdges) {
    const srcId = idMap.get(re.source) ?? re.source;
    const tgtId = idMap.get(re.target) ?? re.target;
    if (srcId === tgtId) continue;
    const src = nodeById.get(srcId);
    const tgt = nodeById.get(tgtId);
    if (!src || !tgt) continue;
    const srcDef = NODE_CATALOG[src.type];
    const tgtDef = NODE_CATALOG[tgt.type];

    // Match compatible port pair
    let srcPort = re.source_port && srcDef.outputs[re.source_port] ? re.source_port : '';
    let tgtPort = re.target_port && tgtDef.inputs[re.target_port] ? re.target_port : '';

    if (!srcPort || !tgtPort || srcDef.outputs[srcPort] !== tgtDef.inputs[tgtPort]) {
      outer: for (const [sp, sType] of Object.entries(srcDef.outputs)) {
        for (const [tp, tType] of Object.entries(tgtDef.inputs)) {
          if (sType === tType) {
            srcPort = sp;
            tgtPort = tp;
            break outer;
          }
        }
      }
    }
    if (!srcPort || !tgtPort) continue;
    const key = `${tgtId}:${tgtPort}`;
    if (occupiedTargets.has(key)) continue;
    occupiedTargets.add(key);
    validEdges.push({
      id: `${srcId}-${srcPort}-${tgtId}-${tgtPort}`,
      source: srcId,
      target: tgtId,
      source_port: srcPort,
      target_port: tgtPort,
    });
  }

  // Layered DAG layout (horizontal left -> right)
  const depth = new Map<string, number>();
  for (const n of validNodes) depth.set(n.id, 0);
  for (let pass = 0; pass < validNodes.length; pass++) {
    for (const e of validEdges) {
      const d = (depth.get(e.source) ?? 0) + 1;
      if (d > (depth.get(e.target) ?? 0)) depth.set(e.target, d);
    }
  }
  const byLayer = new Map<number, ProjectNode[]>();
  for (const n of validNodes) {
    const l = depth.get(n.id) ?? 0;
    const list = byLayer.get(l) ?? [];
    list.push(n);
    byLayer.set(l, list);
  }
  for (const [layer, nodes] of byLayer.entries()) {
    const startY = Math.max(20, 180 - ((nodes.length - 1) * 150) / 2);
    nodes.forEach((n, i) => {
      n.position = { x: 40 + layer * 320, y: Math.round(startY + i * 150) };
    });
  }

  const project: Project = {
    schema_version: '1.0.0',
    app_version: APP_VERSION,
    title: title.trim() || 'Blueprint del Cerebro Constructor',
    nodes: validNodes,
    edges: validEdges,
  };

  const steps: BrainBlueprintStep[] = validNodes.map((n) => ({
    nodeId: n.id,
    tool: n.type,
    label: n.label ?? NODE_CATALOG[n.type].label,
    purpose: stepMeta.get(n.id) ?? NODE_CATALOG[n.type].detail,
  }));

  const sources: BrainSource[] = retrieveCards(prompt, undefined, 4).map((c) => ({
    id: c.id,
    kind: c.kind,
    title: c.title,
  }));

  return {
    blueprintId: `bp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    prompt,
    engine,
    model,
    fallbackReason,
    project,
    steps,
    notes,
    dropped,
    sources,
    domain: meta?.domain,
    extractedParams: meta?.extractedParams,
    trace: meta?.trace,
  };
}

export function buildBlueprintFromJson(rawInput: string | Record<string, unknown>): BrainPlanResponse {
  const parsed = typeof rawInput === 'string' ? JSON.parse(rawInput) : rawInput;
  if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.nodes)) {
    throw new Error('El JSON debe contener un arreglo "nodes" válido (formato Blueprint).');
  }

  const rawNodesList = parsed.nodes as Array<Record<string, unknown>>;
  const rawEdgesList = (Array.isArray(parsed.edges) ? parsed.edges : []) as Array<Record<string, unknown>>;
  const rawLesson = parsed.lesson && typeof parsed.lesson === 'object' ? (parsed.lesson as Record<string, unknown>) : undefined;
  const lessonSteps = Array.isArray(rawLesson?.steps)
    ? (rawLesson!.steps as Array<Record<string, unknown>>)
    : [];
  const stepByOldId = new Map<string, Record<string, unknown>>();
  for (const st of lessonSteps) {
    if (typeof st.node_id === 'string') stepByOldId.set(st.node_id, st);
  }

  const oldToRawIdx = new Map<string, number>();
  const rawNodes: RawBlueprintNode[] = rawNodesList.map((n, idx) => {
    const oldId = String(n.id ?? `n${idx + 1}`);
    oldToRawIdx.set(oldId, idx);
    const tool = String(n.type ?? n.tool ?? '').trim();
    const st = stepByOldId.get(oldId);
    const rawLabel =
      typeof n.label === 'string' && n.label.trim()
        ? n.label.trim()
        : typeof st?.title === 'string'
          ? st.title.replace(/^\d+\.\s*/, '').trim()
          : undefined;
    const purpose = typeof st?.instruction === 'string' ? st.instruction : undefined;
    return {
      id: oldId,
      tool,
      label: rawLabel,
      purpose,
      parameters: (n.parameters && typeof n.parameters === 'object' ? n.parameters : {}) as Record<string, ParamValue>,
    };
  });

  const rawEdges: RawBlueprintEdge[] = rawEdgesList.map((e) => ({
    source: String(e.source ?? ''),
    target: String(e.target ?? ''),
    source_port: typeof e.source_port === 'string' ? e.source_port : undefined,
    target_port: typeof e.target_port === 'string' ? e.target_port : undefined,
  }));

  const title =
    typeof parsed.title === 'string' && parsed.title.trim()
      ? parsed.title.trim()
      : 'Nuevo blueprint desde JSON';

  const notes: string[] = [
    `Blueprint reconstruido desde JSON (${rawNodes.length} nodos entrada, ${rawEdges.length} conexiones entrada).`,
  ];
  const declaredMissing = Array.isArray(rawLesson?.missing_tools)
    ? (rawLesson!.missing_tools as unknown[]).filter((x): x is string => typeof x === 'string')
    : [];
  if (declaredMissing.length > 0) {
    notes.push(`Extensiones declaradas en la lección: ${declaredMissing.join(' · ')}.`);
  }

  const plan = validateAndLayoutBlueprint(
    rawNodes,
    rawEdges,
    title,
    `Construir nuevo blueprint desde JSON: ${title}`,
    'rules',
    null,
    null,
    notes
  );

  // Preserve lesson with remapped node IDs so the guided steps remain linked cleanly
  if (rawLesson && Array.isArray(rawLesson.steps)) {
    const aliveNewIds = new Set(plan.project.nodes.map((n) => n.id));
    const remappedSteps = lessonSteps
      .map((st) => {
        const oldId = String(st.node_id ?? '');
        const idx = oldToRawIdx.get(oldId);
        const newId = idx !== undefined ? `n${idx + 1}` : oldId;
        if (!aliveNewIds.has(newId)) return null;
        return {
          node_id: newId,
          title: String(st.title ?? newId),
          instruction: String(st.instruction ?? ''),
          expected: String(st.expected ?? ''),
          question: String(st.question ?? ''),
        };
      })
      .filter((s): s is NonNullable<typeof s> => Boolean(s));

    if (remappedSteps.length > 0) {
      plan.project.lesson = {
        module: String(rawLesson.module ?? 'JSON'),
        title: String(rawLesson.title ?? title),
        objective: String(rawLesson.objective ?? ''),
        references: Array.isArray(rawLesson.references) ? rawLesson.references.map(String) : [],
        steps: remappedSteps,
      };
    }
  }

  return plan;
}

export interface ExtractedIntent {
  tickers: string[];
  benchmark: string;
  start: string;
  end: string;
  bars: number;
  country: string;
  wbIndicator: string;
  fredSeries: string;
  taIndicators: NodeKind[];
  costBps: number | null;
  seed: number;
  n: number | null;
  k: number;
  horizon: number | null;
  window: number | null;
  episodes: number;
  epochs: number;
  trainRatio: number;
  quantiles: [number, number, number] | null;
  garchVariant: string;
  garchDist: string;
  covEstimator: string;
  mlModel: string;
  dlArch: 'Dense' | 'LSTM' | 'GRU' | 'Conv1D';
  rlAlgo: 'q_learning' | 'sarsa' | 'PPO' | 'DQN' | 'A2C';
  qlModel: 'quantile_reg' | 'har_rv' | 'calibrated_prob';
  gameModel: string;
  wantsSarsa: boolean;
  wantsHighCost: boolean;
  wantsClassification: boolean;
}

const KNOWN_TICKER_ALIASES: Array<[RegExp, string]> = [
  [/\bbitcoin\b|\bbtc\b/i, 'BTC-USD'],
  [/\bethereum\b|\beth\b/i, 'ETH-USD'],
  [/\bapple\b/i, 'AAPL'],
  [/\bmicrosoft\b/i, 'MSFT'],
  [/\bnvidia\b/i, 'NVDA'],
  [/\bgoogle\b|\balphabet\b/i, 'GOOGL'],
  [/\bamazon\b/i, 'AMZN'],
  [/\btesla\b/i, 'TSLA'],
  [/\bmeta\b|\bfacebook\b/i, 'META'],
  [/\bs&p\s*500\b|\bsp500\b|\bspy\b/i, 'SPY'],
  [/\bnasdaq\b|\bqqq\b/i, 'QQQ'],
  [/\bnaftrac\b/i, 'NAFTRAC.MX'],
  [/\boro\b|\bgold\b/i, 'GLD'],
  [/\bbonos?\b|\btlt\b/i, 'TLT'],
];

const TICKER_BLACKLIST = new Set([
  'OLS', 'MCO', 'RL', 'DL', 'ML', 'QL', 'TA', 'AI', 'IA', 'RSI', 'MACD', 'VWAP', 'BB', 'SMA', 'EMA',
  'ADF', 'KPSS', 'PP', 'ARCH', 'ARIMA', 'SARIMA', 'SARIMAX', 'GARCH', 'EGARCH', 'GJR', 'IGARCH',
  'FIGARCH', 'APARCH', 'TGARCH', 'VAR', 'CVAR', 'PCA', 'VIF', 'HC3', 'IV', 'SLS', 'FRED', 'PIB',
  'GDP', 'USA', 'MEX', 'COL', 'ESP', 'ARG', 'CHL', 'BRA', 'PER', 'EUR', 'USD', 'JPY', 'GBP', 'CPI',
  'IPC', 'DGS', 'PPO', 'DQN', 'MLP', 'LSTM', 'GRU', 'CONV', 'CNN', 'GBM', 'API', 'CSV', 'JSON',
  'PDF', 'TR', 'VA', 'TE', 'HAR', 'RV', 'ESS', 'IC', 'IP', 'MV', 'MLE', 'BP', 'DW', 'JB', 'ACF',
  'PACF', 'SARSA', 'NASH', 'IRLS', 'SVR', 'SVC', 'LBFGS', 'ADAM', 'ADAMW', 'SGD', 'RELU', 'TANH',
  'GELU', 'SILU', 'ELU', 'OBV', 'MFI', 'CMF', 'ATR', 'ADX', 'MAE', 'MSE', 'RMSE', 'AIC', 'BIC',
  'HQIC', 'F1', 'AUC', 'ROC', 'BPS', 'PB', 'BH', 'RF', 'ERC', 'BL', 'GMVP', 'DGP', 'OOS', 'IS',
  'SHARPE', 'SORTINO', 'CALMAR', 'OMEGA', 'TREYNOR', 'BETA', 'ALFA', 'ALPHA', 'CON', 'SIN', 'POR',
  'PARA', 'LOS', 'LAS', 'DEL', 'UNA', 'UNO', 'QUE', 'COMO', 'MAS', 'USD', 'MXN', 'OHLCV', 'WALD',
  'HUBER', 'LOGIT', 'CARD', 'WAGE', 'RLA', 'EXOG', 'SHIFT', 'DROP', 'KEEP', 'BFILL', 'AUTO', 'NONE',
  'LIVE', 'VIVO', 'MAX', 'MIN', 'STD', 'AVG', 'LOG', 'DIFF', 'LAG', 'YES', 'NO', 'SI', 'AND', 'OR',
  'VS', 'THE', 'FOR', 'NEW', 'RUN', 'PRO', 'EDU', 'COM', 'NET', 'ORG', 'P05', 'P10', 'P50', 'P90',
  'P95', 'P99', 'P01', 'RL01', 'RL02', 'DL01', 'DL02', 'ML01', 'ML02', 'ML03', 'ML04', 'FIN01',
  'FIN02', 'FIN03', 'TJ01', 'C09', 'C10', 'C11', 'C12', 'C13', 'C14', 'C19', 'C21', 'C25', 'F01',
  'M01', 'N01', 'DGS10', 'DGS2', 'DGS5', 'DGS30', 'UNRATE', 'CPIAUCSL', 'FEDFUNDS', 'VIXCLS', 'T10Y2Y',
]);

const KNOWN_TICKERS = new Set([
  'SPY', 'QQQ', 'IWM', 'DIA', 'VOO', 'VTI', 'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'GOOG', 'AMZN', 'TSLA',
  'META', 'BRK-B', 'JPM', 'V', 'MA', 'UNH', 'JNJ', 'XOM', 'CVX', 'PG', 'KO', 'PEP', 'DIS', 'NFLX',
  'AMD', 'INTC', 'AVGO', 'ORCL', 'CRM', 'ADBE', 'CSCO', 'IBM', 'GLD', 'SLV', 'TLT', 'IEF', 'SHY',
  'HYG', 'LQD', 'USO', 'UNG', 'XLF', 'XLK', 'XLE', 'XLV', 'XLY', 'XLP', 'XLI', 'XLB', 'XLU', 'XLRE',
  'EEM', 'EFA', 'FXI', 'EWZ', 'EWW', 'BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD', 'XRP-USD',
  'NAFTRAC.MX', 'AMXL.MX', 'WALMEX.MX', 'FEMSAUBD.MX', 'CEMEXCPO.MX', 'GMEXICOB.MX', 'GFNORTEO.MX',
  'GC=F', 'CL=F', 'SI=F', 'EURUSD=X', 'MXN=X', '^GSPC', '^IXIC', '^DJI', '^VIX', '^MXX',
]);

export function extractIntent(prompt: string): ExtractedIntent {
  const q = foldText(prompt);

  // Extract tickers from aliases + explicit uppercase/suffixed tokens
  const foundTickers: string[] = [];
  const pushTicker = (t: string) => {
    const clean = t.toUpperCase();
    if (!foundTickers.includes(clean)) foundTickers.push(clean);
  };

  for (const [re, tk] of KNOWN_TICKER_ALIASES) {
    if (re.test(prompt)) pushTicker(tk);
  }

  // Explicitly suffixed tickers (.MX, -USD, =X, =F, ^INDEX)
  const suffixedMatches = prompt.match(/(?:\^[A-Z]{2,6}|[A-Z]{2,10}(?:\.MX|-USD|=X|=F))/g) ?? [];
  for (const m of suffixedMatches) pushTicker(m);

  // Comma-separated ticker lists or standalone uppercase symbols present in KNOWN_TICKERS / valid context
  const tokenMatches = prompt.match(/\b[A-Z]{1,6}\b/g) ?? [];
  for (const tok of tokenMatches) {
    if (TICKER_BLACKLIST.has(tok)) continue;
    if (foundTickers.some((existing) => existing === tok || existing.startsWith(`${tok}-`) || existing.startsWith(`${tok}.`))) {
      continue;
    }
    if (KNOWN_TICKERS.has(tok)) {
      pushTicker(tok);
    } else if (/^[A-Z]{2,5}$/.test(tok) && new RegExp(`(?:yfinance|ticker|accion|activo|sobre|de|con|,)\\s*${tok}\\b(?!-|\\.)`).test(prompt.replace(/[,;]/g, ' , '))) {
      // Avoid matching capitalized Spanish words at sentence start
      if (!/^(CONSTRUYE|ANALIZA|ESTIMA|MODELA|CALCULA|COMPARA|HAZ|CREA|GENERA|USA|MUESTRA|EJEMPLO|REPORTE|FLUJO|DATOS|SERIE|MODELO|RIESGO|PORTAFOLIO|RED|AGENTE|TABLA)$/.test(tok)) {
        pushTicker(tok);
      }
    }
  }

  // Benchmark detection
  const bmMatch = prompt.match(/benchmark\s*[:=]?\s*(\^?[A-Za-z0-9.-]+)/i);
  const benchmark = bmMatch ? bmMatch[1].toUpperCase() : 'SPY';
  if (bmMatch && foundTickers.length > 1) {
    const idx = foundTickers.indexOf(benchmark);
    if (idx >= 0) foundTickers.splice(idx, 1);
  }

  // Date range parsing
  let start = '2020-01-01';
  let end = '2026-01-01';
  let bars = 520;
  const yearRange = q.match(/\b(19\d\d|20\d\d)\s*(?:-|a|al|hasta|to)\s*(19\d\d|20\d\d)\b/);
  const lastYears = q.match(/ultim[oa]s?\s+(\d{1,2})\s+anos?/);
  if (yearRange) {
    start = `${yearRange[1]}-01-01`;
    end = `${yearRange[2]}-12-31`;
    const span = Math.max(1, Number(yearRange[2]) - Number(yearRange[1]) + 1);
    bars = Math.min(2000, Math.max(180, span * 252));
  } else if (lastYears) {
    const yrs = Math.max(1, Math.min(15, Number(lastYears[1])));
    const endYear = 2026;
    start = `${endYear - yrs}-01-01`;
    end = `${endYear}-01-01`;
    bars = Math.min(2000, yrs * 252);
  }

  // FRED series
  let fredSeries = 'DGS10';
  const fredExplicit = prompt.match(/\b(DGS10|DGS2|DGS5|DGS30|UNRATE|CPIAUCSL|FEDFUNDS|VIXCLS|T10Y2Y|GDPC1|PAYEMS|SP500|DEXMXUS)\b/i);
  if (fredExplicit) {
    fredSeries = fredExplicit[1].toUpperCase();
  } else if (/desempleo|unrate/.test(q)) {
    fredSeries = 'UNRATE';
  } else if (/cpi|inflacion/.test(q)) {
    fredSeries = 'CPIAUCSL';
  } else if (/fed\s*funds|tasa\s*fed/.test(q)) {
    fredSeries = 'FEDFUNDS';
  } else if (/vix/.test(q)) {
    fredSeries = 'VIXCLS';
  } else if (/spread|curva|pendiente/.test(q)) {
    fredSeries = 'T10Y2Y';
  }

  // World Bank country & indicator
  const country = /colombia|\bcol\b/.test(q)
    ? 'COL'
    : /espana|spain|\besp\b/.test(q)
      ? 'ESP'
      : /argentina|\barg\b/.test(q)
        ? 'ARG'
        : /chile|\bchl\b/.test(q)
          ? 'CHL'
          : /brasil|brazil|\bbra\b/.test(q)
            ? 'BRA'
            : /peru|\bper\b/.test(q)
              ? 'PER'
              : /ee\.?\s*uu|estados unidos|\busa\b/.test(q)
                ? 'USA'
                : 'MEX';
  const wbIndicator = /inflacion|ipc|cpi/.test(q)
    ? 'FP.CPI.TOTL.ZG'
    : /desempleo/.test(q)
      ? 'SL.UEM.TOTL.ZS'
      : /interes/.test(q)
        ? 'FR.INR.LEND'
        : /consumo/.test(q)
          ? 'NE.CON.PRVT.PC.KD'
          : 'NY.GDP.PCAP.KD';

  // Technical indicators requested
  const taIndicators: NodeKind[] = [];
  if (/retorno\s*log|rendimiento\s*log|log[_\s]?return/.test(q)) taIndicators.push('log_return');
  if (/retorno\s*simple|rendimiento\s*simple|simple[_\s]?return/.test(q)) taIndicators.push('simple_return');
  if (/rla|retorno\s*log.*acum|acumulad[oa]\s*log/.test(q)) taIndicators.push('cumulative_log_return');
  else if (/rendimiento\s*acumulad|retorno\s*acumulad|base\s*100/.test(q)) taIndicators.push('cumulative_return');
  if (/\bcruce\b|crossover|golden\s*cross|death\s*cross/.test(q)) taIndicators.push('ma_crossover');
  if (/\bsma\b|media\s*movil\s*simple/.test(q)) taIndicators.push('sma');
  if (/\bema\b|media\s*movil\s*exponencial/.test(q)) taIndicators.push('ema');
  if (/\brsi\b|fuerza\s*relativa/.test(q)) taIndicators.push('rsi');
  if (/\bmacd\b/.test(q)) taIndicators.push('macd');
  if (/bollinger|\bbb\b|bandas/.test(q)) taIndicators.push('bollinger_bands');
  if (/\bvwap\b/.test(q)) taIndicators.push('vwap');
  if (/volumen|\bobv\b|\bmfi\b|\bcmf\b/.test(q)) taIndicators.push('volume_indicators');
  if (/velas?|candlestick|doji|hammer|engulfing/.test(q)) taIndicators.push('candlestick_patterns');

  // Numeric hyperparameters
  const bpsMatch = q.match(/(\d+(?:\.\d+)?)\s*(?:pb|bps|puntos?\s*base)\b/);
  const costBps = bpsMatch ? Math.max(0, Math.min(500, Number(bpsMatch[1]))) : null;

  const seedMatch = q.match(/(?:semilla|seed)\s*[:=]?\s*(\d{1,6})/);
  const seed = seedMatch ? Number(seedMatch[1]) : 42;

  const nMatch = q.match(/\bn\s*[:=]?\s*(\d{2,4})\b|(\d{3,4})\s*(?:observaciones|filas|datos|barras)/);
  const n = nMatch ? Number(nMatch[1] ?? nMatch[2]) : null;

  const kMatch = q.match(/\bk\s*[:=]?\s*([2-6])\b|([2-6])\s*(?:clusters?|grupos?|segmentos?)/);
  const k = kMatch ? Number(kMatch[1] ?? kMatch[2]) : 3;

  const hMatch = q.match(/(?:horizonte|pronostic[ao]r?|proyecta(?:r)?)\s*(?:de\s*)?(\d{1,3})/);
  const horizon = hMatch ? Number(hMatch[1]) : null;

  const wMatch = q.match(/(?:ventana|window|periodo)\s*(?:de\s*)?(\d{1,3})/);
  const window = wMatch ? Math.max(2, Math.min(200, Number(wMatch[1]))) : null;

  const epMatch = q.match(/(\d{2,3})\s*episodios?/);
  const episodes = epMatch ? Math.max(20, Math.min(600, Number(epMatch[1]))) : 200;

  const epochMatch = q.match(/(\d{2,3})\s*epocas?/);
  const epochs = epochMatch ? Math.max(10, Math.min(600, Number(epochMatch[1]))) : 60;

  const splitMatch = q.match(/(?:split|train|entrenamiento)\s*[:=]?\s*(0\.\d{1,2}|\d{2}\s*%)/);
  let trainRatio = 0.7;
  if (splitMatch) {
    const raw = splitMatch[1];
    trainRatio = raw.includes('%') ? Number(raw.replace('%', '').trim()) / 100 : Number(raw);
    trainRatio = Math.max(0.45, Math.min(0.85, trainRatio));
  }

  // Quantiles parsing (P05/P50/P95 or q=0.05,0.5,0.95)
  let quantiles: [number, number, number] | null = null;
  const pTriplet = q.match(/p0?(\d{1,2})\s*[\/,-]\s*p(\d{2})\s*[\/,-]\s*p(\d{2})/);
  if (pTriplet) {
    const ql = Math.max(0.01, Math.min(0.45, Number(pTriplet[1]) / 100));
    const qm = Math.max(0.05, Math.min(0.95, Number(pTriplet[2]) / 100));
    const qh = Math.max(0.55, Math.min(0.99, Number(pTriplet[3]) / 100));
    quantiles = [ql, qm, qh];
  } else if (/0\.05.*0\.5.*0\.95|5.*50.*95/.test(q)) {
    quantiles = [0.05, 0.5, 0.95];
  } else if (/0\.01.*0\.5.*0\.99/.test(q)) {
    quantiles = [0.01, 0.5, 0.99];
  }

  // Model variants
  const garchVariant = /egarch/.test(q)
    ? 'EGARCH'
    : /gjr|tgarch/.test(q)
      ? 'GJR-GARCH'
      : /igarch/.test(q)
        ? 'IGARCH'
        : /figarch/.test(q)
          ? 'FIGARCH'
          : /aparch/.test(q)
            ? 'APARCH'
            : /garch[-_\s]?m/.test(q)
              ? 'GARCH-M'
              : /\barch\b/.test(q) && !/garch/.test(q)
                ? 'ARCH'
                : 'GARCH';
  const garchDist = /skew[-_\s]?t|asimetric/.test(q)
    ? 'skewt'
    : /\bged\b/.test(q)
      ? 'ged'
      : /normal|gauss/.test(q)
        ? 'norm'
        : 't';
  const covEstimator = /ewma|riskmetrics/.test(q)
    ? 'ewma'
    : /muestral|sample|clasic/.test(q)
      ? 'sample'
      : 'ledoit_wolf';
  const wantsClassification = /(clasificac|binari|direccion|sube\s*o\s*baja|sigmoide|logistic|logit)/.test(q);
  const mlModel = /random\s*forest|bosque\s*aleatorio/.test(q)
    ? wantsClassification
      ? 'rf_classifier'
      : 'random_forest'
    : /gradient\s*boosting|xgboost|boosting/.test(q)
      ? wantsClassification
        ? 'gb_classifier'
        : 'gradient_boosting'
      : /elastic\s*net/.test(q)
        ? 'elasticnet'
        : /\bsvr\b|\bsvc\b|kernel\s*rbf/.test(q)
          ? wantsClassification
            ? 'svc_rbf'
            : 'svr_rbf'
          : /\blasso\b|\bl1\b/.test(q)
            ? 'lasso'
            : /\bridge\b|\bl2\b/.test(q)
              ? 'ridge'
              : /logistic/.test(q)
                ? 'logistic'
                : wantsClassification
                  ? 'rf_classifier'
                  : 'random_forest';
  const dlArch: 'Dense' | 'LSTM' | 'GRU' | 'Conv1D' = /\blstm\b/.test(q)
    ? 'LSTM'
    : /\bgru\b/.test(q)
      ? 'GRU'
      : /conv1d|\bcnn\b/.test(q)
        ? 'Conv1D'
        : 'Dense';
  const rlAlgo: 'q_learning' | 'sarsa' | 'PPO' | 'DQN' | 'A2C' = /\bppo\b/.test(q)
    ? 'PPO'
    : /\bdqn\b/.test(q)
      ? 'DQN'
      : /\ba2c\b/.test(q)
        ? 'A2C'
        : /\bsarsa\b/.test(q) && !/q[-_\s]?learning/.test(q)
          ? 'sarsa'
          : 'q_learning';
  const qlModel: 'quantile_reg' | 'har_rv' | 'calibrated_prob' = /har[-_\s]?rv|volatilidad\s*realizada/.test(q)
    ? 'har_rv'
    : /calibrad|brier/.test(q)
      ? 'calibrated_prob'
      : 'quantile_reg';
  const gameModel = /cournot/.test(q)
    ? 'cournot'
    : /stackelberg/.test(q)
      ? 'stackelberg'
      : /bertrand/.test(q)
        ? 'bertrand'
        : /suma\s*cero|minimax|zero/.test(q)
          ? 'zero_sum'
          : /repetid|tit\s*for\s*tat/.test(q)
            ? 'repeated_pd'
            : /subasta|auction/.test(q)
              ? 'auction'
              : /replicador|\bess\b|evolutiv/.test(q)
                ? 'replicator'
                : /shapley|nucleo|cooperativ/.test(q)
                  ? 'shapley'
                  : 'nash_2x2';

  return {
    tickers: foundTickers,
    benchmark,
    start,
    end,
    bars,
    country,
    wbIndicator,
    fredSeries,
    taIndicators,
    costBps,
    seed,
    n,
    k,
    horizon,
    window,
    episodes,
    epochs,
    trainRatio,
    quantiles,
    garchVariant,
    garchDist,
    covEstimator,
    mlModel,
    dlArch,
    rlAlgo,
    qlModel,
    gameModel,
    wantsSarsa: /\bsarsa\b/.test(q) || !/\bq[-_\s]?learning\b/.test(q),
    wantsHighCost: costBps !== null ? costBps >= 20 : /(costo|50\s*pb|friccion|sensibilidad|comision)/.test(q),
    wantsClassification,
  };
}

function summarizeExtracted(intent: ExtractedIntent, extra: Record<string, string> = {}): Record<string, string> {
  const out: Record<string, string> = { ...extra };
  if (intent.tickers.length > 0) out.tickers = intent.tickers.join(', ');
  if (intent.costBps !== null) out.cost_bps = `${intent.costBps} pb`;
  if (intent.quantiles) out.cuantiles = intent.quantiles.map((v) => `P${Math.round(v * 100)}`).join(' / ');
  if (intent.n !== null) out.n = String(intent.n);
  if (intent.horizon !== null) out.horizonte = String(intent.horizon);
  if (intent.window !== null) out.ventana = String(intent.window);
  return out;
}

function findBestExampleMatch(prompt: string): { example: (typeof EXAMPLE_PROJECTS)[number]; score: number } | null {
  const qTokens = tokenize(prompt);
  if (qTokens.length === 0) return null;
  let best: { example: (typeof EXAMPLE_PROJECTS)[number]; score: number } | null = null;
  for (const ex of EXAMPLE_PROJECTS) {
    const haystack = tokenize(`${ex.module} ${ex.title} ${ex.category} ${ex.description} ${ex.tools.join(' ')}`);
    const set = new Set(haystack);
    let score = 0;
    for (const qt of qTokens) {
      if (set.has(qt)) score += qt.length >= 4 ? 2 : 1;
      if (foldText(ex.module) === qt) score += 6;
    }
    if (!best || score > best.score) best = { example: ex, score };
  }
  return best && best.score >= 4 ? best : null;
}

export function buildRuleBlueprint(prompt: string, fallbackReason: string | null = null): BrainPlanResponse {
  const q = foldText(prompt);
  const intent = extractIntent(prompt);
  const primaryTicker = intent.tickers[0] ?? 'SPY';

  // 0a. RL with real market ticker (yfinance OHLCV -> simple_return -> bollinger_bands -> rl_agent(s) -> report)
  const isRL = /(refuerzo|q-learning|q_learning|q learning|sarsa|rl01|rl02|agente rl|\bppo\b|\bdqn\b|\ba2c\b)/.test(q);
  const hasMarketCue = intent.tickers.length > 0 || /(yfinance|yahoo|ohlcv|etf|accion)/.test(q);
  if (isRL && hasMarketCue) {
    const baseCost = intent.costBps !== null && intent.costBps < 20 ? intent.costBps : 5;
    const highCost = intent.costBps !== null && intent.costBps >= 20 ? intent.costBps : 50;
    const isPipelineRL = intent.rlAlgo === 'PPO' || intent.rlAlgo === 'DQN' || intent.rlAlgo === 'A2C';

    if (isPipelineRL) {
      return validateAndLayoutBlueprint(
        [
          { id: 'ohlcv', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga barras diarias de ${primaryTicker} (${intent.start} → ${intent.end}).`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } },
          { id: 'ret', tool: 'log_return', label: 'Retorno log', purpose: 'Calcula rendimientos logarítmicos diarios.', parameters: { column: 'Close', periods: 1, nan_policy: 'keep' } },
          { id: 'rsi', tool: 'rsi', label: 'RSI (14)', purpose: 'Agrega indicador de momentum como estado.', parameters: { column: 'Close', window: 14, nan_policy: 'drop' } },
          { id: 'inp', tool: 'ml_input', label: 'Entrada ML/RL', purpose: 'Construye tensores TR/VA/TE cronológicos sin fuga.', parameters: { target: 'log_return', features: 'log_return,rsi_value', target_shift: 'next', train_ratio: intent.trainRatio, val_ratio: 0.15, seed: intent.seed } },
          { id: 'rl', tool: 'rl_agent', label: `Agente ${intent.rlAlgo} (${primaryTicker})`, purpose: `Entrena ${intent.rlAlgo} con recompensa Sharpe diferencial.`, parameters: { algorithm: intent.rlAlgo, reward_fn: 'diff_sharpe', fee_bps: baseCost, seed: intent.seed } },
          { id: 'eval', tool: 'ml_evaluator', label: 'Evaluador RL', purpose: 'Audita desempeño TR/VA/TE frente a la referencia.', parameters: {} },
        ],
        [
          { source: 'ohlcv', target: 'ret' },
          { source: 'ret', target: 'rsi' },
          { source: 'rsi', target: 'inp' },
          { source: 'inp', target: 'rl' },
          { source: 'rl', target: 'eval' },
        ],
        `RL ${intent.rlAlgo} · ${primaryTicker}`,
        prompt,
        'rules',
        null,
        fallbackReason,
        [`Pipeline RL (${intent.rlAlgo}) construido sobre ${primaryTicker} con estado RSI y retornos logarítmicos.`],
        {
          domain: 'Aprendizaje por Refuerzo (Pipeline)',
          extractedParams: summarizeExtracted(intent, { ticker: primaryTicker, algoritmo: intent.rlAlgo, rango: `${intent.start} → ${intent.end}` }),
          trace: [
            `Dominio detectado: RL en pipeline (${intent.rlAlgo}) con datos de mercado.`,
            `Activo extraído: ${primaryTicker} (${intent.start} a ${intent.end}).`,
            'Composición: OHLCV → log_return → RSI → ml_input → rl_agent → ml_evaluator.',
          ],
        }
      );
    }

    return validateAndLayoutBlueprint(
      [
        { id: 'datos', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga barras diarias de ${primaryTicker} (yfinance con respaldo sintético offline).`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: Math.max(400, intent.bars) } },
        { id: 'ret', tool: 'simple_return', label: 'Rendimiento simple', purpose: 'Calcula el rendimiento diario sobre Close.', parameters: { column: 'Close', periods: 1, nan_policy: 'keep' } },
        { id: 'bb', tool: 'bollinger_bands', label: 'Volatilidad (BB width)', purpose: 'Construye bb_width de 20 días como variable de estado.', parameters: { column: 'Close', window: intent.window ?? 20, num_std: 2, nan_policy: 'keep' } },
        { id: 'agente', tool: 'rl_agent', label: `Q-learning ${primaryTicker} (${baseCost} pb)`, purpose: `Entrena Q-learning fuera de muestra con costos de ${baseCost} pb.`, parameters: { method: 'q_learning', returns: 'simple_return', state: 'bb_width', bins: 3, cost_bps: baseCost, alpha: 0.01, gamma: 0.9, epsilon: 0.05, episodes: intent.episodes, fraction: intent.trainRatio, periods_per_year: 252, unit: 'decimal', seed: intent.seed } },
        { id: 'agente_sarsa', tool: 'rl_agent', label: `SARSA ${primaryTicker} (${baseCost} pb)`, purpose: 'Entrena SARSA (on-policy) sobre la misma partición.', parameters: { method: 'sarsa', returns: 'simple_return', state: 'bb_width', bins: 3, cost_bps: baseCost, alpha: 0.01, gamma: 0.9, epsilon: 0.05, episodes: intent.episodes, fraction: intent.trainRatio, periods_per_year: 252, unit: 'decimal', seed: intent.seed } },
        { id: 'agente_costoso', tool: 'rl_agent', label: `Q-learning ${primaryTicker} (${highCost} pb)`, purpose: `Evalúa sensibilidad a fricción alta (${highCost} pb).`, parameters: { method: 'q_learning', returns: 'simple_return', state: 'bb_width', bins: 3, cost_bps: highCost, alpha: 0.01, gamma: 0.9, epsilon: 0.05, episodes: intent.episodes, fraction: intent.trainRatio, periods_per_year: 252, unit: 'decimal', seed: intent.seed } },
        { id: 'reporte', tool: 'report', label: `Comparativa RL · ${primaryTicker}`, purpose: 'Compara los tres agentes frente a Comprar y mantener.', parameters: { title: `RL · ${primaryTicker} vs Comprar y mantener`, note: `Compara Q-learning (${baseCost} pb), SARSA (${baseCost} pb) y Q-learning (${highCost} pb) sobre ${primaryTicker}.` } },
      ],
      [
        { source: 'datos', target: 'ret' },
        { source: 'ret', target: 'bb' },
        { source: 'bb', target: 'agente', source_port: 'data', target_port: 'data' },
        { source: 'bb', target: 'agente_sarsa', source_port: 'data', target_port: 'data' },
        { source: 'bb', target: 'agente_costoso', source_port: 'data', target_port: 'data' },
        { source: 'agente', target: 'reporte', source_port: 'result', target_port: 'result' },
      ],
      `RL · ${primaryTicker} (Q-learning vs SARSA)`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Blueprint RL compuesto dinámicamente sobre ${primaryTicker} usando estado bb_width y costos ${baseCost}/${highCost} pb.`],
      {
        domain: 'Aprendizaje por Refuerzo (Mercado)',
        extractedParams: summarizeExtracted(intent, { ticker: primaryTicker, rango: `${intent.start} → ${intent.end}`, episodios: String(intent.episodes), costos: `${baseCost} / ${highCost} pb` }),
        trace: [
          `Dominio detectado: RL tabular sobre activo real (${primaryTicker}).`,
          `Indicador de estado seleccionado: bb_width (ventana ${intent.window ?? 20}).`,
          'Composición: OHLCV → simple_return → bollinger_bands → 3 × rl_agent → report.',
        ],
      }
    );
  }

  // 0b. RL tabular synthetic (keeps exact 5-node topology for RL01 compatibility)
  if (isRL || /regimen/.test(q)) {
    const baseCost = intent.costBps !== null && intent.costBps < 20 ? intent.costBps : 5;
    const highCost = intent.costBps !== null && intent.costBps >= 20 ? intent.costBps : 50;
    return validateAndLayoutBlueprint(
      [
        { id: 'datos', tool: 'synthetic', label: 'Rendimientos con regímenes', purpose: 'Genera rendimientos diarios con dos regímenes Markov (calma/crisis) y volatilidad_20.', parameters: { n: intent.n ?? 2500, scenario: 'regime_returns', seed: intent.seed } },
        { id: 'agente', tool: 'rl_agent', label: `Agente Q-learning (${baseCost} pb)`, purpose: `Entrena Q-learning fuera de muestra con costos de ${baseCost} pb.`, parameters: { method: 'q_learning', returns: 'retorno', state: 'volatilidad_20', bins: 3, cost_bps: baseCost, alpha: 0.01, gamma: 0.9, epsilon: 0.05, episodes: intent.episodes, fraction: intent.trainRatio, periods_per_year: 252, unit: 'decimal', seed: intent.seed } },
        { id: 'agente_sarsa', tool: 'rl_agent', label: `Agente SARSA (${baseCost} pb)`, purpose: 'Entrena SARSA (on-policy) sobre la misma serie y partición.', parameters: { method: 'sarsa', returns: 'retorno', state: 'volatilidad_20', bins: 3, cost_bps: baseCost, alpha: 0.01, gamma: 0.9, epsilon: 0.05, episodes: intent.episodes, fraction: intent.trainRatio, periods_per_year: 252, unit: 'decimal', seed: intent.seed } },
        { id: 'agente_costoso', tool: 'rl_agent', label: `Agente Q-learning (${highCost} pb)`, purpose: `Evalúa sensibilidad a costos altos de transacción (${highCost} pb).`, parameters: { method: 'q_learning', returns: 'retorno', state: 'volatilidad_20', bins: 3, cost_bps: highCost, alpha: 0.01, gamma: 0.9, epsilon: 0.05, episodes: intent.episodes, fraction: intent.trainRatio, periods_per_year: 252, unit: 'decimal', seed: intent.seed } },
        { id: 'reporte', tool: 'report', label: 'Comparativa RL vs B&H', purpose: 'Compara los tres agentes frente a Comprar y mantener.', parameters: { title: 'RL01 · Agentes RL vs Comprar y mantener', note: '¿Qué política aprende cada agente y cómo afectan los costos de transacción?' } },
      ],
      [
        { source: 'datos', target: 'agente', source_port: 'data', target_port: 'data' },
        { source: 'datos', target: 'agente_sarsa', source_port: 'data', target_port: 'data' },
        { source: 'datos', target: 'agente_costoso', source_port: 'data', target_port: 'data' },
        { source: 'agente', target: 'reporte', source_port: 'result', target_port: 'result' },
      ],
      'RL01 · Aprendizaje por refuerzo (Q-learning vs SARSA)',
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto para aprendizaje por refuerzo tabular sobre rendimientos con regímenes.'],
      {
        domain: 'Aprendizaje por Refuerzo (RL01)',
        extractedParams: summarizeExtracted(intent, { escenario: 'regime_returns', episodios: String(intent.episodes), costos: `${baseCost} / ${highCost} pb` }),
        trace: [
          'Dominio detectado: RL tabular sobre DGP con regímenes Markov.',
          'Composición: synthetic(regime_returns) → 3 × rl_agent → report.',
        ],
      }
    );
  }

  // 1. Portfolio / Multi-Ticker / Markowitz / Risk Metrics / Monte Carlo / VAR-Coint
  const isPortfolio = /(portafolio|portfolio|markowitz|frontera|sharpe|risk\s*parity|\berc\b|black[-_\s]?litterman|asignacion|diversificac|multi[-_\s]?ticker)/.test(q);
  const isRisk = /(\bvar\b|cvar|expected\s*shortfall|sortino|calmar|drawdown|treynor|riesgo\s*y\s*desempeno|matriz\s*de\s*riesgo)/.test(q);
  const isMC = /(monte\s*carlo|\bgbm\b|browniano|bootstrap\s*historico|trayectorias\s*estocasticas)/.test(q);
  const isVarCoint = /(cointegrac|johansen|engle[-_\s]?granger|pairs?\s*trading|granger|vectores\s*autorregresivos|\bvar\b)/.test(q) && !/\bvar\s*(?:95|99|param|hist|relativ|cvar)/.test(q);

  if (isVarCoint && intent.tickers.length >= 2) {
    const tickers = intent.tickers.slice(0, 6);
    return validateAndLayoutBlueprint(
      [
        { id: 'mt', tool: 'multi_ticker', label: `Multi-Ticker (${tickers.join(', ')})`, purpose: 'Descarga y alinea los activos para análisis multivariado.', parameters: { tickers: tickers.join(','), benchmark: intent.benchmark, start: intent.start, end: intent.end, bars: intent.bars } },
        { id: 'vc', tool: 'var_coint', label: 'VAR y Cointegración', purpose: 'Ejecuta causalidad de Granger, Engle–Granger y Johansen.', parameters: { columns: tickers.join(','), lags: 2 } },
      ],
      [{ source: 'mt', target: 'vc', source_port: 'data', target_port: 'data' }],
      `VAR y Cointegración · ${tickers.join(' / ')}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Flujo multivariado de series de tiempo y cointegración para estrategias de pares.'],
      {
        domain: 'Series Multivariadas (VAR / Cointegración)',
        extractedParams: summarizeExtracted(intent, { tickers: tickers.join(', '), rango: `${intent.start} → ${intent.end}` }),
        trace: [
          `Dominio detectado: VAR y Cointegración sobre ${tickers.length} activos.`,
          'Composición: multi_ticker → var_coint.',
        ],
      }
    );
  }

  if (isPortfolio || isRisk || isMC || intent.tickers.length >= 2) {
    const tickers = intent.tickers.length >= 2 ? intent.tickers.slice(0, 8) : intent.tickers.length === 1 && !isPortfolio ? intent.tickers : ['AAPL', 'MSFT', 'NVDA', 'GLD'];
    if (tickers.length === 1 && isMC && !isPortfolio && !isRisk) {
      const method = /bootstrap/.test(q) ? 'bootstrap' : 'gbm';
      return validateAndLayoutBlueprint(
        [
          { id: 'ohlcv', tool: 'ohlcv', label: `OHLCV ${tickers[0]}`, purpose: `Descarga precios históricos de ${tickers[0]}.`, parameters: { ticker: tickers[0], interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } },
          { id: 'mc', tool: 'monte_carlo', label: `Monte Carlo (${method.toUpperCase()})`, purpose: `Proyecta ${intent.horizon ?? 60} sesiones estocásticas con bandas P5–P95.`, parameters: { column: 'Close', benchmark: intent.benchmark, method, horizon: intent.horizon ?? 60, paths: 500, seed: intent.seed } },
        ],
        [{ source: 'ohlcv', target: 'mc', source_port: 'data', target_port: 'data' }],
        `Monte Carlo ${method.toUpperCase()} · ${tickers[0]}`,
        prompt,
        'rules',
        null,
        fallbackReason,
        [`Simulación Monte Carlo (${method}) construida sobre ${tickers[0]}.`],
        {
          domain: 'Simulación Estocástica (Monte Carlo)',
          extractedParams: summarizeExtracted(intent, { ticker: tickers[0], metodo: method, horizonte: `${intent.horizon ?? 60} sesiones` }),
          trace: [`Dominio detectado: Monte Carlo ${method.toUpperCase()}.`, 'Composición: ohlcv → monte_carlo.'],
        }
      );
    }

    const rawNodes: RawBlueprintNode[] = [
      { id: 'mt', tool: 'multi_ticker', label: `Multi-Ticker (${tickers.join(', ')})`, purpose: 'Descarga concurrente, alineación de fechas y correlación cruzada.', parameters: { tickers: tickers.join(','), benchmark: intent.benchmark, start: intent.start, end: intent.end, bars: intent.bars } },
    ];
    const rawEdges: RawBlueprintEdge[] = [];
    const wantsPort = isPortfolio || (!isRisk && !isMC);
    if (wantsPort) {
      rawNodes.push({ id: 'opt', tool: 'portfolio_opt', label: 'Optimización Markowitz / ERC', purpose: `Calcula GMVP, Max Sharpe, Risk Parity y backtest OOS (cov: ${intent.covEstimator}).`, parameters: { benchmark: intent.benchmark, cov_estimator: intent.covEstimator, allow_short: /corto|short/.test(q) ? 'true' : 'false', train_ratio: intent.trainRatio } });
      rawEdges.push({ source: 'mt', target: 'opt', source_port: 'multi', target_port: 'multi' });
    }
    if (isRisk || wantsPort) {
      rawNodes.push({ id: 'risk', tool: 'risk_metrics', label: 'Riesgo (VaR / CVaR / Sharpe)', purpose: 'Evalúa Sharpe, Sortino, Calmar, VaR/CVaR al 95%/99% y Alfa/Beta.', parameters: { benchmark: intent.benchmark, rf: 0.04 } });
      rawEdges.push({ source: 'mt', target: 'risk', source_port: 'multi', target_port: 'multi' });
      if (wantsPort) rawEdges.push({ source: 'opt', target: 'risk', source_port: 'portfolio', target_port: 'portfolio' });
    }
    if (isMC) {
      const method = /bootstrap/.test(q) ? 'bootstrap' : 'gbm';
      rawNodes.push({ id: 'mc', tool: 'monte_carlo', label: `Monte Carlo (${method.toUpperCase()})`, purpose: `Proyecta ${intent.horizon ?? 60} sesiones con bandas P5–P95.`, parameters: { method, benchmark: intent.benchmark, horizon: intent.horizon ?? 60, paths: 500, seed: intent.seed } });
      rawEdges.push({ source: 'mt', target: 'mc', source_port: 'multi', target_port: 'multi' });
    }

    return validateAndLayoutBlueprint(
      rawNodes,
      rawEdges,
      `Portafolio y Riesgo · ${tickers.join(', ')}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Blueprint financiero compuesto para ${tickers.join(', ')} (benchmark: ${intent.benchmark}, covarianza: ${intent.covEstimator}).`],
      {
        domain: 'Portafolio y Gestión de Riesgo',
        extractedParams: summarizeExtracted(intent, { tickers: tickers.join(', '), benchmark: intent.benchmark, covarianza: intent.covEstimator }),
        trace: [
          `Dominio detectado: Portafolio / Riesgo con ${tickers.length} activos.`,
          `Estimador de covarianza: ${intent.covEstimator}.`,
          `Composición: ${rawNodes.map((n) => n.tool).join(' → ')}.`,
        ],
      }
    );
  }

  // 2. GARCH / Volatility family
  if (/(garch|egarch|gjr|tgarch|igarch|figarch|aparch|volatilidad\s*condicional|heterocedasticidad\s*condicional|clustering\s*de\s*volatilidad)/.test(q)) {
    const rawNodes: RawBlueprintNode[] = [
      intent.tickers.length > 0
        ? { id: 'src', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga serie diaria de ${primaryTicker}.`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } }
        : { id: 'src', tool: 'synthetic', label: 'Serie con regímenes', purpose: 'Genera rendimientos con clustering de volatilidad.', parameters: { scenario: 'regime_returns', n: intent.n ?? 1200, seed: intent.seed } },
    ];
    const rawEdges: RawBlueprintEdge[] = [];
    let lastId = 'src';
    let targetCol = 'retorno';
    if (intent.tickers.length > 0) {
      rawNodes.push({ id: 'ret', tool: 'log_return', label: 'Retorno logarítmico', purpose: 'Convierte precios en rendimientos estacionarios.', parameters: { column: 'Close', periods: 1, nan_policy: 'drop' } });
      rawEdges.push({ source: 'src', target: 'ret' });
      lastId = 'ret';
      targetCol = 'log_return';
    }
    rawNodes.push(
      { id: 'tests', tool: 'stat_tests', label: 'Pruebas ADF/KPSS/ARCH-LM', purpose: 'Verifica estacionariedad y efecto ARCH antes de estimar.', parameters: { columns: targetCol } },
      { id: 'garch', tool: 'garch_model', label: `${intent.garchVariant} (${intent.garchDist})`, purpose: `Estima varianza condicional y compara GARCH vs EGARCH vs GJR.`, parameters: { column: targetCol, variant: intent.garchVariant, dist: intent.garchDist, horizon: intent.horizon ?? 10, compare_variants: 'true' } }
    );
    rawEdges.push({ source: lastId, target: 'tests' }, { source: lastId, target: 'garch' });

    return validateAndLayoutBlueprint(
      rawNodes,
      rawEdges,
      `Volatilidad ${intent.garchVariant} · ${intent.tickers.length > 0 ? primaryTicker : 'Regímenes'}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Flujo de volatilidad condicional ${intent.garchVariant}(1,1) con innovaciones ${intent.garchDist} y contraste ARCH-LM.`],
      {
        domain: 'Volatilidad Condicional (GARCH)',
        extractedParams: summarizeExtracted(intent, { modelo: intent.garchVariant, distribucion: intent.garchDist, serie: intent.tickers.length > 0 ? primaryTicker : 'regime_returns' }),
        trace: [
          `Dominio detectado: Familia GARCH (${intent.garchVariant}, dist: ${intent.garchDist}).`,
          `Composición: ${rawNodes.map((n) => n.tool).join(' → ')}.`,
        ],
      }
    );
  }

  // 3. SARIMAX / SARIMA / ARIMA (with optional TA exogenous features)
  if (/(sarimax|sarima|arima|auto[-_\s]?arima|exogenas?\s*ta|pronostico.*(?:rsi|macd|volumen))/.test(q) && !/fred|tesoro|banco\s*mundial|worldbank/.test(q)) {
    const rawNodes: RawBlueprintNode[] = [
      intent.tickers.length > 0
        ? { id: 'src', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga barras históricas de ${primaryTicker}.`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } }
        : { id: 'src', tool: 'synthetic', label: 'Serie AR(1)', purpose: 'Genera serie temporal autorregresiva sintética.', parameters: { scenario: 'ar1', n: intent.n ?? 240, seed: intent.seed } },
    ];
    const rawEdges: RawBlueprintEdge[] = [];
    let lastId = 'src';
    let targetCol = 'valor';
    const exogCols: string[] = [];

    if (intent.tickers.length > 0) {
      rawNodes.push({ id: 'ret', tool: 'log_return', label: 'Retorno log', purpose: 'Estacionariza la serie de precios.', parameters: { column: 'Close', periods: 1, nan_policy: 'keep' } });
      rawEdges.push({ source: lastId, target: 'ret' });
      lastId = 'ret';
      targetCol = 'log_return';

      const requestedTa = intent.taIndicators.filter((t) => ['rsi', 'volume_indicators', 'bollinger_bands', 'macd'].includes(t));
      const useTa = /sarimax/.test(q) && requestedTa.length === 0 ? (['rsi', 'volume_indicators'] as NodeKind[]) : requestedTa;
      useTa.forEach((tk, idx) => {
        const id = `ta${idx + 1}`;
        rawNodes.push({ id, tool: tk, label: NODE_CATALOG[tk].label, purpose: `Agrega predictor exógeno (${tk}).`, parameters: { nan_policy: idx === useTa.length - 1 ? 'drop' : 'keep' } });
        rawEdges.push({ source: lastId, target: id });
        lastId = id;
        if (tk === 'rsi') exogCols.push('rsi_value');
        if (tk === 'volume_indicators') exogCols.push('vol_ratio');
        if (tk === 'bollinger_bands') exogCols.push('bb_pct_b');
        if (tk === 'macd') exogCols.push('macd_hist');
      });
    }

    rawNodes.push(
      { id: 'tests', tool: 'stat_tests', label: 'ADF / KPSS / PP / Ljung-Box', purpose: 'Audita estacionariedad y autocorrelación serial.', parameters: { columns: targetCol } },
      { id: 'sarimax', tool: 'sarimax_model', label: exogCols.length > 0 ? 'SARIMAX (exógenas shift(1))' : 'ARIMA / SARIMA', purpose: 'Estima y pronostica con bandas al 95% y auto_arima opcional.', parameters: { column: targetCol, exog_cols: exogCols.join(','), p: 1, d: 0, q: 1, P: 0, D: 0, Q: 0, s: 5, horizon: intent.horizon ?? 10, auto_select: /auto/.test(q) ? 'true' : 'false' } }
    );
    rawEdges.push({ source: lastId, target: 'tests' }, { source: lastId, target: 'sarimax' });

    return validateAndLayoutBlueprint(
      rawNodes,
      rawEdges,
      `SARIMAX · ${intent.tickers.length > 0 ? primaryTicker : 'Serie AR(1)'}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [exogCols.length > 0 ? `Modelo SARIMAX con exógenas desplazadas shift(1): ${exogCols.join(', ')}.` : 'Modelo ARIMA/SARIMA con diagnóstico estadístico previo.'],
      {
        domain: 'Series Temporales (ARIMA / SARIMAX)',
        extractedParams: summarizeExtracted(intent, { objetivo: targetCol, exogenas: exogCols.join(', ') || 'ninguna' }),
        trace: [
          `Dominio detectado: ${exogCols.length > 0 ? 'SARIMAX con exógenas TA' : 'ARIMA/SARIMA'}.`,
          `Composición: ${rawNodes.map((n) => n.tool).join(' → ')}.`,
        ],
      }
    );
  }

  // 4. Deep Learning (modular nn_* chain OR pipeline ml_* Dense/LSTM/GRU/Conv1D)
  const isDL = /(deep\s*learning|\bmlp\b|red\s*neuronal|red\s*multicapa|capa\s*por\s*capa|\bdl01\b|\bdl02\b|\blstm\b|\bgru\b|conv1d|\bcnn\b|backprop|dropout|batchnorm|optimizador\s*dl)/.test(q);
  if (isDL) {
    const wantsPipelineDL = intent.dlArch !== 'Dense' || intent.tickers.length > 0 || /pipeline|ml_input|ml_hidden/.test(q);
    if (wantsPipelineDL) {
      const rawNodes: RawBlueprintNode[] = [
        intent.tickers.length > 0
          ? { id: 'src', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga serie diaria de ${primaryTicker}.`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } }
          : { id: 'src', tool: 'synthetic', label: 'Datos no lineales', purpose: 'Genera serie sintética con relación no lineal.', parameters: { scenario: intent.wantsClassification ? 'logistic' : 'nonlinear', n: intent.n ?? 600, seed: intent.seed } },
      ];
      const rawEdges: RawBlueprintEdge[] = [];
      let lastId = 'src';
      if (intent.tickers.length > 0) {
        rawNodes.push(
          { id: 'ret', tool: 'log_return', label: 'Retorno log', purpose: 'Calcula log_return como objetivo.', parameters: { column: 'Close', periods: 1, nan_policy: 'keep' } },
          { id: 'rsi', tool: 'rsi', label: 'RSI (14)', purpose: 'Agrega momentum RSI.', parameters: { column: 'Close', window: 14, nan_policy: 'keep' } },
          { id: 'bb', tool: 'bollinger_bands', label: 'Bollinger (20)', purpose: 'Agrega volatilidad relativa y %B.', parameters: { column: 'Close', window: 20, nan_policy: 'drop' } }
        );
        rawEdges.push({ source: 'src', target: 'ret' }, { source: 'ret', target: 'rsi' }, { source: 'rsi', target: 'bb' });
        lastId = 'bb';
      }
      const target = intent.tickers.length > 0 ? 'log_return' : intent.wantsClassification ? 'clase' : 'y';
      const feats = intent.tickers.length > 0 ? 'log_return,rsi_value,bb_width,bb_pct_b' : 'x';
      rawNodes.push(
        { id: 'inp', tool: 'ml_input', label: 'Capa de Entrada', purpose: 'Estandariza y divide TR/VA/TE sin fuga de datos.', parameters: { target, features: feats, target_shift: intent.tickers.length > 0 ? 'next' : 'same', task: intent.wantsClassification ? 'classification_bin' : 'regression', split_mode: intent.tickers.length > 0 ? 'chronological' : 'random', train_ratio: intent.trainRatio, val_ratio: 0.15, seed: intent.seed } },
        { id: 'h1', tool: 'ml_hidden', label: `Capa ${intent.dlArch} (32)`, purpose: `Capa oculta ${intent.dlArch} con ReLU y Dropout 0.2.`, parameters: { layer_type: intent.dlArch, units: '32', activation: 'ReLU', dropout: 0.2, l2: 0.001, seed: intent.seed } },
        { id: 'h2', tool: 'ml_hidden', label: 'Capa Dense (16)', purpose: 'Segunda capa de compresión de representaciones.', parameters: { layer_type: 'Dense', units: '16', activation: 'Tanh', dropout: 0.1, l2: 0.001, seed: intent.seed + 1 } },
        { id: 'out', tool: 'ml_output', label: 'Capa de Salida', purpose: intent.wantsClassification ? 'Sigmoide para clasificación binaria.' : 'Salida lineal para regresión.', parameters: { output_mode: intent.wantsClassification ? 'classification_bin' : 'regression' } },
        { id: 'opt', tool: 'ml_optimizer', label: 'Optimizador AdamW', purpose: `Entrena con AdamW, CosineAnnealing y EarlyStopping.`, parameters: { optimizer: 'AdamW', learning_rate: 0.008, epochs: intent.epochs, batch_size: '32', scheduler: 'CosineAnnealing', early_stopping: '10', seed: intent.seed } },
        { id: 'eval', tool: 'ml_evaluator', label: 'Evaluador TR/VA/TE', purpose: 'Audita curvas de aprendizaje y brecha de sobreajuste.', parameters: {} }
      );
      rawEdges.push(
        { source: lastId, target: 'inp' },
        { source: 'inp', target: 'h1' },
        { source: 'h1', target: 'h2' },
        { source: 'h2', target: 'out' },
        { source: 'out', target: 'opt' },
        { source: 'opt', target: 'eval' }
      );
      return validateAndLayoutBlueprint(
        rawNodes,
        rawEdges,
        `Deep Learning (${intent.dlArch}) · ${intent.tickers.length > 0 ? primaryTicker : target}`,
        prompt,
        'rules',
        null,
        fallbackReason,
        [`Pipeline Deep Learning con arquitectura ${intent.dlArch} → Dense y optimización AdamW.`],
        {
          domain: 'Deep Learning (Pipeline)',
          extractedParams: summarizeExtracted(intent, { arquitectura: intent.dlArch, epocas: String(intent.epochs), tarea: intent.wantsClassification ? 'clasificación' : 'regresión' }),
          trace: [`Dominio detectado: Deep Learning (${intent.dlArch}).`, `Composición: ${rawNodes.map((n) => n.tool).join(' → ')}.`],
        }
      );
    }

    // Modular layer-by-layer nn_* chain compared against MCO or Logit
    const isCls = intent.wantsClassification || /dl02|logit/.test(q);
    return validateAndLayoutBlueprint(
      [
        { id: 'datos', tool: 'synthetic', label: isCls ? 'Datos logísticos' : 'Datos no lineales', purpose: isCls ? 'Genera x ~ N(0,1) y clase binaria Bernoulli(Λ(-0.4+1.2x)).' : 'Genera y = sin(x) + ruido.', parameters: { scenario: isCls ? 'logistic' : 'nonlinear', n: intent.n ?? (isCls ? 800 : 600), seed: intent.seed } },
        { id: 'particion', tool: 'split', label: 'Train / Test', purpose: 'Partición aleatoria reproducible sin fuga.', parameters: { train_ratio: 0.75, method: 'aleatorio', seed: intent.seed } },
        { id: 'entrada', tool: 'nn_input', label: 'Capa de entrada', purpose: 'Define entrada x con estandarización ajustada en train.', parameters: { features: 'x', standardize: 'si' } },
        { id: 'capa1', tool: 'nn_layer', label: isCls ? 'Capa oculta 1 (8 ReLU)' : 'Capa oculta 1 (32 ReLU)', purpose: 'Primera transformación no lineal densa.', parameters: { layer_type: 'densa', units: isCls ? 8 : 32, activation: 'relu' } },
        { id: 'capa2', tool: 'nn_layer', label: isCls ? 'Capa oculta 2 (4 ReLU)' : 'Capa oculta 2 (16 Tanh)', purpose: 'Segunda capa densa.', parameters: { layer_type: 'densa', units: isCls ? 4 : 16, activation: isCls ? 'relu' : 'tanh' } },
        { id: 'salida', tool: 'nn_output', label: 'Capa de salida', purpose: isCls ? 'Sigmoide + Entropía Cruzada Binaria.' : 'Neurona lineal + MSE.', parameters: { task: isCls ? 'clasificacion' : 'regresion', y: isCls ? 'clase' : 'y' } },
        { id: 'entrenar', tool: 'nn_train', label: 'Entrenar red', purpose: 'Backprop por mini-lotes con Adam, L2 y parada temprana.', parameters: { optimizer: 'adam', learning_rate: 0.01, batch_size: 32, epochs: isCls ? 300 : 350, validation: 0.2, patience: 30, l2: 0.0001, seed: intent.seed } },
        { id: 'eval_red', tool: 'evaluate', label: 'Evaluar red', purpose: 'Evalúa la red fuera de muestra en test.', parameters: {} },
        { id: 'base', tool: isCls ? 'logit' : 'multiple_ols', label: isCls ? 'Logit de referencia' : 'MCO de referencia', purpose: 'Modelo econométrico clásico interpretable.', parameters: isCls ? { y: 'clase', x_cols: 'x' } : { y: 'y', x_cols: 'x', covariance: 'classic' } },
        { id: 'eval_base', tool: 'evaluate', label: isCls ? 'Evaluar Logit' : 'Evaluar MCO', purpose: 'Evalúa la línea base sobre el mismo test.', parameters: {} },
        { id: 'reporte', tool: 'report', label: isCls ? 'Comparativa Red vs Logit' : 'Comparativa Red vs MCO', purpose: 'Contrasta precisión, error y parsimonia (parámetros).', parameters: { title: isCls ? 'DL02 · Red multicapa vs Logit' : 'DL01 · Red multicapa vs MCO', note: isCls ? '¿Cuándo compensa una red frente a un modelo Logit parsimonioso?' : '¿Cuánto mejora la red a MCO frente a una relación no lineal?' } },
      ],
      [
        { source: 'datos', target: 'particion' },
        { source: 'entrada', target: 'capa1' },
        { source: 'capa1', target: 'capa2' },
        { source: 'capa2', target: 'salida' },
        { source: 'salida', target: 'entrenar', source_port: 'network', target_port: 'network' },
        { source: 'particion', target: 'entrenar', source_port: 'train', target_port: 'data' },
        { source: 'entrenar', target: 'eval_red', source_port: 'model', target_port: 'model' },
        { source: 'particion', target: 'eval_red', source_port: 'test', target_port: 'data' },
        { source: 'particion', target: 'base', source_port: 'train', target_port: 'data' },
        { source: 'base', target: 'eval_base', source_port: 'model', target_port: 'model' },
        { source: 'particion', target: 'eval_base', source_port: 'test', target_port: 'data' },
        { source: 'eval_red', target: 'reporte', source_port: 'result', target_port: 'result' },
      ],
      isCls ? 'DL02 · Red multicapa vs Logit' : 'DL01 · Red multicapa vs MCO',
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Arquitectura modular capa por capa (${isCls ? 'clasificación binaria vs Logit' : 'regresión no lineal vs MCO'}).`],
      {
        domain: isCls ? 'Deep Learning · Clasificación (DL02)' : 'Deep Learning · Regresión (DL01)',
        extractedParams: summarizeExtracted(intent, { tarea: isCls ? 'clasificación' : 'regresión', base: isCls ? 'Logit' : 'MCO', semilla: String(intent.seed) }),
        trace: [
          `Dominio detectado: Red multicapa modular vs ${isCls ? 'Logit' : 'MCO'}.`,
          'Cadena de capas: nn_input → nn_layer × 2 → nn_output → nn_train → evaluate.',
        ],
      }
    );
  }

  // 5. Quantitative / QL (Quantile Regression, HAR-RV, Calibrated Probability)
  if (/(cuantil|quantile|pinball|har[-_\s]?rv|volatilidad\s*realizada|probabilidad\s*calibrada|brier|\bql[_\s]?model\b|\bql\b)/.test(q)) {
    const [qLow, qMid, qHigh] = intent.quantiles ?? [0.1, 0.5, 0.9];
    const hasTicker = intent.tickers.length > 0 || !/(sintetic|artificial)/.test(q);
    const rawNodes: RawBlueprintNode[] = [
      hasTicker
        ? { id: 'src', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga barras diarias de ${primaryTicker}.`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } }
        : { id: 'src', tool: 'synthetic', label: 'Datos con regímenes', purpose: 'Genera rendimientos sintéticos con regímenes.', parameters: { scenario: 'regime_returns', n: intent.n ?? 800, seed: intent.seed } },
    ];
    const rawEdges: RawBlueprintEdge[] = [];
    let lastId = 'src';
    if (hasTicker) {
      rawNodes.push(
        { id: 'ret', tool: 'log_return', label: 'Retorno log', purpose: 'Calcula log_return diario.', parameters: { column: 'Close', periods: 1, nan_policy: 'keep' } },
        { id: 'bb', tool: 'bollinger_bands', label: 'Bollinger (20)', purpose: 'Agrega volatilidad relativa (bb_width).', parameters: { column: 'Close', window: 20, nan_policy: 'keep' } },
        { id: 'rsi', tool: 'rsi', label: 'RSI (14)', purpose: 'Agrega indicador de momentum.', parameters: { column: 'Close', window: 14, nan_policy: 'drop' } }
      );
      rawEdges.push({ source: 'src', target: 'ret' }, { source: 'ret', target: 'bb' }, { source: 'bb', target: 'rsi' });
      lastId = 'rsi';
    }
    const target = hasTicker ? 'log_return' : 'retorno';
    const feats = hasTicker ? 'log_return,bb_width,rsi_value' : 'volatilidad_20';
    const modelLabel =
      intent.qlModel === 'quantile_reg'
        ? `QL · Bandas P${Math.round(qLow * 100)}/P${Math.round(qMid * 100)}/P${Math.round(qHigh * 100)}`
        : intent.qlModel === 'har_rv'
          ? 'QL · HAR-RV Multi-Horizonte'
          : 'QL · Probabilidad Calibrada';
    rawNodes.push(
      { id: 'inp', tool: 'ml_input', label: 'Entrada QL', purpose: 'Prepara partición cronológica TR/VA/TE sin fuga.', parameters: { target, features: feats, target_shift: 'next', task: 'regression', split_mode: 'chronological', train_ratio: intent.trainRatio, val_ratio: 0.15, seed: intent.seed } },
      { id: 'ql', tool: 'ql_model', label: modelLabel, purpose: `Ejecuta ${intent.qlModel} reproducible con semilla ${intent.seed}.`, parameters: { model: intent.qlModel, model_name: modelLabel, q_low: qLow, q_mid: qMid, q_high: qHigh, har_short: 1, har_medium: 5, har_long: 22, seed: intent.seed } },
      { id: 'eval', tool: 'ml_evaluator', label: 'Evaluador QL', purpose: 'Audita cobertura, pérdidas y desempeño fuera de muestra.', parameters: {} }
    );
    rawEdges.push({ source: lastId, target: 'inp' }, { source: 'inp', target: 'ql' }, { source: 'ql', target: 'eval' });

    return validateAndLayoutBlueprint(
      rawNodes,
      rawEdges,
      `${modelLabel} · ${hasTicker ? primaryTicker : 'Regímenes'}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Modelo cuantitativo genérico (${intent.qlModel}) reproducible desde cero.`],
      {
        domain: 'Modelado Cuantitativo (QL)',
        extractedParams: summarizeExtracted(intent, { familia: intent.qlModel, semilla: String(intent.seed), ticker: hasTicker ? primaryTicker : 'sintético' }),
        trace: [`Dominio detectado: QL (${intent.qlModel}).`, `Composición: ${rawNodes.map((n) => n.tool).join(' → ')}.`],
      }
    );
  }

  // 6. ML Classical (RandomForest, GradientBoosting, Ridge, Lasso, ElasticNet, SVR/SVC, Logistic)
  if (/(machine\s*learning|\bml\b|random\s*forest|gradient\s*boosting|xgboost|elastic\s*net|\bridge\b|\blasso\b|\bsvr\b|\bsvc\b|arboles?\s*de\s*decision)/.test(q)) {
    const hasTicker = intent.tickers.length > 0;
    const rawNodes: RawBlueprintNode[] = [
      hasTicker
        ? { id: 'src', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga barras diarias de ${primaryTicker}.`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } }
        : { id: 'src', tool: 'synthetic', label: 'Datos tabulares', purpose: 'Genera muestra reproducible para aprendizaje supervisado.', parameters: { scenario: intent.wantsClassification ? 'binario' : 'nonlinear', n: intent.n ?? 500, seed: intent.seed } },
    ];
    const rawEdges: RawBlueprintEdge[] = [];
    let lastId = 'src';
    if (hasTicker) {
      rawNodes.push(
        { id: 'ret', tool: 'log_return', label: 'Retorno log', purpose: 'Calcula log_return diario.', parameters: { column: 'Close', periods: 1, nan_policy: 'keep' } },
        { id: 'rsi', tool: 'rsi', label: 'RSI (14)', purpose: 'Agrega indicador de momentum.', parameters: { column: 'Close', window: 14, nan_policy: 'keep' } },
        { id: 'macd', tool: 'macd', label: 'MACD', purpose: 'Agrega convergencia/divergencia de medias.', parameters: { column: 'Close', nan_policy: 'drop' } }
      );
      rawEdges.push({ source: 'src', target: 'ret' }, { source: 'ret', target: 'rsi' }, { source: 'rsi', target: 'macd' });
      lastId = 'macd';
    }
    const target = hasTicker ? 'log_return' : intent.wantsClassification ? 'compra' : 'y';
    const feats = hasTicker ? 'log_return,rsi_value,macd_hist' : intent.wantsClassification ? 'ingreso,edad' : 'x';
    rawNodes.push(
      { id: 'inp', tool: 'ml_input', label: 'Entrada ML (TR/VA/TE)', purpose: 'Escalado sin fuga y partición reproducible.', parameters: { target, features: feats, target_shift: hasTicker ? 'next' : 'same', task: intent.wantsClassification ? 'classification_bin' : 'regression', split_mode: hasTicker ? 'chronological' : 'random', train_ratio: intent.trainRatio, val_ratio: 0.15, seed: intent.seed } },
      { id: 'ml', tool: 'ml_classical', label: `ML · ${intent.mlModel}`, purpose: `Entrena ${intent.mlModel} y compara frente a línea base Ridge/OLS.`, parameters: { model: intent.mlModel, compare_baseline: 'ridge', seed: intent.seed } },
      { id: 'eval', tool: 'ml_evaluator', label: 'Evaluador ML', purpose: 'Mide desempeño TR/VA/TE y brecha de sobreajuste.', parameters: {} }
    );
    rawEdges.push({ source: lastId, target: 'inp' }, { source: 'inp', target: 'ml' }, { source: 'ml', target: 'eval' });

    return validateAndLayoutBlueprint(
      rawNodes,
      rawEdges,
      `ML Clásico (${intent.mlModel}) · ${hasTicker ? primaryTicker : target}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Flujo supervisado con ${intent.mlModel} comparado contra línea base Ridge.`],
      {
        domain: 'Machine Learning Clásico',
        extractedParams: summarizeExtracted(intent, { algoritmo: intent.mlModel, tarea: intent.wantsClassification ? 'clasificación' : 'regresión', semilla: String(intent.seed) }),
        trace: [`Dominio detectado: ML clásico (${intent.mlModel}).`, `Composición: ${rawNodes.map((n) => n.tool).join(' → ')}.`],
      }
    );
  }

  // 7. Game Theory (all 9 models)
  if (/(teoria\s*de\s*juegos|nash|cournot|stackelberg|bertrand|minimax|suma\s*cero|dilema\s*del\s*prisionero|subasta|replicador|shapley|\bess\b|oligopolio)/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'gt', tool: 'game_theory', label: `Teoría de Juegos · ${intent.gameModel}`, purpose: `Resuelve el equilibrio matemático del modelo ${intent.gameModel}.`, parameters: { model: intent.gameModel } },
      ],
      [],
      `Teoría de Juegos · ${intent.gameModel}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Modelo estratégico seleccionado: ${intent.gameModel}.`],
      {
        domain: 'Teoría de Juegos',
        extractedParams: { modelo: intent.gameModel },
        trace: [`Dominio detectado: Teoría de Juegos (${intent.gameModel}).`, 'Composición: game_theory.'],
      }
    );
  }

  // 8. Technical Analysis (OHLCV + custom indicator chain)
  if (intent.taIndicators.length > 0 || (intent.tickers.length > 0 && /(analisis\s*tecnico|\bta\b|ohlcv|yfinance|yahoo|indicador|tendencia|momentum|precio|grafic)/.test(q))) {
    const chain: NodeKind[] = intent.taIndicators.length > 0 ? intent.taIndicators : ['log_return', 'sma', 'rsi', 'macd', 'bollinger_bands'];
    const rawNodes: RawBlueprintNode[] = [
      { id: 'ohlcv', tool: 'ohlcv', label: `OHLCV ${primaryTicker}`, purpose: `Descarga barras diarias de ${primaryTicker} (${intent.start} → ${intent.end}).`, parameters: { ticker: primaryTicker, interval: '1d', start: intent.start, end: intent.end, bars: intent.bars } },
    ];
    const rawEdges: RawBlueprintEdge[] = [];
    let lastId = 'ohlcv';
    chain.forEach((tk, idx) => {
      const id = `ta${idx + 1}`;
      const params: Record<string, ParamValue> = { nan_policy: 'keep' };
      if (intent.window && (tk === 'sma' || tk === 'rsi' || tk === 'bollinger_bands' || tk === 'vwap')) params.window = intent.window;
      if (intent.window && tk === 'ema') params.span = intent.window;
      rawNodes.push({ id, tool: tk, label: NODE_CATALOG[tk].label, purpose: NODE_CATALOG[tk].detail, parameters: params });
      rawEdges.push({ source: lastId, target: id });
      lastId = id;
    });
    if (/estadistic|adf|kpss|test|prueba/.test(q)) {
      rawNodes.push({ id: 'tests', tool: 'stat_tests', label: 'Batería estadística', purpose: 'Contrasta estacionariedad, normalidad y efecto ARCH.', parameters: {} });
      rawEdges.push({ source: lastId, target: 'tests' });
    }
    return validateAndLayoutBlueprint(
      rawNodes,
      rawEdges,
      `Análisis Técnico · ${primaryTicker}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Cadena técnica personalizada para ${primaryTicker}: ${chain.join(' → ')}.`],
      {
        domain: 'Análisis Técnico (TA)',
        extractedParams: summarizeExtracted(intent, { ticker: primaryTicker, rango: `${intent.start} → ${intent.end}`, indicadores: chain.join(', ') }),
        trace: [`Dominio detectado: Análisis Técnico sobre ${primaryTicker}.`, `Indicadores extraídos: ${chain.join(', ')}.`, `Composición: ${rawNodes.map((n) => n.tool).join(' → ')}.`],
      }
    );
  }

  // 9. FRED live macro series
  if (/(fred|tesoro|reserva federal|dgs10|dgs2|unrate|desempleo.*ee|curva de rend|fedfunds|vixcls|t10y2y)/.test(q)) {
    const match = FRED_ITEMS.find((i) => i.id === intent.fredSeries);
    return validateAndLayoutBlueprint(
      [
        { id: 'src', tool: 'fred', label: `FRED ${intent.fredSeries}`, purpose: match ? match.title : `Descarga la serie macro ${intent.fredSeries} en vivo desde FRED.`, parameters: { series: intent.fredSeries, frequency: 'annual', start: 2000, end: 2025 } },
        { id: 'tp', tool: 'time_plot', label: 'Serie temporal', purpose: 'Visualiza la evolución histórica.', parameters: { time_col: 'periodo', value_col: 'valor', title: `${intent.fredSeries} (FRED)` } },
        { id: 'adf', tool: 'unit_root', label: 'Raíz unitaria (ADF/KPSS)', purpose: 'Evalúa estacionariedad.', parameters: { column: 'valor' } },
        { id: 'ar', tool: 'arima', label: 'AR(1) / Pronóstico', purpose: 'Ajusta un modelo autorregresivo con bandas 95%.', parameters: { column: 'valor', p: 1, horizon: intent.horizon ?? 5 } },
      ],
      [
        { source: 'src', target: 'tp' },
        { source: 'src', target: 'adf' },
        { source: 'src', target: 'ar' },
      ],
      `FRED · ${intent.fredSeries}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto por reglas con la fuente en vivo de FRED (fred.stlouisfed.org).'],
      {
        domain: 'Macroeconomía en Vivo (FRED)',
        extractedParams: { serie: intent.fredSeries, horizonte: String(intent.horizon ?? 5) },
        trace: [`Dominio detectado: Serie macro FRED (${intent.fredSeries}).`, 'Composición: fred → time_plot + unit_root + arima.'],
      }
    );
  }

  // 10. World Bank live macro
  if (/(banco mundial|worldbank|inflacion|pib|mexico|colombia|espana|argentina|chile|brasil|peru)/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'wb', tool: 'worldbank', label: `Banco Mundial · ${intent.country}`, purpose: `Descarga el indicador ${intent.wbIndicator} para ${intent.country}.`, parameters: { country: intent.country, indicator: intent.wbIndicator, start: 2000, end: 2023 } },
        { id: 'tp', tool: 'time_plot', label: 'Serie temporal', purpose: 'Visualiza tendencia y quiebres.', parameters: { time_col: 'periodo', value_col: 'valor', title: `${intent.wbIndicator} (${intent.country})` } },
        { id: 'adf', tool: 'unit_root', label: 'Raíz unitaria (ADF/KPSS)', purpose: 'Evalúa si la serie es estacionaria.', parameters: { column: 'valor' } },
        { id: 'ar', tool: 'arima', label: 'Pronóstico AR(1)', purpose: 'Estima dinámica temporal y proyecta.', parameters: { column: 'valor', p: 1, horizon: intent.horizon ?? 4 } },
      ],
      [
        { source: 'wb', target: 'tp' },
        { source: 'wb', target: 'adf' },
        { source: 'wb', target: 'ar' },
      ],
      `Macroeconomía ${intent.country} · Banco Mundial`,
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto por reglas con datos anuales del Banco Mundial.'],
      {
        domain: 'Macroeconomía (Banco Mundial)',
        extractedParams: { pais: intent.country, indicador: intent.wbIndicator },
        trace: [`Dominio detectado: Banco Mundial (${intent.country}, ${intent.wbIndicator}).`, 'Composición: worldbank → time_plot + unit_root + arima.'],
      }
    );
  }

  // 11. Matrix OLS + Wald Test + Prediction
  if (/(matricial|matrix_ols|wald|prediccion.*x0|hipotesis\s*lineal)/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'src', tool: 'simulate', label: 'Datos simulados', purpose: 'Genera tabla consumo e ingreso reproducible.', parameters: { n: intent.n ?? 100, seed: intent.seed, intercept: 12, slope: 0.72, noise: 8 } },
        { id: 'mat', tool: 'matrix_ols', label: 'MCO matricial (Y = Xβ + u)', purpose: 'Muestra X, Y, X′X, (X′X)⁻¹, β̂, t y F.', parameters: { y: 'consumo', x_cols: 'ingreso', include_intercept: 'yes', covariance: 'classic' } },
        { id: 'wald', tool: 'wald_test', label: 'Wald Test (H₀: Rβ = q)', purpose: 'Contrasta restricciones lineales vía χ² y F.', parameters: { restrictions: 'ingreso = 0.7', alpha: 0.05 } },
        { id: 'pred', tool: 'predict', label: 'Predicción (ŷ₀ = x₀′β̂)', purpose: 'Calcula IC de la media e IP individual.', parameters: { values: 'ingreso=75', level: 0.95 } },
      ],
      [
        { source: 'src', target: 'mat' },
        { source: 'mat', target: 'wald', source_port: 'model', target_port: 'model' },
        { source: 'mat', target: 'pred', source_port: 'model', target_port: 'model' },
      ],
      'MCO matricial · Wald Test y Predicción',
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Estima β̂ = (X′X)⁻¹X′Y con contraste de Wald e intervalos IC/IP.'],
      {
        domain: 'Econometría Matricial e Inferencia',
        extractedParams: summarizeExtracted(intent),
        trace: ['Dominio detectado: MCO matricial + Wald + Predicción.', 'Composición: simulate → matrix_ols → wald_test + predict.'],
      }
    );
  }

  // 12. K-means / clusters / PCA
  if (/(kmeans|k-means|cluster|segmenta|agrupa|pca|componentes principales|silueta)/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'src', tool: 'synthetic', label: 'Datos 3 segmentos', purpose: 'Genera una muestra con grupos diferenciados.', parameters: { scenario: 'clusters', n: intent.n ?? 150, seed: intent.seed } },
        { id: 'km', tool: 'kmeans', label: `K-means (k=${intent.k})`, purpose: 'Segmenta y calcula índice de silueta.', parameters: { x: 'x1', y: 'x2', k: intent.k } },
        { id: 'pca', tool: 'pca', label: 'PCA estandarizado', purpose: 'Resume la varianza explicada.', parameters: { columns: 'x1,x2' } },
      ],
      [
        { source: 'src', target: 'km' },
        { source: 'src', target: 'pca' },
      ],
      `Segmentación K-means (k=${intent.k}) y PCA`,
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto por reglas para aprendizaje no supervisado.'],
      {
        domain: 'Aprendizaje No Supervisado',
        extractedParams: summarizeExtracted(intent, { k: String(intent.k) }),
        trace: [`Dominio detectado: K-means (k=${intent.k}) y PCA.`, 'Composición: synthetic → kmeans + pca.'],
      }
    );
  }

  // 13. Outliers / Huber
  if (/(atipic|outlier|huber|robust)/.test(q) && !/mco.*robust|ols.*robust|ingreso.*consumo/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'src', tool: 'synthetic', label: 'Escenario atípicos', purpose: 'Simula puntos de alto apalancamiento.', parameters: { scenario: 'outliers', n: intent.n ?? 120, seed: intent.seed } },
        { id: 'ols', tool: 'ols', label: 'OLS clásico', purpose: 'Referencia sensible a atípicos.', parameters: { x: 'x', y: 'y', covariance: 'classic' } },
        { id: 'hub', tool: 'robust', label: 'Regresión Huber', purpose: 'Reduce peso de observaciones extremas.', parameters: { y: 'y', x_cols: 'x', delta: 1.345 } },
        { id: 'cmp', tool: 'compare_models', label: 'Comparar OLS vs Huber', purpose: 'Contrasta ajuste y parsimonia.' },
      ],
      [
        { source: 'src', target: 'ols' },
        { source: 'src', target: 'hub' },
        { source: 'ols', target: 'cmp', source_port: 'model', target_port: 'model_a' },
        { source: 'hub', target: 'cmp', source_port: 'model', target_port: 'model_b' },
      ],
      'OLS frente a Huber con atípicos',
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto por reglas para comparar estimación robusta y OLS.'],
      {
        domain: 'Estimación Robusta',
        extractedParams: summarizeExtracted(intent),
        trace: ['Dominio detectado: OLS vs Huber frente a atípicos.', 'Composición: synthetic → ols + robust → compare_models.'],
      }
    );
  }

  // 14. Logit / binario
  if (/(logit|binari|probabilidad|clasificac)/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'src', tool: 'synthetic', label: 'Datos binarios', purpose: 'Muestra con variable respuesta 0/1.', parameters: { scenario: 'binario', n: intent.n ?? 160, seed: intent.seed } },
        { id: 'lg', tool: 'logit', label: 'Logit binario', purpose: 'Estima P(compra=1 | x) por MV.', parameters: { y: 'compra', x_cols: 'ingreso,edad' } },
        { id: 'rep', tool: 'report', label: 'Resumen ejecutivo', purpose: 'Sintetiza coeficientes y ajuste.', parameters: { title: 'Modelo Logit binario' } },
      ],
      [
        { source: 'src', target: 'lg' },
        { source: 'lg', target: 'rep', source_port: 'model', target_port: 'model' },
      ],
      'Clasificación binaria Logit',
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto por reglas para respuesta binaria.'],
      {
        domain: 'Modelos No Lineales (Logit)',
        extractedParams: summarizeExtracted(intent),
        trace: ['Dominio detectado: Regresión Logit binaria.', 'Composición: synthetic → logit → report.'],
      }
    );
  }

  // 15. IV / Endogeneidad / card
  if (/(instrumental|2sls|endogen|card)/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'src', tool: 'wooldridge', label: 'Wooldridge card', purpose: 'Carga retorno a educación e instrumento nearc4.', parameters: { dataset: 'card' } },
        { id: 'ols', tool: 'ols', label: 'OLS (referencia)', purpose: 'Estimación sesgada si hay endogeneidad.', parameters: { x: 'educ', y: 'wage', covariance: 'HC3' } },
        { id: 'iv', tool: 'iv2sls', label: 'IV / 2SLS', purpose: 'Corrige endogeneidad con nearc4.', parameters: { y: 'wage', endogenous: 'educ', instrument: 'nearc4', controls: 'exper' } },
        { id: 'cmp', tool: 'compare_models', label: 'Comparar OLS vs 2SLS', purpose: 'Mide el cambio en el estimador.' },
      ],
      [
        { source: 'src', target: 'ols' },
        { source: 'src', target: 'iv' },
        { source: 'ols', target: 'cmp', source_port: 'model', target_port: 'model_a' },
        { source: 'iv', target: 'cmp', source_port: 'model', target_port: 'model_b' },
      ],
      'Variables instrumentales (2SLS)',
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto por reglas para identificación causal con 2SLS.'],
      {
        domain: 'Inferencia Causal (IV / 2SLS)',
        extractedParams: { dataset: 'card', instrumento: 'nearc4' },
        trace: ['Dominio detectado: Variables instrumentales (2SLS).', 'Composición: wooldridge(card) → ols + iv2sls → compare_models.'],
      }
    );
  }

  // 16. wage1 / salario / regresión múltiple / VIF
  if (/(wage1|salario|multiple|multicolineal|vif)/.test(q)) {
    return validateAndLayoutBlueprint(
      [
        { id: 'src', tool: 'wooldridge', label: 'Wooldridge wage1', purpose: 'Carga salarios, educación, experiencia y antigüedad.', parameters: { dataset: 'wage1' } },
        { id: 'corr', tool: 'correlation', label: 'Correlación', purpose: 'Detecta relación entre regresores.', parameters: { columns: 'wage,educ,exper,tenure,female' } },
        { id: 'mols', tool: 'multiple_ols', label: 'OLS múltiple (HC3)', purpose: 'Estima retornos parciales ceteris paribus.', parameters: { y: 'wage', x_cols: 'educ,exper,tenure,female', covariance: 'HC3' } },
        { id: 'diag', tool: 'diagnostics', label: 'Diagnóstico VIF/BP', purpose: 'Audita heterocedasticidad y multicolinealidad.' },
      ],
      [
        { source: 'src', target: 'corr' },
        { source: 'src', target: 'mols' },
        { source: 'mols', target: 'diag', source_port: 'model', target_port: 'model' },
      ],
      'Salarios wage1 · OLS múltiple',
      prompt,
      'rules',
      null,
      fallbackReason,
      ['Blueprint compuesto por reglas sobre la muestra educativa wage1.'],
      {
        domain: 'Econometría Clásica (OLS Múltiple)',
        extractedParams: { dataset: 'wage1', covarianza: 'HC3' },
        trace: ['Dominio detectado: Regresión múltiple y VIF (wage1).', 'Composición: wooldridge(wage1) → correlation + multiple_ols → diagnostics.'],
      }
    );
  }

  // 17. Smart template retrieval fallback over curated EXAMPLE_PROJECTS
  const isClassicIngresoConsumo = /ingreso/.test(q) && /consumo/.test(q) && !/(csv|matricial|wald)/.test(q);
  const bestMatch = isClassicIngresoConsumo ? null : findBestExampleMatch(prompt);
  if (bestMatch) {
    const cloned = JSON.parse(JSON.stringify(bestMatch.example.project)) as Project;
    const rawNodes: RawBlueprintNode[] = cloned.nodes.map((n) => ({
      id: n.id,
      tool: n.type,
      label: n.label,
      purpose: NODE_CATALOG[n.type]?.detail,
      parameters: n.parameters,
    }));
    const rawEdges: RawBlueprintEdge[] = cloned.edges.map((e) => ({
      source: e.source,
      target: e.target,
      source_port: e.source_port,
      target_port: e.target_port,
    }));
    return validateAndLayoutBlueprint(
      rawNodes,
      rawEdges,
      `${bestMatch.example.title}`,
      prompt,
      'rules',
      null,
      fallbackReason,
      [`Adaptado desde el ejemplo curado ${bestMatch.example.module} · ${bestMatch.example.title}.`],
      {
        domain: bestMatch.example.category,
        extractedParams: summarizeExtracted(intent, { modulo_base: bestMatch.example.module }),
        trace: [
          `Coincidencia por recuperación semántica: ${bestMatch.example.module} (${bestMatch.example.title}).`,
          `Nodos reutilizados y re-maquetados: ${rawNodes.length}.`,
        ],
      }
    );
  }

  // 18. Default: Ingreso y consumo + OLS + Diagnósticos + Normalidad de residuos
  return validateAndLayoutBlueprint(
    [
      { id: 'src', tool: 'simulate', label: 'Datos simulados', purpose: 'Genera ingreso y consumo reproducible.', parameters: { n: intent.n ?? 120, seed: intent.seed, intercept: 12, slope: 0.72, noise: 9 } },
      { id: 'desc', tool: 'describe', label: 'Descriptivos', purpose: 'Inspecciona media, desviación y asimetría.' },
      { id: 'ols', tool: 'ols', label: 'Regresión OLS (HC3)', purpose: 'Estima el efecto del ingreso en el consumo.', parameters: { x: 'ingreso', y: 'consumo', covariance: 'HC3' } },
      { id: 'sc', tool: 'scatter', label: 'Dispersión OLS', purpose: 'Grafica los datos con la recta estimada.', parameters: { x: 'ingreso', y: 'consumo', title: 'Consumo frente a ingreso' } },
      { id: 'diag', tool: 'diagnostics', label: 'Diagnóstico del modelo', purpose: 'Evalúa Breusch–Pagan y Durbin–Watson.' },
      { id: 'rn', tool: 'residual_normality', label: 'Normalidad de residuos', purpose: 'Aplica Jarque–Bera y gráfico Q–Q.' },
    ],
    [
      { source: 'src', target: 'desc' },
      { source: 'src', target: 'ols' },
      { source: 'src', target: 'sc' },
      { source: 'ols', target: 'diag', source_port: 'model', target_port: 'model' },
      { source: 'ols', target: 'rn', source_port: 'model', target_port: 'model' },
    ],
    'Ingreso y consumo · OLS robusto',
    prompt,
    'rules',
    null,
    fallbackReason,
    ['Blueprint compuesto por reglas con auditoría de heterocedasticidad y normalidad residual.'],
    {
      domain: 'Econometría Clásica (OLS)',
      extractedParams: summarizeExtracted(intent, { covarianza: 'HC3' }),
      trace: [
        'Dominio por defecto: Regresión lineal OLS con diagnósticos completos.',
        'Composición: simulate → describe + ols + scatter → diagnostics + residual_normality.',
      ],
    }
  );
}
