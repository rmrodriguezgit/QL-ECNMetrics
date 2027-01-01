import { execFile } from 'node:child_process';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

const AI_ENABLED = process.env.ENABLE_AI === 'true';

function getAiClient(): GoogleGenAI | null {
  if (!AI_ENABLED) return null;
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function sendAiDisabled(res: express.Response) {
  return res.status(503).json({
    code: AI_ENABLED ? 'AI_UNAVAILABLE' : 'AI_DISABLED',
    error: AI_ENABLED
      ? 'La clave GEMINI_API_KEY no está configurada o activa; se usó el motor local.'
      : 'Modo local activo (0 tokens). Las funciones IA en la nube están desactivadas.',
  });
}

function handleAiError(res: express.Response, err: unknown, fallbackMsg: string) {
  const raw = err instanceof Error ? err.message : String(err);
  const body = (err as { body?: string })?.body ?? '';
  const combined = `${raw} ${body}`;
  if (/API_KEY_INVALID|API key not valid/i.test(combined)) {
    return res.status(503).json({
      code: 'AI_UNAVAILABLE',
      error: 'La clave GEMINI_API_KEY no está activa en este entorno; se usó el motor local basado en reglas y fichas.',
    });
  }
  return res.status(502).json({ error: `${fallbackMsg}: ${raw}` });
}

async function createServer() {
  const app = express();
  const session = process.env.ECN_SESSION;
  app.use((req, res, next) => {
    if (req.headers.host !== '127.0.0.1:' + PORT && req.headers.host !== 'localhost:' + PORT)
      return res.sendStatus(403);
    if (session && req.path.startsWith('/api/') && req.get('X-ECN-Session') !== session)
      return res.sendStatus(403);
    if (session) res.set('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'; object-src 'none'");
    next();
  });
  app.use(express.json({ limit: '2mb' }));
  app.post('/api/fit', (req, res) => {
    const pairs = req.body?.pairs;
    if (!Array.isArray(pairs) || pairs.length > 50000 ||
        pairs.some(p => !Array.isArray(p) || p.length !== 2 || !p.every(Number.isFinite)))
      return res.status(400).json({error: 'Se admiten hasta 50 000 pares numéricos.'});
    const binary = path.join(__dirname, isProd ? '../MacOS/ecn-fit' : 'target/release/ecn-fit');
    const child = execFile(binary, [], {timeout: 5000}, (error, stdout, stderr) => {
      if (error) return res.status(422).json({error: stderr.trim().replace(/^Error: |"/g, '') || 'Motor Rust no disponible.'});
      res.type('json').send(stdout);
    });
    child.stdin?.on('error', () => {}).end(pairs.map(p => p.join(' ')).join('\n'));
  });

  // Expose whether cloud Gemini AI is enabled (never exposes secrets)
  app.get('/api/ai/status', (_req, res) => {
    const active = getAiClient() !== null;
    res.json({ enabled: active, mode: active ? 'cloud' : 'local' });
  });

  // Expose semantic version dynamically from package.json (single source of truth)
  app.get('/api/version', async (_req, res) => {
    try {
      const { readFileSync } = await import('fs');
      const pkg = JSON.parse(readFileSync(path.resolve(__dirname, 'package.json'), 'utf8'));
      let commit = 'local';
      try {
        const { execSync } = await import('child_process');
        commit = execSync('git rev-parse --short HEAD', { stdio: ['ignore', 'pipe', 'ignore'] })
          .toString()
          .trim() || 'local';
      } catch {
        // Git repo may not be initialized yet
      }
      res.json({
        name: pkg.name ?? 'ql-econometrics-ia',
        version: pkg.version ?? '1.2.0',
        commit,
        buildDate: new Date().toISOString().slice(0, 10),
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Error reading version' });
    }
  });

  // Cached Spanish World Bank WDI indicator catalog & topics
  interface WBTopic {
    id: string;
    name: string;
  }
  interface WBIndicatorItem {
    id: string;
    name: string;
    unit: string;
    sourceNote: string;
    topics: WBTopic[];
  }

  let wbTopicsCache: { at: number; items: WBTopic[] } | null = null;
  let wbWdiCache: { at: number; items: WBIndicatorItem[] } | null = null;
  const wbAvailCache = new Map<string, { at: number; entry: { year: string; value: number } | null }>();
  const WB_CATALOG_TTL = 12 * 60 * 60 * 1000;
  const WB_AVAIL_TTL = 6 * 60 * 60 * 1000;

  function normalizeText(s: string): string {
    return s
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '');
  }

  function mapWbIndicator(raw: {
    id?: string;
    name?: string;
    unit?: string;
    sourceNote?: string;
    topics?: Array<{ id?: string; value?: string }>;
  }): WBIndicatorItem {
    const note = String(raw.sourceNote || '').replace(/\s+/g, ' ').trim();
    return {
      id: String(raw.id || ''),
      name: String(raw.name || raw.id || '').trim(),
      unit: String(raw.unit || '').trim(),
      sourceNote: note.length > 220 ? `${note.slice(0, 217)}…` : note,
      topics: Array.isArray(raw.topics)
        ? raw.topics
            .filter((t) => t && t.id && t.value && t.value.trim())
            .map((t) => ({ id: String(t.id).trim(), name: String(t.value).trim() }))
        : [],
    };
  }

  async function loadWbTopics(): Promise<WBTopic[]> {
    if (wbTopicsCache && Date.now() - wbTopicsCache.at < WB_CATALOG_TTL) {
      return wbTopicsCache.items;
    }
    const r = await fetch('https://api.worldbank.org/v2/es/topic?format=json&per_page=50', {
      signal: AbortSignal.timeout(10000),
    });
    if (!r.ok) return wbTopicsCache?.items ?? [];
    const payload = await r.json();
    const list = Array.isArray(payload) && Array.isArray(payload[1]) ? payload[1] : [];
    const items = list
      .filter((t: { id?: string; value?: string }) => t?.id && t?.value)
      .map((t: { id: string; value: string }) => ({ id: String(t.id).trim(), name: String(t.value).trim() }))
      .sort((a: WBTopic, b: WBTopic) => a.name.localeCompare(b.name, 'es'));
    wbTopicsCache = { at: Date.now(), items };
    return items;
  }

  async function loadWbWdiCatalog(): Promise<WBIndicatorItem[]> {
    if (wbWdiCache && Date.now() - wbWdiCache.at < WB_CATALOG_TTL) {
      return wbWdiCache.items;
    }
    const r = await fetch('https://api.worldbank.org/v2/es/indicator?format=json&source=2&per_page=2000&page=1', {
      signal: AbortSignal.timeout(15000),
    });
    if (!r.ok) {
      throw new Error(`Banco Mundial respondió HTTP ${r.status} al cargar el catálogo.`);
    }
    const payload = await r.json();
    const rawList = Array.isArray(payload) && Array.isArray(payload[1]) ? payload[1] : [];
    const items = rawList
      .map(mapWbIndicator)
      .filter((item: WBIndicatorItem) => item.id && item.name);
    wbWdiCache = { at: Date.now(), items };
    return items;
  }

  // Paginated searchable World Bank indicator catalog (Spanish)
  app.get('/api/worldbank/indicators', async (req, res) => {
    try {
      const q = String(req.query.q || '').trim();
      const topic = String(req.query.topic || '').replace(/[^0-9]/g, '');
      const scope = req.query.scope === 'all' ? 'all' : 'wdi';
      const perPage = Math.max(5, Math.min(50, Number(req.query.perPage || 15)));
      const page = Math.max(1, Number(req.query.page || 1));

      const topics = await loadWbTopics().catch(() => [] as WBTopic[]);

      // Direct browse of full catalog (29,544+ indicators) when scope=all and no search text
      if (scope === 'all' && !q) {
        const base = topic
          ? `https://api.worldbank.org/v2/es/topic/${topic}/indicator?format=json&per_page=${perPage}&page=${page}`
          : `https://api.worldbank.org/v2/es/indicator?format=json&per_page=${perPage}&page=${page}`;
        const r = await fetch(base, { signal: AbortSignal.timeout(12000) });
        if (!r.ok) {
          return res.status(502).json({ error: `Banco Mundial respondió HTTP ${r.status}.` });
        }
        const payload = await r.json();
        const meta = Array.isArray(payload) && payload[0] ? payload[0] : { page: 1, pages: 1, total: 0 };
        const rawList = Array.isArray(payload) && Array.isArray(payload[1]) ? payload[1] : [];
        const items = rawList.map(mapWbIndicator).filter((i: WBIndicatorItem) => i.id && i.name);
        return res.json({
          page: Number(meta.page || page),
          perPage,
          total: Number(meta.total || items.length),
          totalPages: Math.max(1, Number(meta.pages || 1)),
          scope: 'all',
          topics,
          items,
        });
      }

      // Fast cached search/pagination across WDI (1,498 Spanish indicators)
      const catalog = await loadWbWdiCatalog();
      const normQ = normalizeText(q);
      const terms = normQ.split(/\s+/).filter(Boolean);

      let matches = catalog.filter((item) => {
        if (topic && !item.topics.some((t) => t.id === topic)) return false;
        if (!terms.length) return true;
        const hay = normalizeText(`${item.id} ${item.name} ${item.topics.map((t) => t.name).join(' ')} ${item.sourceNote}`);
        return terms.every((term) => hay.includes(term));
      });

      // Rank exact/prefix ID & name matches first when searching
      if (terms.length) {
        matches = [...matches].sort((a, b) => {
          const score = (item: WBIndicatorItem) => {
            const id = normalizeText(item.id);
            const name = normalizeText(item.name);
            if (id === normQ) return 0;
            if (id.startsWith(normQ)) return 1;
            if (name.startsWith(normQ)) return 2;
            if (terms.every((t) => name.includes(t))) return 3;
            if (terms.every((t) => id.includes(t))) return 4;
            return 5;
          };
          return score(a) - score(b) || a.name.localeCompare(b.name, 'es');
        });
      }

      // If user typed a specific World Bank code outside WDI, look it up directly
      if (matches.length === 0 && /^[A-Za-z0-9._-]{4,40}$/.test(q)) {
        const directUrl = `https://api.worldbank.org/v2/es/indicator/${encodeURIComponent(q)}?format=json`;
        const dr = await fetch(directUrl, { signal: AbortSignal.timeout(8000) }).catch(() => null);
        if (dr && dr.ok) {
          const dPayload = await dr.json().catch(() => null);
          const dList = Array.isArray(dPayload) && Array.isArray(dPayload[1]) ? dPayload[1] : [];
          if (dList.length > 0) {
            matches = dList.map(mapWbIndicator).filter((i: WBIndicatorItem) => i.id && i.name);
          }
        }
      }

      const total = matches.length;
      const totalPages = Math.max(1, Math.ceil(total / perPage));
      const safePage = Math.min(page, totalPages);
      const startIdx = (safePage - 1) * perPage;
      const items = matches.slice(startIdx, startIdx + perPage);

      return res.json({
        page: safePage,
        perPage,
        total,
        totalPages,
        scope: 'wdi',
        topics,
        items,
      });
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al consultar indicadores del Banco Mundial.',
      });
    }
  });

  // Live latest observation check per country for the current page of indicators
  app.get('/api/worldbank/availability', async (req, res) => {
    try {
      const country = String(req.query.country || 'MEX').replace(/[^A-Za-z0-9;]/g, '').toUpperCase();
      const rawIds = String(req.query.indicators || '')
        .split(';')
        .map((s) => s.replace(/[^A-Za-z0-9._-]/g, '').trim())
        .filter(Boolean)
        .slice(0, 20);

      if (!country || rawIds.length === 0) {
        return res.json({ country, data: {} });
      }

      const data: Record<string, { year: string; value: number } | null> = {};
      const missing: string[] = [];

      for (const id of rawIds) {
        const key = `${country}:${id}`;
        const cached = wbAvailCache.get(key);
        if (cached && Date.now() - cached.at < WB_AVAIL_TTL) {
          data[id] = cached.entry;
        } else {
          missing.push(id);
        }
      }

      if (missing.length > 0) {
        const joined = missing.join(';');
        const url = `https://api.worldbank.org/v2/es/country/${country}/indicator/${encodeURIComponent(joined)}?source=2&format=json&mrnev=1&per_page=100`;
        const r = await fetch(url, { signal: AbortSignal.timeout(10000) }).catch(() => null);
        const found = new Set<string>();
        if (r && r.ok) {
          const payload = await r.json().catch(() => null);
          const rows = Array.isArray(payload) && Array.isArray(payload[1]) ? payload[1] : [];
          for (const row of rows as Array<{
            indicator?: { id?: string };
            date?: string;
            value?: number | null;
          }>) {
            const id = row?.indicator?.id;
            if (!id || row.value === null || row.value === undefined || !Number.isFinite(Number(row.value))) continue;
            const entry = { year: String(row.date || ''), value: Number(row.value) };
            data[id] = entry;
            wbAvailCache.set(`${country}:${id}`, { at: Date.now(), entry });
            found.add(id);
          }
        }
        // Mark indicators without data in WDI batch as null (cached)
        for (const id of missing) {
          if (!found.has(id)) {
            data[id] = null;
            if (r && r.ok) {
              wbAvailCache.set(`${country}:${id}`, { at: Date.now(), entry: null });
            }
          }
        }
      }

      return res.json({ country, data });
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al verificar disponibilidad por país.',
      });
    }
  });

  // Live World Bank API v2 proxy
  app.get('/api/worldbank', async (req, res) => {
    try {
      const country = String(req.query.country || 'MEX').replace(/[^A-Za-z0-9;]/g, '').toUpperCase();
      const indicator = String(req.query.indicator || 'NY.GDP.PCAP.KD').replace(/[^A-Za-z0-9._-]/g, '');
      const start = Math.max(1960, Math.min(2025, Number(req.query.start || 2000)));
      const end = Math.max(start, Math.min(2026, Number(req.query.end || 2023)));

      const wbUrl = `https://api.worldbank.org/v2/es/country/${country}/indicator/${indicator}?format=json&date=${start}:${end}&per_page=200`;
      const response = await fetch(wbUrl, { signal: AbortSignal.timeout(10000) });
      if (!response.ok) {
        return res.status(502).json({ error: `Banco Mundial respondió HTTP ${response.status}` });
      }
      const payload = await response.json();
      if (!Array.isArray(payload) || payload.length < 2 || !Array.isArray(payload[1])) {
        return res.status(404).json({ error: `No se encontraron datos para ${indicator} en ${country}.` });
      }
      const items = payload[1] as Array<{ date: string; value: number | null; indicator?: { value?: string } }>;
      const rows = items
        .map((item) => ({
          periodo: Number(item.date),
          valor: item.value === null ? null : Number(item.value),
        }))
        .filter((r) => Number.isFinite(r.periodo))
        .sort((a, b) => a.periodo - b.periodo);
      const indicatorName = items[0]?.indicator?.value || indicator;
      return res.json({ country, indicator, indicatorName, rows });
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al consultar la API del Banco Mundial.',
      });
    }
  });

  // Live Wooldridge full-dataset proxy (official textbook CSV mirror via Rdatasets)
  const wooldridgeCache = new Map<
    string,
    {
      expiresAt: number;
      payload: {
        dataset: string;
        source: string;
        columns: string[];
        numericColumns: string[];
        rows: Array<Record<string, number | string | null>>;
      };
    }
  >();

  function parseWooldridgeCsvLine(line: string): string[] {
    const out: string[] = [];
    let cur = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === ',' && !inQuotes) {
        out.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
    out.push(cur);
    return out;
  }

  app.get('/api/wooldridge', async (req, res) => {
    try {
      const dataset = String(req.query.dataset || 'wage1').trim().toLowerCase();
      if (!/^[a-z0-9_]+$/.test(dataset)) {
        return res.status(400).json({ error: 'Nombre de conjunto Wooldridge inválido.' });
      }

      const cached = wooldridgeCache.get(dataset);
      if (cached && cached.expiresAt > Date.now()) {
        return res.json(cached.payload);
      }

      const urls = [
        `https://vincentarelbundock.github.io/Rdatasets/csv/wooldridge/${dataset}.csv`,
        `https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/wooldridge/${dataset}.csv`,
      ];

      let csvText = '';
      let lastStatus = 0;
      for (const url of urls) {
        try {
          const response = await fetch(url, { signal: AbortSignal.timeout(30000) });
          if (response.ok) {
            csvText = await response.text();
            break;
          }
          lastStatus = response.status;
        } catch {
          // try next mirror
        }
      }

      if (!csvText.trim()) {
        return res
          .status(lastStatus === 404 ? 404 : 502)
          .json({ error: `No se pudo descargar el conjunto "${dataset}" de Wooldridge (HTTP ${lastStatus || 502}).` });
      }

      const lines = csvText.trim().split(/\r?\n/).filter(Boolean);
      if (lines.length < 2) {
        return res.status(502).json({ error: `El archivo Wooldridge "${dataset}" está vacío.` });
      }

      const rawHeader = parseWooldridgeCsvLine(lines[0]).map((h) => h.trim());
      const keepIndices: number[] = [];
      const columns: string[] = [];
      rawHeader.forEach((col, idx) => {
        if (idx === 0 && (col === '' || col.toLowerCase() === 'rownames')) return;
        if (!col) return;
        keepIndices.push(idx);
        columns.push(col);
      });

      const hasNumber = columns.map(() => false);
      const hasString = columns.map(() => false);
      const rows: Array<Record<string, number | string | null>> = [];

      for (let i = 1; i < lines.length; i++) {
        const fields = parseWooldridgeCsvLine(lines[i]);
        const row: Record<string, number | string | null> = {};
        for (let c = 0; c < columns.length; c++) {
          const rawVal = (fields[keepIndices[c]] ?? '').trim();
          if (rawVal === '' || rawVal === 'NA' || rawVal === 'NaN' || rawVal === '.') {
            row[columns[c]] = null;
          } else {
            const numVal = Number(rawVal);
            if (Number.isFinite(numVal)) {
              row[columns[c]] = numVal;
              hasNumber[c] = true;
            } else {
              row[columns[c]] = rawVal;
              hasString[c] = true;
            }
          }
        }
        rows.push(row);
      }

      const numericColumns = columns.filter((_, idx) => hasNumber[idx] && !hasString[idx]);
      const payload = {
        dataset,
        source: `Wooldridge oficial (Rdatasets) · n=${rows.length}, ${columns.length} cols`,
        columns,
        numericColumns,
        rows,
      };

      wooldridgeCache.set(dataset, { expiresAt: Date.now() + 24 * 60 * 60 * 1000, payload });
      return res.json(payload);
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al cargar el conjunto de Wooldridge.',
      });
    }
  });

  // Server-side Gemini AI Econometric Analyst
  app.post('/api/interpret', async (req, res) => {
    const ai = getAiClient();
    if (!ai) {
      return sendAiDisabled(res);
    }

    const { context, question, nodeLabel } = req.body ?? {};
    if (!context) {
      return res.status(400).json({ error: 'Faltan los resultados econométricos para analizar.' });
    }

    const systemInstruction = `Eres un profesor e investigador senior de econometría aplicada en español.
Analizas exclusivamente los resultados numéricos reales enviados en el JSON del contexto (nunca inventes cifras ni p-valores que no aparezcan).
Responde con rigor, claridad pedagógica y brevedad ejecutiva en formato JSON válido con las claves:
- summary: síntesis principal en 2-3 oraciones
- findings: lista de 2-4 hallazgos cuantitativos precisos
- assumptions: lista de 2-3 evaluaciones sobre supuestos (Gauss-Markov, heterocedasticidad, normalidad, estacionariedad o endogeneidad según aplique)
- risks: lista de 1-3 amenazas o limitaciones del modelo actual
- nextSteps: lista de 2-3 herramientas o especificaciones sugeridas para el grafo DAG`;

    const prompt = `Nodo seleccionado: ${String(nodeLabel || 'Modelo')}
Resultados calculados (JSON):
${JSON.stringify(context).slice(0, 12000)}

${question ? `Pregunta adicional del usuario: ${String(question).slice(0, 600)}` : 'Genera una interpretación econométrica completa y clara.'}`;

    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction: systemInstruction,
        input: prompt,
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              summary: { type: 'string' },
              findings: { type: 'array', items: { type: 'string' } },
              assumptions: { type: 'array', items: { type: 'string' } },
              risks: { type: 'array', items: { type: 'string' } },
              nextSteps: { type: 'array', items: { type: 'string' } },
            },
            required: ['summary', 'findings', 'assumptions', 'risks', 'nextSteps'],
          },
        },
      });
      const text = interaction.output_text?.trim();
      if (!text) {
        return res.status(502).json({ error: 'El modelo IA no devolvió texto.' });
      }
      const parsed = JSON.parse(text);
      return res.json({ ...parsed, engine: 'gemini', model: 'gemini-helium' });
    } catch (err) {
      return handleAiError(res, err, 'No se pudo completar el análisis IA');
    }
  });

  // Live FRED CSV proxy (Reserva Federal de St. Louis, no API key required)
  app.get('/api/fred', async (req, res) => {
    try {
      const series = String(req.query.series || 'DGS10').replace(/[^A-Za-z0-9_]/g, '').toUpperCase();
      const frequency = String(req.query.frequency || 'annual');
      const start = Math.max(1940, Math.min(2026, Number(req.query.start || 2000)));
      const end = Math.max(start, Math.min(2026, Number(req.query.end || 2025)));
      if (!series) return res.status(400).json({ error: 'Serie FRED inválida.' });

      const url = `https://fred.stlouisfed.org/graph/fredgraph.csv?id=${encodeURIComponent(series)}`;
      const response = await fetch(url, { signal: AbortSignal.timeout(12000) });
      if (!response.ok) {
        return res.status(502).json({ error: `FRED respondió HTTP ${response.status} para ${series}.` });
      }
      const csv = await response.text();
      const lines = csv.split(/\r?\n/).slice(1);
      const parsed: { date: string; year: number; ym: string; value: number }[] = [];
      for (const line of lines) {
        if (!line) continue;
        const comma = line.indexOf(',');
        if (comma <= 0) continue;
        const date = line.slice(0, comma).trim();
        const rawVal = line.slice(comma + 1).trim();
        if (!rawVal || rawVal === '.') continue;
        const value = Number(rawVal);
        const year = Number(date.slice(0, 4));
        if (!Number.isFinite(value) || !Number.isFinite(year)) continue;
        if (year < start || year > end) continue;
        parsed.push({ date, year, ym: date.slice(0, 7), value });
      }

      if (parsed.length === 0) {
        return res.status(404).json({ error: `No hay observaciones válidas para ${series} entre ${start} y ${end}.` });
      }

      let rows: { periodo: number; fecha?: string; valor: number }[] = [];
      let frequencyLabel = 'Anual';
      if (frequency === 'monthly') {
        frequencyLabel = 'Mensual';
        const buckets = new Map<string, { sum: number; count: number; ymNum: number }>();
        for (const r of parsed) {
          const [y, m] = r.ym.split('-').map(Number);
          const ymNum = Number((y + (m - 1) / 12).toFixed(4));
          const b = buckets.get(r.ym) ?? { sum: 0, count: 0, ymNum };
          b.sum += r.value;
          b.count += 1;
          buckets.set(r.ym, b);
        }
        rows = Array.from(buckets.values())
          .sort((a, b) => a.ymNum - b.ymNum)
          .slice(-240)
          .map((b) => ({ periodo: b.ymNum, valor: Number((b.sum / b.count).toFixed(4)) }));
      } else if (frequency === 'raw') {
        frequencyLabel = 'Original';
        rows = parsed.slice(-250).map((r, idx) => ({ periodo: idx + 1, fecha: r.date, valor: Number(r.value.toFixed(4)) }));
      } else {
        const buckets = new Map<number, { sum: number; count: number }>();
        for (const r of parsed) {
          const b = buckets.get(r.year) ?? { sum: 0, count: 0 };
          b.sum += r.value;
          b.count += 1;
          buckets.set(r.year, b);
        }
        rows = Array.from(buckets.entries())
          .sort((a, b) => a[0] - b[0])
          .map(([year, b]) => ({ periodo: year, valor: Number((b.sum / b.count).toFixed(4)) }));
      }

      return res.json({ series, frequency, frequencyLabel, rows });
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al consultar la serie FRED.',
      });
    }
  });

  // Cached live Yahoo Finance proxy (no API key required)
  const yfCache = new Map<string, { at: number; payload: unknown }>();
  const YF_CACHE_TTL = 15 * 60 * 1000;
  const YF_SESSION_TTL = 30 * 60 * 1000;
  const YF_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    Accept: 'application/json,text/plain,*/*',
    'Accept-Language': 'en-US,en;q=0.9',
  };

  interface YfSession {
    cookie: string;
    crumb: string;
    at: number;
  }
  let yfSession: YfSession | null = null;
  let yfSessionPromise: Promise<YfSession | null> | null = null;

  async function fetchYahooSession(): Promise<YfSession | null> {
    try {
      // fc.yahoo.com typically responds 404 while issuing valid session cookies (A3/A1)
      const fcRes = await fetch('https://fc.yahoo.com', {
        headers: YF_HEADERS,
        redirect: 'manual',
        signal: AbortSignal.timeout(8000),
      }).catch(() => null);
      if (!fcRes) return null;

      const setCookies: string[] =
        typeof fcRes.headers.getSetCookie === 'function'
          ? fcRes.headers.getSetCookie()
          : (fcRes.headers.get('set-cookie') ? [fcRes.headers.get('set-cookie')!] : []);

      const cookiePairs = setCookies
        .map((c) => c.split(';')[0]?.trim())
        .filter((c): c is string => Boolean(c && c.includes('=')));
      if (cookiePairs.length === 0) return null;

      const cookie = cookiePairs.join('; ');
      const crumbRes = await fetch('https://query1.finance.yahoo.com/v1/test/getcrumb', {
        headers: { ...YF_HEADERS, Cookie: cookie },
        signal: AbortSignal.timeout(8000),
      }).catch(() => null);
      if (!crumbRes || !crumbRes.ok) return null;
      const crumb = (await crumbRes.text()).trim();
      if (!crumb || crumb.length > 64 || crumb.includes('<')) return null;

      const session: YfSession = { cookie, crumb, at: Date.now() };
      yfSession = session;
      return session;
    } catch {
      return null;
    }
  }

  async function getYahooSession(forceRefresh = false): Promise<YfSession | null> {
    if (!forceRefresh && yfSession && Date.now() - yfSession.at < YF_SESSION_TTL) {
      return yfSession;
    }
    if (!yfSessionPromise) {
      yfSessionPromise = fetchYahooSession().finally(() => {
        yfSessionPromise = null;
      });
    }
    return yfSessionPromise;
  }

  async function yfFetchWithSession(
    hosts: string[],
    buildPath: (crumb: string) => string,
    timeoutMs: number
  ): Promise<{ response: Response | null; lastStatus: number }> {
    let lastStatus = 0;
    for (let attempt = 0; attempt < 2; attempt++) {
      const session = await getYahooSession(attempt > 0);
      const crumbParam = session ? encodeURIComponent(session.crumb) : '';
      const headers: Record<string, string> = session
        ? { ...YF_HEADERS, Cookie: session.cookie }
        : { ...YF_HEADERS };

      let sawAuthOrRate = false;
      for (const host of hosts) {
        const url = `https://${host}${buildPath(crumbParam)}`;
        const response = await fetch(url, { headers, signal: AbortSignal.timeout(timeoutMs) }).catch(() => null);
        if (!response) continue;
        lastStatus = response.status;
        if (response.ok) return { response, lastStatus };
        if (response.status === 401 || response.status === 403 || response.status === 429) {
          sawAuthOrRate = true;
        }
      }
      if (!sawAuthOrRate) break;
    }
    return { response: null, lastStatus };
  }

  const YF_TO_FRED_MAP: Record<string, { fredId: string; name: string; currency: string }> = {
    '^GSPC': { fredId: 'SP500', name: 'S&P 500 (FRED respaldo)', currency: 'USD' },
    '^IXIC': { fredId: 'NASDAQCOM', name: 'NASDAQ Composite (FRED respaldo)', currency: 'USD' },
    '^DJI': { fredId: 'DJIA', name: 'Dow Jones Industrial Average (FRED respaldo)', currency: 'USD' },
    '^VIX': { fredId: 'VIXCLS', name: 'CBOE Volatility Index VIX (FRED respaldo)', currency: 'PTS' },
    '^TNX': { fredId: 'DGS10', name: 'Tasa del Tesoro EE. UU. 10A (FRED respaldo)', currency: '%' },
    'MXN=X': { fredId: 'DEXMXUS', name: 'USD / MXN Tipo de cambio (FRED respaldo)', currency: 'MXN' },
    'EURUSD=X': { fredId: 'DEXUSEU', name: 'EUR / USD Tipo de cambio (FRED respaldo)', currency: 'USD' },
    'CL=F': { fredId: 'DCOILWTICO', name: 'Petróleo WTI (FRED respaldo)', currency: 'USD' },
    'BZ=F': { fredId: 'DCOILBRENTEU', name: 'Petróleo Brent (FRED respaldo)', currency: 'USD' },
  };

  async function fetchFredFallbackForTicker(
    ticker: string,
    startIso: string,
    endIso: string,
    interval: '1d' | '1wk' | '1mo'
  ) {
    const mapped = YF_TO_FRED_MAP[ticker];
    if (!mapped) return null;
    const url = `https://fred.stlouisfed.org/graph/fredgraph.csv?id=${encodeURIComponent(mapped.fredId)}`;
    const r = await fetch(url, { signal: AbortSignal.timeout(12000) });
    if (!r.ok) return null;
    const csv = await r.text();
    const lines = csv.split(/\r?\n/).slice(1);
    const filtered: { fecha: string; valor: number }[] = [];
    for (const line of lines) {
      if (!line) continue;
      const comma = line.indexOf(',');
      if (comma <= 0) continue;
      const fecha = line.slice(0, comma).trim();
      const rawVal = line.slice(comma + 1).trim();
      if (!rawVal || rawVal === '.') continue;
      if (fecha < startIso || fecha > endIso) continue;
      const valor = Number(rawVal);
      if (!Number.isFinite(valor)) continue;
      filtered.push({ fecha, valor });
    }
    if (filtered.length === 0) return null;

    let rows: { periodo: number; fecha: string; valor: number }[] = [];
    if (interval === '1d') {
      rows = filtered.map((d, idx) => ({ periodo: idx + 1, fecha: d.fecha, valor: d.valor }));
    } else if (interval === '1mo') {
      const buckets = new Map<string, { fecha: string; valor: number }>();
      for (const d of filtered) {
        buckets.set(d.fecha.slice(0, 7), d);
      }
      rows = Array.from(buckets.values()).map((d, idx) => ({ periodo: idx + 1, fecha: d.fecha, valor: d.valor }));
    } else {
      const buckets = new Map<string, { fecha: string; valor: number }>();
      for (const d of filtered) {
        const dt = new Date(`${d.fecha}T00:00:00Z`);
        const day = dt.getUTCDay() || 7;
        dt.setUTCDate(dt.getUTCDate() - day + 1);
        const weekKey = dt.toISOString().slice(0, 10);
        buckets.set(weekKey, d);
      }
      rows = Array.from(buckets.values()).map((d, idx) => ({ periodo: idx + 1, fecha: d.fecha, valor: d.valor }));
    }

    return {
      ticker,
      displayName: mapped.name,
      currency: mapped.currency,
      interval,
      field: 'close',
      source: `FRED:${mapped.fredId}`,
      rows,
    };
  }

  app.get('/api/yfinance/search', async (req, res) => {
    try {
      const q = String(req.query.q || '').trim().slice(0, 60);
      if (!q) return res.json({ items: [] });

      const cacheKey = `search:${q.toLowerCase()}`;
      const cached = yfCache.get(cacheKey);
      if (cached && Date.now() - cached.at < YF_CACHE_TTL) {
        return res.json(cached.payload);
      }

      const { response, lastStatus } = await yfFetchWithSession(
        ['query2.finance.yahoo.com', 'query1.finance.yahoo.com'],
        (crumb) =>
          `/v1/finance/search?q=${encodeURIComponent(q)}&quotesCount=15&newsCount=0&enableFuzzyQuery=false${crumb ? `&crumb=${crumb}` : ''}`,
        8000
      );

      if (response) {
        const data = await response.json().catch(() => ({}));
        const rawQuotes = Array.isArray(data?.quotes) ? data.quotes : [];
        const items = rawQuotes
          .filter((item: { symbol?: string }) => typeof item?.symbol === 'string' && item.symbol.trim())
          .map((item: {
            symbol: string;
            shortname?: string;
            longname?: string;
            quoteType?: string;
            exchDisp?: string;
            exchange?: string;
          }) => ({
            ticker: String(item.symbol).trim().toUpperCase(),
            name: String(item.longname || item.shortname || item.symbol).trim(),
            group: String(item.quoteType || 'Activo').trim(),
            exchange: String(item.exchDisp || item.exchange || '').trim(),
          }));
        const payload = { items };
        yfCache.set(cacheKey, { at: Date.now(), payload });
        return res.json(payload);
      }

      if (lastStatus === 429) {
        return res.json({
          items: [],
          warning: 'Búsqueda en vivo limitada temporalmente por Yahoo Finance (HTTP 429). Usa el catálogo local o escribe el ticker manualmente.',
        });
      }
      return res.status(502).json({
        error: lastStatus ? `Yahoo Finance respondió HTTP ${lastStatus} al buscar.` : 'No se pudo conectar con Yahoo Finance.',
      });
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al buscar tickers en Yahoo Finance.',
      });
    }
  });

  app.get('/api/yfinance', async (req, res) => {
    try {
      const ticker = String(req.query.ticker || '^GSPC')
        .replace(/[^A-Za-z0-9.^=_-]/g, '')
        .toUpperCase()
        .slice(0, 24);
      if (!ticker) return res.status(400).json({ error: 'Ticker inválido.' });

      const rawInterval = String(req.query.interval || '1d');
      const interval = rawInterval === '1wk' || rawInterval === '1mo' ? rawInterval : '1d';

      const rawField = String(req.query.field || 'adjclose').toLowerCase();
      const allowedFields = new Set(['adjclose', 'close', 'open', 'high', 'low', 'volume']);
      const field = allowedFields.has(rawField) ? rawField : 'adjclose';

      const parseDateSec = (raw: unknown, fallbackISO: string): { sec: number; iso: string } => {
        const s = typeof raw === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(raw.trim()) ? raw.trim() : fallbackISO;
        const ms = Date.parse(`${s}T00:00:00Z`);
        if (!Number.isFinite(ms)) return { sec: Math.floor(Date.parse(`${fallbackISO}T00:00:00Z`) / 1000), iso: fallbackISO };
        return { sec: Math.floor(ms / 1000), iso: s };
      };

      const todayIso = new Date().toISOString().slice(0, 10);
      const startParsed = parseDateSec(req.query.start, '2020-01-01');
      const endParsed = parseDateSec(req.query.end, todayIso);
      const startIso = startParsed.iso <= endParsed.iso ? startParsed.iso : endParsed.iso;
      const endIso = startParsed.iso <= endParsed.iso ? endParsed.iso : startParsed.iso;
      const period1 = Math.min(startParsed.sec, endParsed.sec);
      const period2 = Math.max(startParsed.sec, endParsed.sec) + 86400; // inclusive end date

      const cacheKey = `chart:${ticker}:${period1}:${period2}:${interval}:${field}`;
      const cached = yfCache.get(cacheKey);
      if (cached && Date.now() - cached.at < YF_CACHE_TTL) {
        return res.json(cached.payload);
      }

      const { response, lastStatus } = await yfFetchWithSession(
        ['query1.finance.yahoo.com', 'query2.finance.yahoo.com'],
        (crumb) =>
          `/v8/finance/chart/${encodeURIComponent(ticker)}?period1=${period1}&period2=${period2}&interval=${interval}&events=div,splits${crumb ? `&crumb=${crumb}` : ''}`,
        12000
      );

      if (response) {
        const data = await response.json().catch(() => null);
        const result = data?.chart?.result?.[0];
        if (!result || !Array.isArray(result.timestamp) || result.timestamp.length === 0) {
          const msg = data?.chart?.error?.description || `Sin datos históricos para ${ticker}.`;
          return res.status(404).json({ error: msg });
        }

        const quote = result.indicators?.quote?.[0] ?? {};
        const adj = result.indicators?.adjclose?.[0]?.adjclose ?? [];
        const seriesArr: (number | null)[] =
          field === 'adjclose'
            ? (Array.isArray(adj) && adj.length > 0 ? adj : quote.close ?? [])
            : (quote[field] ?? []);

        const meta = result.meta ?? {};
        const displayName = String(meta.longName || meta.shortName || meta.symbol || ticker).trim();
        const currency = String(meta.currency || '').trim();

        const byDate = new Map<string, number | null>();
        (result.timestamp as number[]).forEach((ts, idx) => {
          if (!Number.isFinite(ts)) return;
          const fecha = new Date(ts * 1000).toISOString().slice(0, 10);
          const rawVal = seriesArr[idx];
          const val = rawVal === null || rawVal === undefined || !Number.isFinite(Number(rawVal)) ? null : Number(rawVal);
          if (val !== null) byDate.set(fecha, val);
        });

        const rows = Array.from(byDate.entries())
          .sort((a, b) => a[0].localeCompare(b[0]))
          .map(([fecha, valor], idx) => ({ periodo: idx + 1, fecha, valor }));

        if (rows.length === 0) {
          return res.status(404).json({ error: `No hubo cotizaciones válidas para ${ticker} en ese rango.` });
        }

        const payload = { ticker, displayName, currency, interval, field, rows };
        yfCache.set(cacheKey, { at: Date.now(), payload });
        return res.json(payload);
      }

      const fredFallback = await fetchFredFallbackForTicker(ticker, startIso, endIso, interval).catch(() => null);
      if (fredFallback) {
        yfCache.set(cacheKey, { at: Date.now(), payload: fredFallback });
        return res.json(fredFallback);
      }

      if (lastStatus === 429) {
        return res.status(429).json({
          error: `Yahoo Finance limitó temporalmente las peticiones desde este servidor (HTTP 429) para ${ticker}. Prueba con un índice/divisa de referencia (^GSPC, ^IXIC, ^DJI, ^VIX, ^TNX, MXN=X, EURUSD=X, CL=F) o intenta más tarde.`,
        });
      }
      return res.status(502).json({
        error: lastStatus ? `Yahoo Finance respondió HTTP ${lastStatus} para ${ticker}.` : `No se pudo conectar con Yahoo Finance para ${ticker}.`,
      });
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al consultar Yahoo Finance.',
      });
    }
  });

  app.get('/api/yfinance/multi', async (req, res) => {
    try {
      const rawTickers = String(req.query.tickers || 'AAPL,MSFT,NVDA,GOOGL,SPY');
      const tickers = Array.from(
        new Set(
          rawTickers
            .split(/[,;\s]+/)
            .map((t) => t.replace(/[^A-Za-z0-9.^=_-]/g, '').toUpperCase().slice(0, 24))
            .filter(Boolean)
        )
      ).slice(0, 15);
      if (tickers.length === 0) return res.status(400).json({ error: 'Tickers inválidos.' });

      const rawInterval = String(req.query.interval || '1d');
      const interval = rawInterval === '1wk' || rawInterval === '1mo' ? rawInterval : '1d';

      const parseDateSec = (raw: unknown, fallbackISO: string): { sec: number; iso: string } => {
        const s = typeof raw === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(raw.trim()) ? raw.trim() : fallbackISO;
        const ms = Date.parse(`${s}T00:00:00Z`);
        if (!Number.isFinite(ms)) return { sec: Math.floor(Date.parse(`${fallbackISO}T00:00:00Z`) / 1000), iso: fallbackISO };
        return { sec: Math.floor(ms / 1000), iso: s };
      };

      const todayIso = new Date().toISOString().slice(0, 10);
      const twoYearsAgo = new Date(Date.now() - 2 * 365 * 86400 * 1000).toISOString().slice(0, 10);
      const startParsed = parseDateSec(req.query.start, twoYearsAgo);
      const endParsed = parseDateSec(req.query.end, todayIso);
      const period1 = Math.min(startParsed.sec, endParsed.sec);
      const period2 = Math.max(startParsed.sec, endParsed.sec) + 86400;

      const cacheKey = `multi:${tickers.join(',')}:${period1}:${period2}:${interval}`;
      const cached = yfCache.get(cacheKey);
      if (cached && Date.now() - cached.at < YF_CACHE_TTL) {
        return res.json(cached.payload);
      }

      const byTicker: Record<string, { fecha: string; Open: number; High: number; Low: number; Close: number; Volume: number }[]> = {};
      const errors: Record<string, string> = {};

      await Promise.all(
        tickers.map(async (ticker) => {
          try {
            const { response, lastStatus } = await yfFetchWithSession(
              ['query1.finance.yahoo.com', 'query2.finance.yahoo.com'],
              (crumb) =>
                `/v8/finance/chart/${encodeURIComponent(ticker)}?period1=${period1}&period2=${period2}&interval=${interval}&events=div,splits${crumb ? `&crumb=${crumb}` : ''}`,
              10000
            );
            if (!response) {
              errors[ticker] = `HTTP ${lastStatus || 0}`;
              return;
            }
            const data = await response.json().catch(() => null);
            const result = data?.chart?.result?.[0];
            if (!result || !Array.isArray(result.timestamp) || result.timestamp.length === 0) {
              errors[ticker] = 'Sin datos';
              return;
            }
            const quote = result.indicators?.quote?.[0] ?? {};
            const opens: (number | null)[] = quote.open ?? [];
            const highs: (number | null)[] = quote.high ?? [];
            const lows: (number | null)[] = quote.low ?? [];
            const closes: (number | null)[] = quote.close ?? [];
            const volumes: (number | null)[] = quote.volume ?? [];
            const map = new Map<string, { fecha: string; Open: number; High: number; Low: number; Close: number; Volume: number }>();
            (result.timestamp as number[]).forEach((ts, idx) => {
              if (!Number.isFinite(ts)) return;
              const c = Number(closes[idx]);
              if (!Number.isFinite(c) || c <= 0) return;
              const o = Number.isFinite(Number(opens[idx])) ? Number(opens[idx]) : c;
              const h = Number.isFinite(Number(highs[idx])) ? Math.max(Number(highs[idx]), o, c) : Math.max(o, c);
              const l = Number.isFinite(Number(lows[idx])) ? Math.min(Number(lows[idx]), o, c) : Math.min(o, c);
              const v = Number.isFinite(Number(volumes[idx])) && Number(volumes[idx]) >= 0 ? Number(volumes[idx]) : 0;
              const fecha = new Date(ts * 1000).toISOString().slice(0, 10);
              map.set(fecha, { fecha, Open: o, High: h, Low: l, Close: c, Volume: v });
            });
            const bars = Array.from(map.values()).sort((a, b) => a.fecha.localeCompare(b.fecha));
            if (bars.length > 0) byTicker[ticker] = bars;
            else errors[ticker] = 'Vacío';
          } catch (e) {
            errors[ticker] = e instanceof Error ? e.message : 'Error';
          }
        })
      );

      const payload = { tickers, interval, byTicker, errors };
      if (Object.keys(byTicker).length > 0) {
        yfCache.set(cacheKey, { at: Date.now(), payload });
      }
      return res.json(payload);
    } catch (err) {
      return res.status(500).json({ error: err instanceof Error ? err.message : 'Error en multi-ticker Yahoo Finance' });
    }
  });

  app.get('/api/yfinance/ohlcv', async (req, res) => {
    try {
      const ticker = String(req.query.ticker || 'SPY')
        .replace(/[^A-Za-z0-9.^=_-]/g, '')
        .toUpperCase()
        .slice(0, 24);
      if (!ticker) return res.status(400).json({ error: 'Ticker inválido.' });

      const rawInterval = String(req.query.interval || '1d');
      const interval = rawInterval === '1wk' || rawInterval === '1mo' ? rawInterval : '1d';

      const parseDateSec = (raw: unknown, fallbackISO: string): { sec: number; iso: string } => {
        const s = typeof raw === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(raw.trim()) ? raw.trim() : fallbackISO;
        const ms = Date.parse(`${s}T00:00:00Z`);
        if (!Number.isFinite(ms)) return { sec: Math.floor(Date.parse(`${fallbackISO}T00:00:00Z`) / 1000), iso: fallbackISO };
        return { sec: Math.floor(ms / 1000), iso: s };
      };

      const todayIso = new Date().toISOString().slice(0, 10);
      const threeYearsAgo = new Date(Date.now() - 3 * 365 * 86400 * 1000).toISOString().slice(0, 10);
      const startParsed = parseDateSec(req.query.start, threeYearsAgo);
      const endParsed = parseDateSec(req.query.end, todayIso);
      const period1 = Math.min(startParsed.sec, endParsed.sec);
      const period2 = Math.max(startParsed.sec, endParsed.sec) + 86400;

      const cacheKey = `ohlcv:${ticker}:${period1}:${period2}:${interval}`;
      const cached = yfCache.get(cacheKey);
      if (cached && Date.now() - cached.at < YF_CACHE_TTL) {
        return res.json(cached.payload);
      }

      const { response, lastStatus } = await yfFetchWithSession(
        ['query1.finance.yahoo.com', 'query2.finance.yahoo.com'],
        (crumb) =>
          `/v8/finance/chart/${encodeURIComponent(ticker)}?period1=${period1}&period2=${period2}&interval=${interval}&events=div,splits${crumb ? `&crumb=${crumb}` : ''}`,
        12000
      );

      if (!response) {
        return res.status(lastStatus === 429 ? 429 : 502).json({
          error: lastStatus
            ? `Yahoo Finance respondió HTTP ${lastStatus} para OHLCV de ${ticker}.`
            : `No se pudo conectar con Yahoo Finance para OHLCV de ${ticker}.`,
        });
      }

      const data = await response.json().catch(() => null);
      const result = data?.chart?.result?.[0];
      if (!result || !Array.isArray(result.timestamp) || result.timestamp.length === 0) {
        return res.status(404).json({ error: `Sin datos OHLCV para ${ticker}.` });
      }

      const quote = result.indicators?.quote?.[0] ?? {};
      const opens: (number | null)[] = quote.open ?? [];
      const highs: (number | null)[] = quote.high ?? [];
      const lows: (number | null)[] = quote.low ?? [];
      const closes: (number | null)[] = quote.close ?? [];
      const volumes: (number | null)[] = quote.volume ?? [];

      const byDate = new Map<string, { Open: number; High: number; Low: number; Close: number; Volume: number }>();
      (result.timestamp as number[]).forEach((ts, idx) => {
        if (!Number.isFinite(ts)) return;
        const c = Number(closes[idx]);
        if (!Number.isFinite(c) || c <= 0) return;
        const o = Number.isFinite(Number(opens[idx])) ? Number(opens[idx]) : c;
        const h = Number.isFinite(Number(highs[idx])) ? Math.max(Number(highs[idx]), o, c) : Math.max(o, c);
        const l = Number.isFinite(Number(lows[idx])) ? Math.min(Number(lows[idx]), o, c) : Math.min(o, c);
        const v = Number.isFinite(Number(volumes[idx])) && Number(volumes[idx]) >= 0 ? Number(volumes[idx]) : 0;
        const fecha = new Date(ts * 1000).toISOString().slice(0, 10);
        byDate.set(fecha, {
          Open: Number(o.toFixed(4)),
          High: Number(h.toFixed(4)),
          Low: Number(l.toFixed(4)),
          Close: Number(c.toFixed(4)),
          Volume: Math.round(v),
        });
      });

      const rows = Array.from(byDate.entries())
        .sort((a, b) => a[0].localeCompare(b[0]))
        .map(([fecha, bar], idx) => ({ periodo: idx + 1, fecha, ...bar }));

      if (rows.length === 0) {
        return res.status(404).json({ error: `Sin velas OHLCV válidas para ${ticker}.` });
      }

      const meta = result.meta ?? {};
      const payload = {
        ticker,
        displayName: String(meta.longName || meta.shortName || meta.symbol || ticker).trim(),
        currency: String(meta.currency || '').trim(),
        interval,
        rows,
      };
      yfCache.set(cacheKey, { at: Date.now(), payload });
      return res.json(payload);
    } catch (err) {
      return res.status(502).json({
        error: err instanceof Error ? err.message : 'Error al consultar OHLCV en Yahoo Finance.',
      });
    }
  });

  // Server-side Cerebro Tutor (Q&A grounded strictly in catalog/glossary cards)
  app.post('/api/brain/ask', async (req, res) => {
    const ai = getAiClient();
    if (!ai) {
      return sendAiDisabled(res);
    }
    const { question, cards } = req.body ?? {};
    if (!question || !Array.isArray(cards)) {
      return res.status(400).json({ error: 'Falta la pregunta o las fichas de referencia.' });
    }

    const systemInstruction = `Eres el Cerebro Tutor de QL-EconometricsIA, un laboratorio educativo de econometría visual por nodos.
Responde en español, claro y breve (máximo 160 palabras), usando EXCLUSIVAMENTE la información de las FICHAS proporcionadas.
No inventes herramientas, cifras ni parámetros. Usa **negritas** con moderación para términos clave.
Devuelve JSON válido con las claves:
- answer: texto en español claro
- followUp: lista de 2-3 preguntas cortas sugeridas`;

    const prompt = `Pregunta del usuario: ${String(question).slice(0, 600)}

FICHAS RECUPERADAS:
${JSON.stringify(cards.slice(0, 6)).slice(0, 8000)}`;

    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction: systemInstruction,
        input: prompt,
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              answer: { type: 'string' },
              followUp: { type: 'array', items: { type: 'string' } },
            },
            required: ['answer'],
          },
        },
      });
      const text = interaction.output_text?.trim();
      if (!text) return res.status(502).json({ error: 'Respuesta vacía del modelo IA.' });
      const parsed = JSON.parse(text);
      return res.json({ answer: parsed.answer, followUp: parsed.followUp ?? [], model: 'gemini-helium' });
    } catch (err) {
      return handleAiError(res, err, 'Error al consultar al Cerebro Tutor IA');
    }
  });

  // Server-side Cerebro Constructor (builds a DAG blueprint from a Spanish prompt)
  app.post('/api/brain/plan', async (req, res) => {
    const ai = getAiClient();
    if (!ai) {
      return sendAiDisabled(res);
    }
    const { prompt: userPrompt, tools } = req.body ?? {};
    if (!userPrompt || !Array.isArray(tools)) {
      return res.status(400).json({ error: 'Falta el enunciado o la lista de herramientas.' });
    }

    const systemInstruction = `Eres el Cerebro Constructor de QL-EconometricsIA, un agente arquitecto cuantitativo.
Diseñas flujos DAG ejecutables de econometría, finanzas cuantitativas, portafolio, análisis técnico, series de tiempo, ML, DL, RL, QL y teoría de juegos usando ÚNICAMENTE claves "tool" de HERRAMIENTAS DISPONIBLES.
Fuentes de datos válidas: simulate, synthetic, random_gen, wooldridge, worldbank, fred, yfinance, ohlcv, multi_ticker, csv (y game_theory o nn_input no requieren fuente de entrada).
Respeta exactamente los tipos de puerto:
- Dataset -> TA (simple_return, log_return, cumulative_return, cumulative_log_return, sma, ema, ma_crossover, rsi, macd, bollinger_bands, vwap, volume_indicators, candlestick_patterns) -> Dataset
- Dataset -> split -> train/test (Dataset)
- Dataset -> Modelos (ols, multiple_ols, matrix_ols, robust, logit, iv2sls) -> FittedModel -> diagnostics / residual_normality / wald_test / predict / evaluate / compare_models / report
- Dataset -> Series/Volatilidad (stat_tests, unit_root, acf, arima, sarimax_model, garch_model, var_coint) -> Result
- MultiTicker -> portfolio_opt (Portfolio) -> risk_metrics; MultiTicker -> risk_metrics / monte_carlo
- Dataset -> ml_input (MLPipeline) -> ml_classical / ql_model / rl_agent / ml_hidden -> ml_output -> ml_optimizer -> ml_evaluator
- nn_input (Network) -> nn_layer -> nn_output -> nn_train (Network + Dataset) -> FittedModel -> evaluate -> report
- Dataset (con retornos y estado) -> rl_agent (q_learning / sarsa) -> report
Usa parámetros realistas acordes al enunciado (tickers reales, fechas, rangos, series FRED como DGS10/UNRATE, países Banco Mundial como MEX/COL/ESP, cuantiles q_low/q_mid/q_high, semillas reproducibles).
Responde SOLO JSON válido con: title, notes (1-3 aclaraciones breves), nodes ([{id, tool, label, purpose, parametersJson}]), edges ([{source, target}]). Donde parametersJson es un string JSON con los parámetros (ej. "{\\"ticker\\":\\"NVDA\\"}").`;

    const input = `Enunciado del usuario: ${String(userPrompt).slice(0, 800)}

HERRAMIENTAS DISPONIBLES:
${JSON.stringify(tools).slice(0, 10000)}`;

    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction: systemInstruction,
        input,
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              title: { type: 'string' },
              notes: { type: 'array', items: { type: 'string' } },
              nodes: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    id: { type: 'string' },
                    tool: { type: 'string' },
                    label: { type: 'string' },
                    purpose: { type: 'string' },
                    parametersJson: { type: 'string' },
                  },
                  required: ['id', 'tool', 'label'],
                },
              },
              edges: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    source: { type: 'string' },
                    target: { type: 'string' },
                  },
                  required: ['source', 'target'],
                },
              },
            },
            required: ['title', 'nodes', 'edges'],
          },
        },
      });
      const text = interaction.output_text?.trim();
      if (!text) return res.status(502).json({ error: 'Respuesta vacía del constructor IA.' });
      const parsed = JSON.parse(text);
      const normalizedNodes = Array.isArray(parsed.nodes)
        ? parsed.nodes.map((n: { parametersJson?: string; [k: string]: unknown }) => {
            let parameters: Record<string, unknown> = {};
            if (typeof n.parametersJson === 'string') {
              try {
                parameters = JSON.parse(n.parametersJson);
              } catch {
                parameters = {};
              }
            }
            const { parametersJson: _, ...rest } = n;
            void _;
            return { ...rest, parameters };
          })
        : [];
      return res.json({ ...parsed, nodes: normalizedNodes, model: 'gemini-helium' });
    } catch (err) {
      return handleAiError(res, err, 'Error al generar el blueprint con IA');
    }
  });

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  if (session) { process.stdin.resume(); process.stdin.on('end', () => process.exit(0)); }
  app.listen(PORT, '127.0.0.1', () => {
    console.log(`READY ${PORT}`);
  });
}

createServer().catch((err) => {
  console.error(err);
  process.exit(1);
});
