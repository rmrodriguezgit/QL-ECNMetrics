import { NODE_CATALOG } from './catalog';
import { getNumericValues, mean, std, studentTCrit } from './stats';
import {
  CoefficientRow,
  Dataset,
  ExecutionRun,
  NodeExecutionResult,
  Project,
  ProjectNode,
  RegressionResult,
} from './types';
import { topologicalSort } from './runner';

export type SignDirection = '+' | '-' | '±';
export type FunctionalForm = 'lin-lin' | 'log-log' | 'log-lin' | 'lin-log' | 'logit';
export type ElasticityClass = 'Elástica' | 'Unitaria' | 'Inelástica' | 'No interpretable' | 'Razón de momios (OR)';

export interface ExpectedSignInfo {
  expected: SignDirection;
  observed: '+' | '-' | '0';
  status: 'coincide' | 'opuesto' | 'exploratorio';
  rationale: string;
}

export interface ElasticityInfo {
  form: FunctionalForm;
  formLabel: string;
  formula: string;
  value: number | null;
  classification: ElasticityClass;
  explanation: string;
}

export interface CoefficientEconomicAnalysis {
  term: string;
  estimate: number;
  ciLow: number;
  ciHigh: number;
  pValue: number;
  significant: boolean;
  expectedSign: ExpectedSignInfo;
  mathInterpretation: string;
  economicInterpretation: string;
  elasticity: ElasticityInfo;
  isMpcCase: boolean;
}

export interface OutlierSummary {
  total: number;
  outliers: number;
  pct: number;
  ok: boolean;
  label: string;
}

export interface HypothesisStep {
  num: number;
  title: string;
  text: string;
}

export interface GoodnessOfFitBreakdown {
  stc: number;
  sec: number;
  src: number;
  r2: number;
  explainedPct: number;
  residualPct: number;
}

export function computeGoodnessOfFit(model: RegressionResult): GoodnessOfFitBreakdown {
  const stc = Number.isFinite(model.sst) ? Math.max(0, model.sst) : 0;
  const src = Number.isFinite(model.ssr) ? Math.max(0, model.ssr) : 0;
  const sec = Math.max(0, stc - src);
  const r2 = stc > 0 ? Math.max(0, Math.min(1, sec / stc)) : Math.max(0, Math.min(1, model.r2));
  const explainedPct = r2 * 100;
  const residualPct = Math.max(0, 100 - explainedPct);
  return { stc, sec, src, r2, explainedPct, residualPct };
}

export interface ReportStep {
  index: number; // 1-based
  node: ProjectNode;
  title: string;
  toolLabel: string;
  whatItDoes: string;
  whatToObserve: string;
  inputLabels: string[];
  question?: string;
  result?: NodeExecutionResult;
  upstreamDataset?: Dataset;
  summaryLine: string;
  formulas: string[];
  section?: string;
}

export interface GlossaryEntry {
  term: string;
  definition: string;
}

export const REPORT_GLOSSARY: GlossaryEntry[] = [
  {
    term: 'Muestra usada',
    definition: 'Filas completas que entran al cálculo, en orden temporal cuando la herramienta es de series. Cómo se lee: comprueba que el periodo y el número de observaciones coincidan con lo esperado antes de interpretar.',
  },
  {
    term: 'Matriz de síntesis',
    definition: 'Semáforo de los diagnósticos: Éxito si el supuesto se sostiene, Alerta si requiere revisión. Cómo se lee: una alerta no invalida el pronóstico puntual, pero indica qué inferencia debes reforzar (por ejemplo, bandas o errores estándar).',
  },
  {
    term: 'Cuartiles y rango intercuartílico',
    definition: 'Q1, mediana y Q3 dividen los datos ordenados en cuatro partes; RIC = Q3 − Q1. Cómo se lee: la caja contiene el 50 % central; los puntos más allá de 1.5·RIC se consideran atípicos.',
  },
  {
    term: 'Mínimos cuadrados ordinarios (MCO)',
    definition: 'Estimador que elige la recta (o plano) que minimiza la suma de residuos al cuadrado. Cómo se lee: describe asociaciones lineales en la muestra; la interpretación causal exige exogeneidad (RLM.1–RLM.4).',
  },
  {
    term: 'Errores estándar robustos (HC3)',
    definition: 'Errores estándar válidos aunque la varianza del error cambie entre observaciones. Cómo se lee: alteran la inferencia (t, p-valores e intervalos de confianza), no los coeficientes estimados.',
  },
  {
    term: 'Coeficiente',
    definition: 'Efecto estimado de un término del modelo. Cómo se lee: evalúa su signo (frente a la teoría económica), su magnitud en unidades reales y si su intervalo de confianza excluye al cero.',
  },
  {
    term: 'Signo esperado',
    definition: 'Dirección teórica anticipada (+ o −) para la relación entre cada regresor y la variable dependiente. Cómo se lee: un signo opuesto al esperado puede revelar variable omitida, endogeneidad, colinealidad o mala especificación.',
  },
  {
    term: 'Elasticidad',
    definition: 'Cambio porcentual estimado en y ante un aumento de 1 % en x (ε = (∂y/∂x)·(x/y)). Cómo se lee: |ε| > 1 indica relación elástica, |ε| ≈ 1 unitaria y |ε| < 1 inelástica; en variables centradas o con media cercana a 0 no es interpretable.',
  },
  {
    term: 'Contraste t',
    definition: 'Compara una estimación con el valor bajo H₀ en unidades de su error estándar: t = (estimación − valor H₀) / ee. Cómo se lee: se rechaza H₀ si |t| supera el valor crítico o, equivalentemente, si p < α.',
  },
  {
    term: 'Residuos',
    definition: 'Diferencia entre el valor observado y el ajustado (û = y − ŷ). Cómo se lee: deben repartirse sin patrón alrededor de cero; curvas sugieren no linealidad y abanicos sugieren heterocedasticidad.',
  },
  {
    term: 'R² y R² ajustado',
    definition: 'Proporción de la variación de la respuesta explicada por el modelo (R² = 1 − SRC/STC). Cómo se lee: mide ajuste, no validez causal; el ajustado penaliza regresores que no aportan información.',
  },
  {
    term: 'AIC, BIC y HQIC',
    definition: 'Criterios de información que equilibran verosimilitud y complejidad. Cómo se lee: menor es mejor, pero solo al comparar modelos estimados sobre la misma muestra y variable dependiente.',
  },
  {
    term: 'Residuos atípicos',
    definition: 'Observaciones con residuo estudentizado |r| > 2: el modelo las explica peor que el resto. Cómo se lee: cerca de 5 % es normal por azar; proporciones muy superiores sugieren atípicos, colas pesadas o mala forma funcional.',
  },
  {
    term: 'Hipótesis nula y alternativa',
    definition: 'H₀ es la afirmación que se pone a prueba; Hₐ es lo que se concluye si la evidencia la contradice. Cómo se lee: no rechazar H₀ no demuestra que sea cierta; solo indica evidencia insuficiente en contra.',
  },
];

function normVar(name: string): string {
  return name
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim();
}

export function isLogVar(name: string): boolean {
  const n = normVar(name);
  if (/^(log_|ln_|log\(|ln\()/.test(n)) return true;
  const knownLogs = new Set([
    'lwage',
    'lprice',
    'lrprice',
    'lsalary',
    'lsales',
    'lcrime',
    'lenroll',
    'lscrap',
    'lexpend',
    'lvol',
    'lgdp',
    'lcons',
  ]);
  return knownLogs.has(n);
}

export function fmtNum(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return '—';
  if (Math.abs(v) > 0 && Math.abs(v) < 0.0005) return v.toExponential(3);
  if (Math.abs(v) >= 10000) return v.toLocaleString('en-US', { maximumFractionDigits: 2 });
  return Number(v.toFixed(digits)).toString();
}

export function buildWorkflowFingerprint(project: Project, run: ExecutionRun | null): string {
  const raw = JSON.stringify({
    title: project.title,
    nodes: project.nodes.map((n) => [n.id, n.type, n.parameters]),
    edges: project.edges.map((e) => [e.source, e.target, e.target_port]),
    runId: run?.runId ?? 'sin-ejecucion',
  });
  let h1 = 0xdeadbeef ^ raw.length;
  let h2 = 0x41c6ce57 ^ raw.length;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  const full = `${(h2 >>> 0).toString(16).padStart(8, '0')}${(h1 >>> 0).toString(16).padStart(8, '0')}`;
  return {
    shortRun: run ? run.runId.slice(0, 7) : 'pendiente',
    fingerprint: full.slice(0, 12),
  }.fingerprint;
}

export function detectFunctionalForm(yCol: string, xCol: string, kind: RegressionResult['kind']): FunctionalForm {
  if (kind === 'logit') return 'logit';
  const yLog = isLogVar(yCol);
  const xLog = isLogVar(xCol);
  if (yLog && xLog) return 'log-log';
  if (yLog && !xLog) return 'log-lin';
  if (!yLog && xLog) return 'lin-log';
  return 'lin-lin';
}

interface SignRule {
  yMatch: RegExp;
  xMatch: RegExp;
  expected: '+' | '-';
  rationale: string;
}

const SIGN_RULES: SignRule[] = [
  {
    yMatch: /consum|gasto|con_/,
    xMatch: /ingres|renta|income|gdp|pib|sales|venta/,
    expected: '+',
    rationale: 'Función de consumo keynesiana: mayor ingreso eleva el consumo (propensión marginal positiva, 0 < PMC < 1).',
  },
  {
    yMatch: /consum|gasto|invest|invers/,
    xMatch: /tasa|interest|intr|dgs|i3|yield|bono|tbill/,
    expected: '-',
    rationale: 'Costo de oportunidad intertemporal: mayores tasas de interés encarecen el crédito y desincentivan el consumo/inversión.',
  },
  {
    yMatch: /wage|salari|sueld|earn|ingres/,
    xMatch: /educ|escol|exper|tenure|antig|iq|ci|meduc|feduc/,
    expected: '+',
    rationale: 'Teoría del capital humano (Mincer): más educación, experiencia o habilidad incrementan la productividad y el salario.',
  },
  {
    yMatch: /wage|salari|sueld/,
    xMatch: /female|mujer/,
    expected: '-',
    rationale: 'Literatura empírica laboral (brecha salarial histórica condicional a características observables).',
  },
  {
    yMatch: /price|preci|rprice|lprice/,
    xMatch: /sqrft|area|room|habit|bdrm|recam|lotsize|terren/,
    expected: '+',
    rationale: 'Modelo hedónico inmobiliario: mayor tamaño y mejores atributos aumentan la valoración de la vivienda.',
  },
  {
    yMatch: /price|preci|rprice|lprice/,
    xMatch: /nox|contam|pollut|dist|nearinc|incin/,
    expected: '-',
    rationale: 'Amenidades ambientales: mayor contaminación o proximidad a externalidades negativas reduce el valor del inmueble.',
  },
  {
    yMatch: /inf|inflac|cpi|ipc/,
    xMatch: /unem|desemp/,
    expected: '-',
    rationale: 'Curva de Phillips: menor desempleo (mayor presión en el mercado laboral) se asocia con mayor inflación.',
  },
  {
    yMatch: /pcrgdp|crec|gdp|pib/,
    xMatch: /unem|cunem|desemp/,
    expected: '-',
    rationale: 'Ley de Okun: un aumento en el desempleo se asocia con menor crecimiento del producto real.',
  },
  {
    yMatch: /unem|cunem|desemp/,
    xMatch: /pcrgdp|crec|gdp|pib/,
    expected: '-',
    rationale: 'Ley de Okun: mayor crecimiento real del PIB reduce la tasa de desempleo.',
  },
  {
    yMatch: /bwght|peso/,
    xMatch: /cigs|tabac|smok|fum/,
    expected: '-',
    rationale: 'Evidencia biomédica y económica: el consumo prenatal de tabaco reduce el peso esperado al nacer.',
  },
  {
    yMatch: /bwght|peso/,
    xMatch: /faminc|ingres|income|npvis|meduc/,
    expected: '+',
    rationale: 'Mejor nivel socioeconómico y controles prenatales favorecen la salud neonatal.',
  },
  {
    yMatch: /cigs|ecolbs|demanda|qty|cant|consum/,
    xMatch: /cigpric|ecoprc|pric|preci/,
    expected: '-',
    rationale: 'Ley de la demanda: manteniendo todo constante, un precio propio más alto reduce la cantidad demandada.',
  },
  {
    yMatch: /ecolbs/,
    xMatch: /regprc/,
    expected: '+',
    rationale: 'Efecto bien sustituto: si sube el precio de la manzana convencional, aumenta la demanda de la ecológica.',
  },
  {
    yMatch: /sleep|suen/,
    xMatch: /totwrk|trabaj|work|hour/,
    expected: '-',
    rationale: 'Restricción temporal (24 h/día): más horas destinadas al trabajo compiten directamente con el tiempo de sueño.',
  },
  {
    yMatch: /salary|lsalary/,
    xMatch: /sales|lsales|roe|mktval|ceoten|tenure/,
    expected: '+',
    rationale: 'Gobierno corporativo: firmas más grandes o rentables remuneran más a sus directivos.',
  },
  {
    yMatch: /gpa|stndfnl|math10|nota|calif/,
    xMatch: /hsgpa|prigpa|act|sat|atndrte|expend|lexpend|pc/,
    expected: '+',
    rationale: 'Desempeño académico previo, asistencia y recursos educativos mejoran la calificación esperada.',
  },
  {
    yMatch: /gpa|stndfnl|math10/,
    xMatch: /skipped|falta|lnchprg/,
    expected: '-',
    rationale: 'Inasistencias o mayor vulnerabilidad socioeconómica se asocian con menor rendimiento promedio.',
  },
  {
    yMatch: /crime|narr|delit|arrest/,
    xMatch: /pcnv|police|polic|avgsen|inc86|qemp/,
    expected: '-',
    rationale: 'Modelo económico del delito (Becker): mayor probabilidad de sanción y mejores ingresos legales disuaden la delincuencia.',
  },
  {
    yMatch: /kids|hijos|fertil/,
    xMatch: /educ|escol/,
    expected: '-',
    rationale: 'Economía demográfica: mayor escolaridad incrementa el costo de oportunidad del tiempo y se asocia con menor fecundidad.',
  },
  {
    yMatch: /scrap|desperd/,
    xMatch: /grant|hrsemp|capacit/,
    expected: '-',
    rationale: 'Programas de capacitación laboral buscan reducir fallas y tasas de desperdicio industrial.',
  },
  {
    yMatch: /inlf|particip/,
    xMatch: /educ|exper/,
    expected: '+',
    rationale: 'Mayor capital humano eleva el salario de mercado frente al salario de reserva, incentivando la participación laboral.',
  },
  {
    yMatch: /inlf|particip/,
    xMatch: /kidslt6|hijos/,
    expected: '-',
    rationale: 'Presencia de hijos pequeños incrementa el valor del tiempo en el hogar y el salario de reserva.',
  },
  {
    yMatch: /ret|rsp500|rend/,
    xMatch: /pcip|prod|ind/,
    expected: '+',
    rationale: 'Mayor expansión industrial suele reflejar expectativas de flujos corporativos más altos.',
  },
  {
    yMatch: /i3|tasa|bono|dgs/,
    xMatch: /inf|inflac|cpi/,
    expected: '+',
    rationale: 'Efecto Fisher: mayores expectativas de inflación se trasladan positivamente a las tasas de interés nominales.',
  },
  {
    yMatch: /sp500|nasdaq|dji|aapl|msft|nvda|amzn|meta|goog/,
    xMatch: /vix|volat/,
    expected: '-',
    rationale: 'Aversión al riesgo: aumentos en volatilidad implícita (VIX) suelen coincidir con caídas en renta variable.',
  },
];

export function inferExpectedSign(yCol: string, xCol: string, estimate: number): ExpectedSignInfo {
  const yn = normVar(yCol);
  const xn = normVar(xCol);
  const observed: '+' | '-' | '0' =
    Math.abs(estimate) < 1e-10 ? '0' : estimate > 0 ? '+' : '-';

  for (const rule of SIGN_RULES) {
    if (rule.yMatch.test(yn) && rule.xMatch.test(xn)) {
      const matches = observed === rule.expected;
      return {
        expected: rule.expected,
        observed,
        status: matches ? 'coincide' : 'opuesto',
        rationale: rule.rationale,
      };
    }
  }

  return {
    expected: '±',
    observed,
    status: 'exploratorio',
    rationale:
      'No existe un signo teórico universal fijo para este par de variables; el signo depende de la hipótesis económica y de la especificación del modelo.',
  };
}

export function computeElasticity(
  model: RegressionResult,
  coef: CoefficientRow,
  xMean: number | null,
  yMean: number | null
): ElasticityInfo {
  const b = coef.estimate;
  const x = coef.term;
  const y = model.yCol;
  const form = detectFunctionalForm(y, x, model.kind);

  const classify = (val: number): ElasticityClass => {
    const a = Math.abs(val);
    if (a > 1.05) return 'Elástica';
    if (a >= 0.95) return 'Unitaria';
    return 'Inelástica';
  };

  if (form === 'logit') {
    const or = Math.exp(Math.max(-20, Math.min(20, b)));
    return {
      form,
      formLabel: 'Logit (log-odds)',
      formula: 'OR = exp(βⱼ)',
      value: or,
      classification: 'Razón de momios (OR)',
      explanation: `En Logit, β = ${fmtNum(b)} equivale a una razón de momios OR = ${fmtNum(or)} (${((or - 1) * 100).toFixed(1)}% en momios por +1 unidad de ${x}). No es una elasticidad lineal constante.`,
    };
  }

  if (form === 'log-log') {
    const cls = classify(b);
    return {
      form,
      formLabel: 'Log–Log (elasticidad constante)',
      formula: `ε = ∂ln(${y}) / ∂ln(${x}) = βⱼ`,
      value: b,
      classification: cls,
      explanation: `Elasticidad constante: un aumento de 1 % en ${x} se asocia con un cambio aproximado de ${b >= 0 ? '+' : ''}${fmtNum(b, 3)} % en ${y} (${cls.toLowerCase()}).`,
    };
  }

  if (form === 'log-lin') {
    const pctPerUnit = b * 100;
    if (xMean === null || !Number.isFinite(xMean)) {
      return {
        form,
        formLabel: 'Log–Lin (semielasticidad)',
        formula: `ε(x̄) = βⱼ · x̄`,
        value: null,
        classification: 'No interpretable',
        explanation: `Semielasticidad: +1 unidad de ${x} cambia ${y} en ≈ ${pctPerUnit >= 0 ? '+' : ''}${fmtNum(pctPerUnit, 2)} %. No se pudo evaluar la elasticidad puntual por falta de x̄.`,
      };
    }
    const val = b * xMean;
    const cls = classify(val);
    return {
      form,
      formLabel: 'Log–Lin (semielasticidad)',
      formula: `ε(x̄) = βⱼ · x̄ = ${fmtNum(b)} × ${fmtNum(xMean)}`,
      value: val,
      classification: cls,
      explanation: `Por cada +1 unidad en ${x}, ${y} cambia ≈ ${pctPerUnit >= 0 ? '+' : ''}${fmtNum(pctPerUnit, 2)} %. Evaluada en la media (x̄=${fmtNum(xMean)}), la elasticidad es ε = ${fmtNum(val, 3)} (${cls.toLowerCase()}).`,
    };
  }

  if (form === 'lin-log') {
    const absPerPct = b / 100;
    if (yMean === null || !Number.isFinite(yMean) || Math.abs(yMean) < 1e-6) {
      return {
        form,
        formLabel: 'Lin–Log (semielasticidad)',
        formula: `ε(ȳ) = βⱼ / ȳ`,
        value: null,
        classification: 'No interpretable',
        explanation: `Ante +1 % en ${x}, ${y} cambia ≈ ${absPerPct >= 0 ? '+' : ''}${fmtNum(absPerPct, 4)} unidades. La elasticidad en la media no es interpretable porque ȳ ≈ 0.`,
      };
    }
    const val = b / yMean;
    const cls = classify(val);
    return {
      form,
      formLabel: 'Lin–Log (semielasticidad)',
      formula: `ε(ȳ) = βⱼ / ȳ = ${fmtNum(b)} / ${fmtNum(yMean)}`,
      value: val,
      classification: cls,
      explanation: `Ante +1 % en ${x}, ${y} cambia ≈ ${absPerPct >= 0 ? '+' : ''}${fmtNum(absPerPct, 4)} unidades. Evaluada en ȳ=${fmtNum(yMean)}, la elasticidad es ε = ${fmtNum(val, 3)} (${cls.toLowerCase()}).`,
    };
  }

  // lin-lin (nivel–nivel): elasticity evaluated at sample means (x̄, ȳ)
  if (
    xMean === null ||
    yMean === null ||
    !Number.isFinite(xMean) ||
    !Number.isFinite(yMean) ||
    Math.abs(yMean) < 1e-6
  ) {
    return {
      form,
      formLabel: 'Lin–Lin (nivel–nivel)',
      formula: `ε(x̄, ȳ) = βⱼ · (x̄ / ȳ)`,
      value: null,
      classification: 'No interpretable',
      explanation: `La elasticidad puntual en la media no es interpretable porque ȳ ≈ 0 (o la muestra no contiene medias válidas).`,
    };
  }

  const nearZeroX = Math.abs(xMean) < 0.08 * Math.max(1, Math.abs(yMean));
  const val = b * (xMean / yMean);
  if (nearZeroX && Math.abs(xMean) < 0.25) {
    return {
      form,
      formLabel: 'Lin–Lin (nivel–nivel)',
      formula: `ε(x̄, ȳ) = ${fmtNum(b)} × (${fmtNum(xMean)} / ${fmtNum(yMean)})`,
      value: val,
      classification: 'No interpretable',
      explanation: `Aunque numéricamente resulta ε = ${fmtNum(val, 3)}, ${x} tiene media cercana a cero (x̄=${fmtNum(xMean)}), típico de variables centradas o normalizadas; en ese caso la elasticidad porcentual carece de sentido económico y conviene interpretar la pendiente βⱼ = ${fmtNum(b)}.`,
    };
  }

  const cls = classify(val);
  return {
    form,
    formLabel: 'Lin–Lin (nivel–nivel)',
    formula: `ε(x̄, ȳ) = βⱼ · (x̄ / ȳ) = ${fmtNum(b)} × (${fmtNum(xMean)} / ${fmtNum(yMean)})`,
    value: val,
    classification: cls,
    explanation: `Evaluada en las medias muestrales (x̄=${fmtNum(xMean)}, ȳ=${fmtNum(yMean)}), un aumento de 1 % en ${x} se asocia con un cambio aproximado de ${val >= 0 ? '+' : ''}${fmtNum(val, 3)} % en ${y} (demanda/respuesta ${cls.toLowerCase()}).`,
  };
}

export function analyzeModelCoefficients(model: RegressionResult): CoefficientEconomicAnalysis[] {
  const yMean = model.actual.length > 0 ? mean(model.actual) : null;
  const isMultiple = model.xCols.length > 1;

  return model.coefficients.slice(1).map((coef, idx) => {
    // xMatrix rows include leading 1 (intercept) at column 0
    const xVals =
      model.xMatrix && model.xMatrix.length > 0
        ? model.xMatrix.map((row) => row[idx + 1]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
        : [];
    const xMean = xVals.length > 0 ? mean(xVals) : null;
    const expectedSign = inferExpectedSign(model.yCol, coef.term, coef.estimate);
    const elasticity = computeElasticity(model, coef, xMean, yMean);
    const significant = coef.pValue < 0.05;
    const ceteris = isMultiple ? ', manteniendo constantes los demás regresores' : '';
    const isMpcCase =
      /consum/.test(normVar(model.yCol)) &&
      /ingres|income|renta/.test(normVar(coef.term)) &&
      elasticity.form === 'lin-lin';

    let mathInterpretation = '';
    if (elasticity.form === 'log-log') {
      mathInterpretation = `∂ln(${model.yCol}) / ∂ln(${coef.term}) = ${fmtNum(coef.estimate)}${ceteris}. Elasticidad constante.`;
    } else if (elasticity.form === 'log-lin') {
      mathInterpretation = `∂ln(${model.yCol}) / ∂${coef.term} = ${fmtNum(coef.estimate)} (Δ%${model.yCol} ≈ ${(coef.estimate * 100).toFixed(2)}% por +1 unidad de ${coef.term})${ceteris}.`;
    } else if (elasticity.form === 'lin-log') {
      mathInterpretation = `∂${model.yCol} / ∂ln(${coef.term}) = ${fmtNum(coef.estimate)} (Δ${model.yCol} ≈ ${fmtNum(coef.estimate / 100)} por +1% en ${coef.term})${ceteris}.`;
    } else if (elasticity.form === 'logit') {
      mathInterpretation = `∂logit(P) / ∂${coef.term} = ${fmtNum(coef.estimate)}${ceteris}; razón de momios exp(β) = ${fmtNum(Math.exp(Math.max(-20, Math.min(20, coef.estimate))))}.`;
    } else {
      mathInterpretation = `∂ŷ(${model.yCol}) / ∂${coef.term} = ${fmtNum(coef.estimate)}${ceteris}.`;
    }

    let economicInterpretation = '';
    if (elasticity.form === 'log-log') {
      economicInterpretation = `Un aumento de 1 % en ${coef.term} se asocia, en promedio, con una variación de ${coef.estimate >= 0 ? '+' : ''}${fmtNum(coef.estimate, 3)} % en ${model.yCol}${ceteris} (IC 95 %: [${fmtNum(coef.ciLow)}, ${fmtNum(coef.ciHigh)}]).`;
    } else if (elasticity.form === 'log-lin') {
      economicInterpretation = `Cada unidad adicional de ${coef.term} se asocia con un cambio aproximado de ${coef.estimate >= 0 ? '+' : ''}${(coef.estimate * 100).toFixed(2)} % en ${model.yCol}${ceteris} (IC 95 %: [${fmtNum(coef.ciLow * 100, 2)}%, ${fmtNum(coef.ciHigh * 100, 2)}%]).`;
    } else if (elasticity.form === 'lin-log') {
      economicInterpretation = `Un aumento de 1 % en ${coef.term} se asocia con ${coef.estimate >= 0 ? '+' : ''}${fmtNum(coef.estimate / 100)} unidades de ${model.yCol}${ceteris}.`;
    } else if (elasticity.form === 'logit') {
      const or = Math.exp(Math.max(-20, Math.min(20, coef.estimate)));
      economicInterpretation = `Cada unidad adicional de ${coef.term} multiplica las probabilidades relativas (odds) del evento ${model.yCol} por ${fmtNum(or, 3)}${ceteris}.`;
    } else {
      economicInterpretation = `Cada unidad adicional de ${coef.term} se asocia, en promedio, con ${Math.abs(coef.estimate).toFixed(4)} unidades ${coef.estimate >= 0 ? 'más' : 'menos'} de ${model.yCol}${ceteris} (IC 95 %: [${fmtNum(coef.ciLow)}, ${fmtNum(coef.ciHigh)}]).`;
    }
    if (isMpcCase) {
      economicInterpretation += ` Como relaciona consumo e ingreso en niveles, β₁ aproxima la propensión marginal a consumir (PMC = ${fmtNum(coef.estimate, 3)}).`;
    }
    economicInterpretation += significant
      ? ' Asociación estadísticamente significativa al 5 % (no implica causalidad sin exogeneidad).'
      : ' No se rechaza H₀ al 5 %: la evidencia muestral no basta para afirmar un efecto distinto de cero.';

    return {
      term: coef.term,
      estimate: coef.estimate,
      ciLow: coef.ciLow,
      ciHigh: coef.ciHigh,
      pValue: coef.pValue,
      significant,
      expectedSign,
      mathInterpretation,
      economicInterpretation,
      elasticity,
      isMpcCase,
    };
  });
}

export function computeOutlierSummary(model: RegressionResult): OutlierSummary {
  const n = model.residuals.length;
  const s = model.rmse || 1;
  let outliers = 0;
  for (let i = 0; i < n; i++) {
    const h = model.leverage?.[i] ?? 0;
    const denom = s * Math.sqrt(Math.max(1e-6, 1 - h));
    const rStud = model.residuals[i] / denom;
    if (Math.abs(rStud) > 2) outliers += 1;
  }
  const pct = n > 0 ? (outliers / n) * 100 : 0;
  const ok = pct <= 8;
  return {
    total: n,
    outliers,
    pct,
    ok,
    label: ok
      ? 'Proporción compatible con el azar (cerca de 5 %).'
      : 'Proporción elevada de atípicos; revisa valores extremos, forma funcional o heterocedasticidad.',
  };
}

export function computeHypothesisSteps(model: RegressionResult, coef: CoefficientRow): HypothesisStep[] {
  const isRobust = model.covariance.toLowerCase().includes('hc');
  const df = Math.max(1, model.dfResid);
  const tCrit = isRobust && model.n >= 60 ? 1.96 : studentTCrit(0.05, df);
  const pText = coef.pValue < 0.001 ? '< 0.001' : `= ${coef.pValue.toFixed(4)}`;
  const reject = coef.pValue < 0.05;
  const seLabel = isRobust ? `ee_${model.covariance}` : 'ee';
  const rhs = model.xCols.map((x, idx) => `β${idx + 1}·${x}`).join(' + ');

  return [
    {
      num: 1,
      title: 'Modelo',
      text: `${model.yCol} = β₀ + ${rhs} + u. La pregunta es si ${coef.term} se asocia linealmente con ${model.yCol} (β ≠ 0).`,
    },
    {
      num: 2,
      title: 'Hipótesis',
      text: `H₀: β_${coef.term} = 0 (sin asociación condicional) frente a Hₐ: β_${coef.term} ≠ 0 (prueba bilateral).`,
    },
    {
      num: 3,
      title: 'Nivel de significancia',
      text: 'α = 0.05: probabilidad máxima aceptada de rechazar H₀ siendo verdadera (error tipo I).',
    },
    {
      num: 4,
      title: 'Estadístico de prueba',
      text: `t = (β̂ − 0) / ${seLabel}(β̂), con errores estándar ${model.covariance}. ${isRobust && model.n >= 60 ? 'Bajo H₀ sigue una aproximación normal estándar.' : `Bajo H₀ sigue t(${df}).`}`,
    },
    {
      num: 5,
      title: 'Regla de decisión',
      text: `Se rechaza H₀ si |t| > ${tCrit.toFixed(4)} o, equivalentemente, si p-valor < 0.05.`,
    },
    {
      num: 6,
      title: 'Cálculo',
      text: `t = ${fmtNum(coef.estimate)} / ${fmtNum(coef.stdError)} = ${coef.tStat.toFixed(4)}; |t| = ${Math.abs(coef.tStat).toFixed(4)} ${Math.abs(coef.tStat) > tCrit ? '>' : '≤'} ${tCrit.toFixed(4)}.`,
    },
    {
      num: 7,
      title: 'p-valor',
      text: `p ${pText}. IC 95 % de β_${coef.term}: [${fmtNum(coef.ciLow)}, ${fmtNum(coef.ciHigh)}] (${coef.ciLow <= 0 && coef.ciHigh >= 0 ? 'incluye al cero' : 'excluye al cero'}).`,
    },
    {
      num: 8,
      title: 'Decisión',
      text: reject ? 'Se rechaza H₀ al 5 %.' : 'No se rechaza H₀ al 5 %.',
    },
  ];
}

export function getNodeFormulas(node: ProjectNode, result?: NodeExecutionResult): string[] {
  switch (node.type) {
    case 'simulate': {
      const b0 = node.parameters.intercept ?? 12;
      const b1 = node.parameters.slope ?? 0.72;
      const s = node.parameters.noise ?? 9;
      return [`consumo = ${b0} + ${b1} × ingreso + ε,  ε ~ N(0, ${s}²)`];
    }
    case 'synthetic':
      return [`Escenario controlado: ${String(node.parameters.scenario ?? 'heterocedasticidad')} (semilla = ${node.parameters.seed ?? 7})`];
    case 'random_gen':
      return [`Distribución: ${String(node.parameters.distribution ?? 'normal')} · n = ${node.parameters.n ?? 200} · semilla = ${node.parameters.seed ?? 123}`];
    case 'describe':
      return [
        'x̄ = Σ xᵢ / n',
        's = √[Σ (xᵢ − x̄)² / (n − 1)]',
        'Q₁, mediana, Q₃: percentiles 25, 50 y 75 con interpolación lineal',
      ];
    case 'ols':
    case 'multiple_ols': {
      const m = result?.model;
      const isHC = (m?.covariance ?? String(node.parameters.covariance ?? 'HC3')).includes('HC');
      const terms = m ? m.xCols.map((x, i) => `β${i + 1}·${x}`).join(' + ') : 'β₁·xᵢ';
      const lines = [
        `yᵢ = β₀ + ${terms} + εᵢ`,
        'β̂ = (X′X)⁻¹ X′y',
        'R² = 1 − Σ ε̂ᵢ² / Σ (yᵢ − ȳ)²',
        'εⱼ = (∂y / ∂xⱼ) · (x̄ⱼ / ȳ)   (elasticidad puntual en la media en nivel–nivel; constante en log–log)',
      ];
      if (isHC) {
        lines.push('V̂(HC3) = (X′X)⁻¹ [Σ xᵢxᵢ′ ε̂ᵢ² / (1 − hᵢᵢ)²] (X′X)⁻¹');
        lines.push('IC₉₅ = β̂ⱼ ± z₀.₉₇₅ · ee_HC3(β̂ⱼ)');
      } else {
        lines.push('V̂(clásica) = s² (X′X)⁻¹,  s² = Σ ε̂ᵢ² / (n − k)');
        lines.push('IC₉₅ = β̂ⱼ ± t₀.₉₇₅,ₙ₋ₖ · ee(β̂ⱼ)');
      }
      return lines;
    }
    case 'matrix_ols': {
      const includeIntercept = String(node.parameters.include_intercept ?? 'yes') !== 'no';
      const isHC = String(node.parameters.covariance ?? 'classic') === 'HC3';
      return [
        includeIntercept ? 'Y = Xβ + u   con X = [1, x₁, …, xₚ]' : 'Y = Xβ + u   (sin intercepto)',
        'β̂ = (X′X)⁻¹ X′Y',
        'Ŷ = Xβ̂,   û = Y − Xβ̂,   SRC = û′û,   s² = û′û / (n − k)',
        isHC ? 'V̂(HC3) = (X′X)⁻¹ [Σ xᵢxᵢ′ ûᵢ² / (1 − hᵢᵢ)²] (X′X)⁻¹' : 'Var(β̂) = s² (X′X)⁻¹',
        'Ecuaciones normales: X′û = 0   y   tr(H) = tr(X(X′X)⁻¹X′) = k',
      ];
    }
    case 'robust':
      return ['min_β Σ ρ_δ(yᵢ − xᵢ′β)  (Huber IRLS)', 'Pesos wᵢ = min(1, δ / |rᵢ|)'];
    case 'iv2sls':
      return ['1ª etapa: x_endóg = π₀ + π₁·Z + Π·W + v', '2ª etapa: β̂_2SLS = (X̂′X̂)⁻¹ X̂′y'];
    case 'logit':
      return ['P(yᵢ = 1 | xᵢ) = 1 / (1 + exp(−xᵢ′β))', 'OR = exp(βⱼ)'];
    case 'normality':
    case 'residual_normality':
      return ['JB = (n / 6) · [S² + (K − 3)² / 4] ~ χ²(2)'];
    case 'correlation':
      return ['r = Σ(xᵢ − x̄)(yᵢ − ȳ) / √[Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²]'];
    case 'unit_root':
      return [
        'ADF: Δyₜ = α + γ·yₜ₋₁ + εₜ  (H₀: γ = 0, raíz unitaria)',
        'KPSS: η = Σ Sₜ² / (T² · σ̂²_LR)  (H₀: serie estacionaria)',
      ];
    case 'arima':
      return ['yₜ = c + Σ φᵢ·yₜ₋ᵢ + εₜ  (proceso autorregresivo AR(p))'];
    case 'paired_test':
      return ['t = d̄ / (s_d / √n)'];
    case 'wald_test':
      return [
        'H₀: R·β = q   (m restricciones lineales)',
        'W = (Rβ̂ − q)′ [R·Var(β̂)·R′]⁻¹ (Rβ̂ − q)  ~  χ²(m)',
        'F = W / m  ~  F(m, n − k)',
      ];
    case 'predict':
      return [
        'ŷ₀ = x₀′ · β̂',
        'IC E[Y|x₀]: ŷ₀ ± t_{α/2, n−k} · √(x₀′ · Var(β̂) · x₀)',
        'IP Y₀:      ŷ₀ ± t_{α/2, n−k} · √(s² + x₀′ · Var(β̂) · x₀)',
      ];
    case 'game_theory':
      return result?.output?.type === 'game_theory' ? result.output.data.formulas : [];
    case 'simple_return':
    case 'log_return':
    case 'cumulative_return':
    case 'cumulative_log_return':
    case 'sma':
    case 'ema':
    case 'ma_crossover':
    case 'rsi':
    case 'macd':
    case 'bollinger_bands':
    case 'vwap':
    case 'volume_indicators':
    case 'candlestick_patterns':
      return result?.output?.type === 'technical_analysis' ? result.output.data.formulas : [];
    case 'ml_input':
    case 'ml_hidden':
    case 'ml_output':
    case 'ml_optimizer':
    case 'ml_classical':
    case 'rl_agent':
    case 'ql_model':
    case 'ml_evaluator':
      return result?.output?.type === 'ml_pipeline' ? result.output.data.formulas : [];
    default:
      return [];
  }
}

export function getStepSummaryLine(node: ProjectNode, result?: NodeExecutionResult): string {
  if (!result) return 'Pendiente de ejecución.';
  if (result.status === 'failed') return `Error: ${result.error || 'fallo al ejecutar'}`;
  if (result.status === 'skipped') return 'Omitido por fallo en un nodo previo.';

  const out = result.output;
  if (!out) return 'Ejecutado correctamente.';

  switch (out.type) {
    case 'dataset_preview':
      return `${out.dataset.rows.length} observaciones · ${out.dataset.columns.length} columnas (${out.dataset.columns.slice(0, 4).join(', ')}${out.dataset.columns.length > 4 ? '...' : ''}).`;
    case 'describe': {
      const miss = out.stats.reduce((a, s) => a + s.missing, 0);
      return `${out.stats.length} variable(s) con ${out.n} filas y ${miss === 0 ? 'sin faltantes' : `${miss} faltantes`}.`;
    }
    case 'regression': {
      const m = out.data;
      const sig = m.coefficients.slice(1).filter((c) => c.pValue < 0.05).length;
      const k = m.coefficients.length - 1;
      return `${sig} de ${k} regresor(es) significativos al 5 %; R² = ${(m.r2 * 100).toFixed(1)}% (n=${m.n}).`;
    }
    case 'matrix_ols': {
      const mat = out.data;
      const m = mat.model;
      return `β̂ = (X′X)⁻¹X′Y (${mat.n}×${mat.k}); R² = ${(m.r2 * 100).toFixed(1)}%, max|X′û| = ${mat.orthogonalityMax.toExponential(1)}.`;
    }
    case 'normality': {
      const ok = out.columns.filter((c) => c.jbPValue >= 0.05).length;
      return `${ok} de ${out.columns.length} variable(s) compatibles con normalidad (JB, α = 5 %).`;
    }
    case 'diagnostics': {
      const alerts = out.data.flags.filter((f) => f.severity !== 'ok').length;
      return `${out.data.flags.length} pruebas revisadas · ${alerts === 0 ? 'sin alertas' : `${alerts} alerta(s)`}.`;
    }
    case 'matrix':
      return `Matriz ${out.data.kind === 'correlation' ? 'de correlación' : 'de covarianza'} (${out.data.columns.length}×${out.data.columns.length}).`;
    case 'report':
      return out.data.summary;
    case 'compare_models':
      return `Comparación de ${out.data.models.length} modelos estimados.`;
    case 'adf':
      return out.data.kpss
        ? `ADF τ=${out.data.tauStat.toFixed(2)} · KPSS=${out.data.kpss.stat.toFixed(3)} → ${out.data.jointDiagnosis ?? ''}`
        : `${out.data.stationary5pct ? 'Estacionaria al 5 %' : 'No estacionaria al 5 %'} (estadístico τ = ${out.data.tauStat.toFixed(2)}).`;
    case 'wald_test': {
      const w = out.data;
      return `W = ${w.waldChi2.toFixed(3)} (p=${w.chi2PValue < 0.0001 ? '<0.0001' : w.chi2PValue.toFixed(4)}), F = ${w.fStat.toFixed(3)} → ${w.rejectF ? 'Se rechaza H₀' : 'No se rechaza H₀'}.`;
    }
    case 'predict': {
      const pr = out.data;
      return `ŷ₀ = ${pr.yHat.toFixed(3)} · IC [${pr.ciLow.toFixed(2)}, ${pr.ciHigh.toFixed(2)}] · IP [${pr.piLow.toFixed(2)}, ${pr.piHigh.toFixed(2)}].`;
    }
    case 'game_theory':
      return out.data.interpretation;
    case 'technical_analysis': {
      const ta = out.data;
      const metrics = ta.summaryMetrics.slice(0, 2).map((m) => `${m.label}: ${m.value}`).join(' · ');
      return `${ta.title} — ${metrics} (n=${ta.dataset.rows.length}, warmup=${ta.warmupPeriod}${ta.antiLeakageApplied ? ', shift(1)' : ''}).`;
    }
    case 'ml_pipeline': {
      const mp = out.data;
      const cards = mp.summaryCards.slice(0, 3).map((c) => `${c.label}: ${c.value}`).join(' · ');
      const diag = mp.pipeline.diagnostic ? ` · ${mp.pipeline.diagnostic.label}` : '';
      return `${mp.title} — ${cards}${diag}.`;
    }
    case 'multi_ticker':
      return `${out.data.title}: ${out.data.tickers.join(', ')} (${out.data.dates.length} sesiones, alineación ${out.data.align}).`;
    case 'portfolio_opt': {
      const ms = out.data.portfolios.find((p) => p.id === 'max_sharpe');
      return `${out.data.title} — Max Sharpe: ${ms ? `${ms.sharpe.toFixed(2)} (OOS ${ms.outOfSampleReturnPct.toFixed(1)}%)` : '—'}.`;
    }
    case 'sarimax_model':
      return `${out.data.title} — AIC=${out.data.aic.toFixed(2)}, BIC=${out.data.bic.toFixed(2)}, RMSE=${out.data.rmse.toFixed(4)}.`;
    case 'garch_model':
      return `${out.data.title} — Persist.=${out.data.persistence.toFixed(3)}, AIC=${out.data.aic.toFixed(1)}, BIC=${out.data.bic.toFixed(1)}.`;
    case 'var_coint':
      return `${out.data.title} — ${out.data.engleGranger?.cointegrated ? 'Cointegración confirmada al 5%' : 'Sin cointegración confirmada al 5%'}.`;
    case 'risk_metrics':
      return `${out.data.title} (${out.data.rows.length} filas comparadas).`;
    case 'stat_tests':
      return `${out.data.title} (${out.data.items.length} variables evaluadas).`;
    case 'monte_carlo':
      return `${out.data.title} — P(ganancia)=${out.data.probGainPct.toFixed(1)}%, VaR95=${out.data.var95Price.toFixed(2)}.`;
    case 'nn_architecture':
      return out.data.summary;
    case 'nn_train':
      if (out.data.architecture.task === 'clasificacion') {
        return `Mejor época ${out.data.bestEpoch}/${out.data.epochsRun} · Exactitud ajuste=${((out.data.trainAcc ?? 0) * 100).toFixed(1)}% · Exactitud val.=${((out.data.valAcc ?? 0) * 100).toFixed(1)}% · Pérdida val.=${out.data.valLoss.toFixed(4)} (${out.data.architecture.totalParams} parámetros).`;
      }
      return `Mejor época ${out.data.bestEpoch}/${out.data.epochsRun} · R² ajuste=${out.data.trainR2.toFixed(4)} · R² val.=${out.data.valR2.toFixed(4)} · RMSE val.=${out.data.valRMSE.toFixed(5)} (${out.data.architecture.totalParams} parámetros).`;
    case 'evaluate':
      return out.data.summary;
    case 'rl_tabular':
      return out.data.summary;
    default:
      return 'Salida calculada correctamente.';
  }
}

export function getOrderedReportSteps(project: Project, run: ExecutionRun | null): ReportStep[] {
  let ordered: ProjectNode[];
  try {
    ordered = topologicalSort(project);
  } catch {
    ordered = project.nodes;
  }

  const nnTypes = new Set(['nn_input', 'nn_layer', 'nn_output', 'nn_train']);
  const regTypes = new Set(['ols', 'multiple_ols', 'matrix_ols', 'robust', 'logit', 'iv2sls']);
  const hasNN = ordered.some((n) => nnTypes.has(n.type));
  const hasMCO = ordered.some((n) => regTypes.has(n.type));

  // For dual MCO vs. DL workflows (like DL01), reorder strictly into:
  // Data/Split -> 1. MCO -> 2. Deep Learning -> 3. Comparativa final
  const sectionByNodeId = new Map<string, string>();
  if (hasNN && hasMCO) {
    const nnIds = new Set(ordered.filter((n) => nnTypes.has(n.type)).map((n) => n.id));
    const mcoIds = new Set(ordered.filter((n) => regTypes.has(n.type)).map((n) => n.id));

    const feedsFrom = (nodeId: string, roots: Set<string>): boolean => {
      const visited = new Set<string>();
      const stack = [nodeId];
      while (stack.length > 0) {
        const cur = stack.pop()!;
        if (roots.has(cur)) return true;
        if (visited.has(cur)) continue;
        visited.add(cur);
        for (const e of project.edges) {
          if (e.target === cur && e.target_port === 'model') stack.push(e.source);
        }
      }
      return false;
    };

    const dataNodes: ProjectNode[] = [];
    const mcoNodes: ProjectNode[] = [];
    const dlNodes: ProjectNode[] = [];
    const compNodes: ProjectNode[] = [];

    const isLogitDual = ordered.some((n) => n.type === 'logit');
    const refLabel = isLogitDual ? '1 · Modelo de referencia (Logit)' : '1 · Modelo de referencia (MCO)';
    const compLabel = isLogitDual ? '3 · Comparativa Logit vs. Deep Learning' : '3 · Comparativa MCO vs. Deep Learning';

    for (const node of ordered) {
      if (node.type === 'report' || node.type === 'compare_models') {
        sectionByNodeId.set(node.id, compLabel);
        compNodes.push(node);
      } else if (mcoIds.has(node.id) || (node.type === 'evaluate' && feedsFrom(node.id, mcoIds))) {
        sectionByNodeId.set(node.id, refLabel);
        mcoNodes.push(node);
      } else if (nnIds.has(node.id) || (node.type === 'evaluate' && feedsFrom(node.id, nnIds))) {
        sectionByNodeId.set(node.id, '2 · Deep Learning (Red multicapa)');
        dlNodes.push(node);
      } else {
        sectionByNodeId.set(node.id, '0 · Datos y partición');
        dataNodes.push(node);
      }
    }

    ordered = [...dataNodes, ...mcoNodes, ...dlNodes, ...compNodes];
  } else if (ordered.some((n) => n.type === 'rl_agent') && ordered.some((n) => n.type === 'report')) {
    const dataNodes = ordered.filter((n) => n.type !== 'rl_agent' && n.type !== 'report');
    const rlNodes = ordered.filter((n) => n.type === 'rl_agent');
    const reportNodes = ordered.filter((n) => n.type === 'report');
    dataNodes.forEach((n) => sectionByNodeId.set(n.id, '0 · Datos y regímenes'));
    rlNodes.forEach((n) => sectionByNodeId.set(n.id, '1 · Agentes de Aprendizaje por Refuerzo'));
    reportNodes.forEach((n) => sectionByNodeId.set(n.id, '2 · Comparativa RL vs. Comprar y mantener'));
    ordered = [...dataNodes, ...rlNodes, ...reportNodes];
  }

  const indexById = new Map(ordered.map((n, i) => [n.id, i + 1]));
  const lessonStepMap = new Map(
    (project.lesson?.steps ?? []).map((s) => [s.node_id, s])
  );

  return ordered.map((node, i) => {
    const def = NODE_CATALOG[node.type];
    const lessonStep = lessonStepMap.get(node.id);
    const incoming = project.edges.filter((e) => e.target === node.id);
    const inputLabels = incoming.map((e) => {
      const src = project.nodes.find((n) => n.id === e.source);
      const srcNum = indexById.get(e.source);
      const srcName = src ? src.label ?? NODE_CATALOG[src.type]?.label ?? String(src.type) : e.source;
      return srcNum ? `${srcName} (paso ${srcNum})` : srcName;
    });
    const firstDataEdge = incoming.find((e) => e.target_port === 'data') ?? incoming[0];
    const upstreamDataset = firstDataEdge
      ? run?.nodes[firstDataEdge.source]?.datasets?.[firstDataEdge.source_port]
      : undefined;

    const result = run?.nodes[node.id];

    return {
      index: i + 1,
      node,
      title: lessonStep?.title ?? node.label ?? def.label,
      toolLabel: def.label,
      whatItDoes: def.explanation,
      whatToObserve:
        lessonStep?.instruction ??
        'Inspecciona la salida y comprueba que corresponde con la entrada conectada.',
      inputLabels,
      question: lessonStep?.question,
      result,
      upstreamDataset,
      summaryLine: getStepSummaryLine(node, result),
      formulas: getNodeFormulas(node, result),
      section: sectionByNodeId.get(node.id),
    };
  });
}

export function describeDatasetQuick(ds: Dataset): string[] {
  return ds.numericColumns.slice(0, 6).map((col) => {
    const vals = getNumericValues(ds.rows, col);
    if (!vals.length) return `${col}: sin valores numéricos`;
    const m = mean(vals);
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const s = std(vals, 1);
    return `${col}: media ${fmtNum(m)}, desviación ${fmtNum(s)}, rango ${fmtNum(min)} a ${fmtNum(max)}.`;
  });
}

export function generateMarkdownReport(project: Project, run: ExecutionRun | null): string {
  const steps = getOrderedReportSteps(project, run);
  const fp = buildWorkflowFingerprint(project, run);
  const dateStr = new Date().toLocaleString('es-MX', {
    dateStyle: 'long',
    timeStyle: 'short',
  });
  const lines: string[] = [
    `# ${project.title}`,
    project.lesson?.objective ? `\n${project.lesson.objective}` : '',
    `\n- **Fecha:** ${dateStr}`,
    `- **Pasos calculados:** ${steps.filter((s) => s.result?.status === 'succeeded').length} de ${steps.length}`,
    `- **Huella de ejecución:** \`${fp}\``,
    '\n## Resumen del flujo\n',
    '| Paso | Herramienta | Resultado principal |',
    '| ---: | :--- | :--- |',
    ...steps.map((s) => `| ${s.index} | ${s.title} (${s.toolLabel}) | ${s.summaryLine.replace(/\|/g, '/')} |`),
  ];

  let lastSection: string | undefined;
  for (const s of steps) {
    if (s.section && s.section !== lastSection) {
      lines.push(`\n---\n\n# ${s.section}\n`);
      if (s.section.startsWith('3 ·')) {
        const evalSteps = steps.filter((st) => st.result?.evalResult);
        if (evalSteps.length >= 2) {
          const isCls = evalSteps.some((st) => st.result!.evalResult!.isClassification);
          if (isCls) {
            lines.push('| Modelo | Tipo | Parámetros | n prueba | Exactitud | RMSE (√Brier) | Brier | Log-Loss |');
            lines.push('| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |');
            for (const es of evalSteps) {
              const ev = es.result!.evalResult!;
              lines.push(`| ${ev.modelLabel} | ${ev.modelKind} | ${ev.paramCount ?? '—'} | ${ev.n} | ${((ev.accuracy ?? 0) * 100).toFixed(1)}% | ${fmtNum(ev.rmse, 5)} | ${fmtNum(ev.brierScore ?? ev.rmse * ev.rmse, 5)} | ${fmtNum(ev.logLoss ?? 0, 5)} |`);
            }
          } else {
            lines.push('| Modelo | Tipo | n prueba | RMSE prueba | MAE prueba | R² prueba |');
            lines.push('| :--- | :--- | ---: | ---: | ---: | ---: |');
            for (const es of evalSteps) {
              const ev = es.result!.evalResult!;
              lines.push(`| ${ev.modelLabel} | ${ev.modelKind} | ${ev.n} | ${fmtNum(ev.rmse, 5)} | ${fmtNum(ev.mae, 5)} | ${fmtNum(ev.r2Oos, 4)} |`);
            }
          }
          lines.push('');
        }
      }
      if (s.section.startsWith('2 · Comparativa RL')) {
        const rlSteps = steps.filter((st) => st.result?.rlTabular);
        if (rlSteps.length >= 1) {
          const bh = rlSteps[0].result!.rlTabular!;
          lines.push('| Agente | Algoritmo | Costo (pb) | Retorno prueba | Sharpe | Max DD | Cambios |');
          lines.push('| :--- | :--- | ---: | ---: | ---: | ---: | ---: |');
          lines.push(`| Comprar y mantener (ref.) | Buy & Hold | 0 | ${bh.bhTotalReturnPct >= 0 ? '+' : ''}${bh.bhTotalReturnPct.toFixed(1)}% | ${bh.bhSharpe.toFixed(2)} | ${bh.bhMaxDdPct.toFixed(1)}% | 0 |`);
          for (const rs of rlSteps) {
            const r = rs.result!.rlTabular!;
            lines.push(`| ${rs.title} | ${r.methodLabel} | ${r.costBps} | ${r.agentTotalReturnPct >= 0 ? '+' : ''}${r.agentTotalReturnPct.toFixed(1)}% | ${r.agentSharpe.toFixed(2)} | ${r.agentMaxDdPct.toFixed(1)}% | ${r.positionChanges} |`);
          }
          lines.push('');
        }
      }
      lastSection = s.section;
    }
    lines.push(`\n---\n\n## Paso ${s.index} · ${s.title} (${s.toolLabel})\n`);
    lines.push(`**Qué hace:** ${s.whatItDoes}`);
    if (s.inputLabels.length) lines.push(`**Datos de entrada:** ${s.inputLabels.join(', ')}`);
    if (s.formulas.length) {
      lines.push('\n**Fórmulas utilizadas:**');
      s.formulas.forEach((f) => lines.push(`- \`${f}\``));
    }

    const out = s.result?.output;
    if (out?.type === 'regression') {
      const m = out.data;
      lines.push(`\n### Ecuación estimada\n\`${m.formulaFitted}\`\n`);
      lines.push(`- **n:** ${m.n} · **R²:** ${m.r2.toFixed(4)} · **R² ajustado:** ${m.adjR2.toFixed(4)} · **AIC:** ${m.aic.toFixed(3)} · **BIC:** ${m.bic.toFixed(3)}`);
      lines.push('\n| Término | Coeficiente | Error estándar | t | p-valor | IC95 inf | IC95 sup |');
      lines.push('| :--- | ---: | ---: | ---: | ---: | ---: | ---: |');
      for (const c of m.coefficients) {
        lines.push(
          `| ${c.term} | ${fmtNum(c.estimate)} | ${fmtNum(c.stdError)} | ${c.tStat.toFixed(4)} | ${c.pValue < 0.001 ? '<0.001' : c.pValue.toFixed(4)} | ${fmtNum(c.ciLow)} | ${fmtNum(c.ciHigh)} |`
        );
      }

      const econ = analyzeModelCoefficients(m);
      lines.push('\n### Signo esperado, interpretación y elasticidad\n');
      for (const e of econ) {
        lines.push(`#### Variable \`${e.term}\``);
        lines.push(`- **Signo esperado:** ${e.expectedSign.expected} · **Observado:** ${e.expectedSign.observed} (${e.expectedSign.status}) — ${e.expectedSign.rationale}`);
        lines.push(`- **Interpretación matemática:** ${e.mathInterpretation}`);
        lines.push(`- **Interpretación económica:** ${e.economicInterpretation}`);
        lines.push(`- **Elasticidad (${e.elasticity.formLabel}):** \`${e.elasticity.formula}\` → **${e.elasticity.classification}** — ${e.elasticity.explanation}\n`);
      }

      const outSum = computeOutlierSummary(m);
      lines.push(`**Residuos atípicos (|r| > 2):** ${outSum.outliers} de ${outSum.total} (${outSum.pct.toFixed(1)}%). ${outSum.label}`);
      if (m.showGoodnessOfFit) {
        const gof = computeGoodnessOfFit(m);
        lines.push('\n### Bondad de ajuste (STC, SEC, SRC y R²)\n');
        lines.push(`- **STC** = ${fmtNum(gof.stc, 4)} · **SEC** = ${fmtNum(gof.sec, 4)} (${gof.explainedPct.toFixed(2)}%) · **SRC** = ${fmtNum(gof.src, 4)} (${gof.residualPct.toFixed(2)}%) · **R²** = ${gof.r2.toFixed(6)}`);
        lines.push(`- **Identidad:** \`STC = SEC + SRC\` · \`R² = SEC / STC = 1 − SRC / STC\``);
        lines.push(`- El modelo explica **${gof.explainedPct.toFixed(2)}%** de la variación total de \`${m.yCol}\`.`);
      }
    } else if (out?.type === 'matrix_ols') {
      const mat = out.data;
      const m = mat.model;
      lines.push(`\n### Solución matricial Y = Xβ + u\n\`${m.formulaFitted}\`\n`);
      lines.push(`- **Dimensiones:** Y (${mat.n}×1), X (${mat.n}×${mat.k}), β̂ (${mat.k}×1)`);
      lines.push(`- **det(X′X):** ${fmtNum(mat.detXTX)} · **κ(X′X):** ${mat.conditionNumber !== null ? fmtNum(mat.conditionNumber, 2) : '—'} · **max|X′û|:** ${mat.orthogonalityMax.toExponential(2)} · **tr(H):** ${mat.hatTrace.toFixed(3)}`);
      lines.push(`- **t crítico (5%, gl=${m.dfResid}):** ±${mat.tCrit.toFixed(4)} · **F global:** ${m.fStat !== null ? m.fStat.toFixed(3) : '—'} (F crítico: ${mat.fCrit !== null ? mat.fCrit.toFixed(3) : '—'}, p = ${m.fPValue !== null ? (m.fPValue < 0.0001 ? '<0.0001' : m.fPValue.toFixed(4)) : '—'})`);
      lines.push(`- **SEC:** ${fmtNum(mat.sec)} · **SRC (û′û):** ${fmtNum(mat.src)} · **STC:** ${fmtNum(mat.stc)} · **s²:** ${fmtNum(mat.s2)} · **R²:** ${m.r2.toFixed(4)} · **R² ajustado:** ${m.adjR2.toFixed(4)}`);
      if (m.showGoodnessOfFit) {
        const gof = computeGoodnessOfFit(m);
        lines.push('\n### Bondad de ajuste (STC, SEC, SRC y R²)\n');
        lines.push(`- **STC** = ${fmtNum(gof.stc, 4)} · **SEC** = ${fmtNum(gof.sec, 4)} (${gof.explainedPct.toFixed(2)}%) · **SRC** = ${fmtNum(gof.src, 4)} (${gof.residualPct.toFixed(2)}%) · **R²** = ${gof.r2.toFixed(6)}`);
        lines.push(`- **Identidad:** \`STC = SEC + SRC\` · \`R² = SEC / STC = 1 − SRC / STC\``);
        lines.push(`- El modelo explica **${gof.explainedPct.toFixed(2)}%** de la variación total de \`${m.yCol}\`.`);
      }
      lines.push('\n| Término | β̂ | Error estándar | Estadístico t | p-valor | IC95 inf | IC95 sup | Decisión 5% |');
      lines.push('| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |');
      for (const c of m.coefficients) {
        lines.push(
          `| ${c.term} | ${fmtNum(c.estimate)} | ${fmtNum(c.stdError)} | ${c.tStat.toFixed(4)} | ${c.pValue < 0.001 ? '<0.001' : c.pValue.toFixed(4)} | ${fmtNum(c.ciLow)} | ${fmtNum(c.ciHigh)} | ${c.pValue < 0.05 ? 'Rechaza H₀' : 'No rechaza H₀'} |`
        );
      }
      const econ = analyzeModelCoefficients(m);
      lines.push('\n### Signo esperado, interpretación y elasticidad\n');
      for (const e of econ) {
        lines.push(`#### Variable \`${e.term}\``);
        lines.push(`- **Signo esperado:** ${e.expectedSign.expected} · **Observado:** ${e.expectedSign.observed} (${e.expectedSign.status}) — ${e.expectedSign.rationale}`);
        lines.push(`- **Interpretación matemática:** ${e.mathInterpretation}`);
        lines.push(`- **Interpretación económica:** ${e.economicInterpretation}`);
        lines.push(`- **Elasticidad (${e.elasticity.formLabel}):** \`${e.elasticity.formula}\` → **${e.elasticity.classification}** — ${e.elasticity.explanation}\n`);
      }
    } else if (out?.type === 'wald_test') {
      const w = out.data;
      lines.push(`\n### Contraste de Wald (H₀: Rβ = q)\n`);
      lines.push(`- **Restricciones (m = ${w.m}):** \`${w.restrictionsRaw.join('; ')}\``);
      lines.push(`- **W (χ²):** ${w.waldChi2.toFixed(4)} · **χ² crítico (${Math.round(w.alpha * 100)}%):** ${w.chi2Crit.toFixed(4)} · **p(χ²):** ${w.chi2PValue < 0.0001 ? '<0.0001' : w.chi2PValue.toFixed(4)}`);
      lines.push(`- **F(${w.m}, ${w.dfResid}):** ${w.fStat.toFixed(4)} · **F crítico (${Math.round(w.alpha * 100)}%):** ${w.fCrit.toFixed(4)} · **p(F):** ${w.fPValue < 0.0001 ? '<0.0001' : w.fPValue.toFixed(4)}`);
      lines.push(`- **Conclusión:** ${w.interpretation}`);
    } else if (out?.type === 'predict') {
      const pr = out.data;
      const pct = Math.round(pr.level * 100);
      lines.push(`\n### Predicción (ŷ₀ = x₀′β̂)\n`);
      lines.push(`- **Evaluación:** \`${pr.formulaEvaluated}\``);
      lines.push(`- **IC ${pct}% de E[Y|x₀]:** [${fmtNum(pr.ciLow)}, ${fmtNum(pr.ciHigh)}] (EE = ${fmtNum(pr.seMean)})`);
      lines.push(`- **IP ${pct}% individual (Y₀):** [${fmtNum(pr.piLow)}, ${fmtNum(pr.piHigh)}] (EE = ${fmtNum(pr.sePred)})`);
      lines.push(`- **Soporte:** ${pr.hasExtrapolation ? 'Alerta de posible extrapolación' : 'Dentro del rango muestral (interpolación)'}`);
      lines.push(`- **Interpretación:** ${pr.interpretation}`);
    } else if (out?.type === 'game_theory') {
      const gt = out.data;
      lines.push(`\n### Teoría de Juegos · ${gt.model}\n`);
      lines.push(`- **Resultado principal:** ${gt.interpretation}`);
      gt.formulas.forEach((f) => lines.push(`- \`${f}\``));
    } else if (out?.type === 'technical_analysis') {
      const ta = out.data;
      lines.push(`\n### ${ta.title}\n`);
      lines.push(`- **Descripción:** ${ta.subtitle}`);
      lines.push(`- **Integridad econométrica:** Warmup = ${ta.warmupPeriod} · NaN (${ta.nanPolicy}) = ${ta.droppedWarmupRows} · Anti-leakage: ${ta.antiLeakageApplied ? 'shift(1) activo' : 'desactivado'}`);
      lines.push(`- **Columnas generadas:** ${ta.generatedColumns.map((c) => `\`${c}\``).join(', ')}`);
      ta.summaryMetrics.forEach((m) => lines.push(`- **${m.label}:** ${m.value}`));
      ta.notes.forEach((n) => lines.push(`- *Nota:* ${n}`));
    } else if (out?.type === 'ml_pipeline') {
      const mp = out.data;
      const p = mp.pipeline;
      lines.push(`\n### ${mp.title}\n`);
      lines.push(`- **Descripción:** ${mp.subtitle}`);
      lines.push(`- **Anti-leakage:** ${mp.leakageCheck.passed ? 'Aprobado (Scaler ajustado solo en TR)' : 'Revisar'} — ${mp.leakageCheck.details.join(' · ')}`);
      mp.summaryCards.forEach((c) => lines.push(`- **${c.label}:** ${c.value}`));
      if (p.metricsTR && p.metricsVA && p.metricsTE) {
        lines.push('\n| Métrica | TR (Train) | VA (Valid.) | TE (Test) |');
        lines.push('| :--- | ---: | ---: | ---: |');
        const fmtM = (v: number | undefined | null) => (v === undefined || v === null || !Number.isFinite(v) ? '—' : v.toFixed(4));
        if (p.task === 'regression') {
          const rTr = p.metricsTR.regression;
          const rVa = p.metricsVA.regression;
          const rTe = p.metricsTE.regression;
          lines.push(`| MAE / MSA | ${fmtM(rTr?.mae)} | ${fmtM(rVa?.mae)} | ${fmtM(rTe?.mae)} |`);
          lines.push(`| MSE | ${fmtM(rTr?.mse)} | ${fmtM(rVa?.mse)} | ${fmtM(rTe?.mse)} |`);
          lines.push(`| RMSE | ${fmtM(rTr?.rmse)} | ${fmtM(rVa?.rmse)} | ${fmtM(rTe?.rmse)} |`);
          lines.push(`| R² | ${fmtM(rTr?.r2)} | ${fmtM(rVa?.r2)} | ${fmtM(rTe?.r2)} |`);
          lines.push(`| Exactitud Direccional | ${fmtM(rTr?.directionalAccuracy)} | ${fmtM(rVa?.directionalAccuracy)} | ${fmtM(rTe?.directionalAccuracy)} |`);
          lines.push(`| Sharpe | ${fmtM(rTr?.sharpeRatio)} | ${fmtM(rVa?.sharpeRatio)} | ${fmtM(rTe?.sharpeRatio)} |`);
        } else {
          const cTr = p.metricsTR.classification;
          const cVa = p.metricsVA.classification;
          const cTe = p.metricsTE.classification;
          lines.push(`| Accuracy | ${fmtM(cTr?.accuracy)} | ${fmtM(cVa?.accuracy)} | ${fmtM(cTe?.accuracy)} |`);
          lines.push(`| Precision | ${fmtM(cTr?.precision)} | ${fmtM(cVa?.precision)} | ${fmtM(cTe?.precision)} |`);
          lines.push(`| Recall | ${fmtM(cTr?.recall)} | ${fmtM(cVa?.recall)} | ${fmtM(cTe?.recall)} |`);
          lines.push(`| F1 | ${fmtM(cTr?.f1)} | ${fmtM(cVa?.f1)} | ${fmtM(cTe?.f1)} |`);
          lines.push(`| Log-Loss | ${fmtM(cTr?.logLoss)} | ${fmtM(cVa?.logLoss)} | ${fmtM(cTe?.logLoss)} |`);
          lines.push(`| Brier Score | ${fmtM(cTr?.brierScore)} | ${fmtM(cVa?.brierScore)} | ${fmtM(cTe?.brierScore)} |`);
          if (cTe?.rocAuc !== undefined && cTe.rocAuc !== null) {
            lines.push(`| ROC-AUC | ${fmtM(cTr?.rocAuc)} | ${fmtM(cVa?.rocAuc)} | ${fmtM(cTe?.rocAuc)} |`);
          }
        }
      }
      if (p.diagnostic) {
        lines.push(`\n**Diagnóstico de ajuste:** ${p.diagnostic.label} — ${p.diagnostic.rationale}`);
        p.diagnostic.recommendations.forEach((r) => lines.push(`- ${r}`));
      }
      mp.notes.forEach((n) => lines.push(`- *Nota:* ${n}`));
    } else if (out?.type === 'describe') {
      lines.push('\n| Variable | n | Faltantes | Media | Mediana | Desviación | Mín | Q1 | Q3 | Máx |');
      lines.push('| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
      for (const st of out.stats) {
        lines.push(
          `| ${st.column} | ${st.n} | ${st.missing} | ${fmtNum(st.mean)} | ${fmtNum(st.median)} | ${fmtNum(st.std)} | ${fmtNum(st.min)} | ${fmtNum(st.q1)} | ${fmtNum(st.q3)} | ${fmtNum(st.max)} |`
        );
      }
    }

    if (s.question) {
      lines.push(`\n**Pregunta de interpretación:** ${s.question}`);
    }
  }

  lines.push('\n---\n\n## Cómo leer las tablas\n');
  for (const g of REPORT_GLOSSARY) {
    lines.push(`- **${g.term}:** ${g.definition}`);
  }
  lines.push('\n*Los resultados describen la muestra conectada; una asociación estadística no demuestra causalidad.*');
  return lines.join('\n');
}
