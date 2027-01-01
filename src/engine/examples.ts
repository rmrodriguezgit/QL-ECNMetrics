import lessons from '../../examples/quantlabs.json' with { type: 'json' };
import { APP_VERSION, NODE_CATALOG } from './catalog';
import { TA_PRESETS } from './taPresets';
import { ML_PRESETS } from './mlPresets';
import { FINANCIAL_PRESETS } from './financialPresets';
import { QUANT_PRESETS } from './quantPresets';
import { DL_PRESETS } from './dlPresets';
import { RL_PRESETS } from './rlPresets';
import { BIAS_VARIANCE_PRESETS } from './biasVariancePresets';
import { Project } from './types';

export interface ExampleMeta {
  id: string;
  module: string;
  title: string;
  category: string;
  description: string;
  tools: string[];
  project: Project;
}

export function createStarterProject(): Project {
  return {
    schema_version: '1.0.0',
    app_version: APP_VERSION,
    title: 'Ingreso y consumo',
    nodes: [
      {
        id: 'data',
        type: 'simulate',
        node_version: '1.0.0',
        label: 'Datos simulados',
        parameters: { n: 120, seed: 42, intercept: 12, slope: 0.72, noise: 9 },
        position: { x: 40, y: 170 },
        visible: true,
      },
      {
        id: 'summary',
        type: 'describe',
        node_version: '1.0.0',
        label: 'Descriptivos',
        parameters: {},
        position: { x: 370, y: 20 },
        visible: true,
      },
      {
        id: 'model',
        type: 'ols',
        node_version: '1.0.0',
        label: 'Regresión OLS',
        parameters: { x: 'ingreso', y: 'consumo', covariance: 'HC3' },
        position: { x: 370, y: 170 },
        visible: true,
      },
      {
        id: 'chart',
        type: 'scatter',
        node_version: '1.0.0',
        label: 'Dispersión OLS',
        parameters: { x: 'ingreso', y: 'consumo', title: 'Consumo frente a ingreso (recta OLS)' },
        position: { x: 370, y: 325 },
        visible: true,
      },
      {
        id: 'diag',
        type: 'diagnostics',
        node_version: '1.0.0',
        label: 'Diagnósticos',
        parameters: {},
        position: { x: 690, y: 170 },
        visible: true,
      },
    ],
    edges: [
      { id: 'data-summary', source: 'data', target: 'summary', source_port: 'data', target_port: 'data' },
      { id: 'data-model', source: 'data', target: 'model', source_port: 'data', target_port: 'data' },
      { id: 'data-chart', source: 'data', target: 'chart', source_port: 'data', target_port: 'data' },
      { id: 'model-diag', source: 'model', target: 'diag', source_port: 'model', target_port: 'model' },
    ],
  };
}

export const EXAMPLE_PROJECTS: ExampleMeta[] = [
  {
    id: 'ingreso-consumo',
    module: 'C09',
    title: 'Ingreso y consumo: OLS simple',
    category: 'Regresión',
    description: 'Proceso generador simulado con descriptivos, regresión OLS (HC3), dispersión con recta amarilla y diagnósticos.',
    tools: ['Datos simulados', 'Descriptivos', 'Regresión OLS', 'Dispersión', 'Diagnósticos'],
    project: createStarterProject(),
  },
  {
    id: 'wage1-multiple',
    module: 'C10',
    title: 'Salarios (wage1): OLS múltiple y VIF',
    category: 'Regresión',
    description: 'Estima el retorno salarial de educación, experiencia y antigüedad usando una muestra educativa wage1 con matriz de correlación y diagnósticos.',
    tools: ['Wooldridge (wage1)', 'Correlación', 'OLS múltiple', 'Diagnósticos', 'Resumen ejecutivo'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'Salarios wage1 · OLS múltiple',
      nodes: [
        { id: 'src', type: 'wooldridge', node_version: '1.0.0', label: 'Wooldridge wage1', parameters: { dataset: 'wage1' }, position: { x: 40, y: 165 }, visible: true },
        { id: 'corr', type: 'correlation', node_version: '1.0.0', label: 'Correlación', parameters: { columns: 'wage,educ,exper,tenure,female' }, position: { x: 360, y: 30 }, visible: true },
        { id: 'mols', type: 'multiple_ols', node_version: '1.0.0', label: 'OLS múltiple', parameters: { y: 'wage', x_cols: 'educ,exper,tenure,female', covariance: 'HC3' }, position: { x: 360, y: 185 }, visible: true },
        { id: 'diag', type: 'diagnostics', node_version: '1.0.0', label: 'Diagnósticos VIF/BP', parameters: {}, position: { x: 680, y: 110 }, visible: true },
        { id: 'rep', type: 'report', node_version: '1.0.0', label: 'Resumen ejecutivo', parameters: { title: 'Determinantes salariales (wage1)' }, position: { x: 680, y: 265 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'src', target: 'corr', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'src', target: 'mols', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'mols', target: 'diag', source_port: 'model', target_port: 'model' },
        { id: 'e4', source: 'mols', target: 'rep', source_port: 'model', target_port: 'model' },
      ],
      lesson: {
        module: 'C10',
        title: 'Regresión múltiple y multicolinealidad',
        objective: 'Estimar efectos parciales ceteris paribus y auditar colinealidad con VIF.',
        references: ['B03', 'B04', 'B10'],
        steps: [
          { node_id: 'src', title: 'Explorar muestra wage1', instruction: 'Ejecuta la fuente de datos para cargar salario, educación, experiencia, antigüedad y género.', expected: '180 observaciones y 6 columnas numéricas.', question: '¿Por qué necesitamos controlar por experiencia y antigüedad al medir el retorno de la educación?' },
          { node_id: 'corr', title: 'Revisar matriz de correlación', instruction: 'Inspecciona las correlaciones lineales entre predictores.', expected: 'Correlación positiva entre experiencia y antigüedad.', question: '¿Qué par de variables presenta mayor riesgo de colinealidad?' },
          { node_id: 'mols', title: 'Estimar OLS múltiple (HC3)', instruction: 'Observa el efecto parcial de cada año adicional de educación sobre wage.', expected: 'Coeficiente positivo y p < 0.01 para educación.', question: '¿Cómo cambia la interpretación respecto a una regresión simple?' },
          { node_id: 'diag', title: 'Auditar diagnósticos', instruction: 'Verifica Breusch–Pagan, Jarque–Bera y el VIF máximo.', expected: 'Alertas explícitas si hay heterocedasticidad o no normalidad.', question: '¿Por qué es recomendable mantener HC3 si Breusch–Pagan rechaza homocedasticidad?' },
        ],
      },
    },
  },
  {
    id: 'n01-normalidad',
    module: 'N01',
    title: 'Normalidad, boxplot e interés EE. UU.',
    category: 'Normalidad',
    description: 'Dos series macroeconómicas anuales unidas por período, con histograma, boxplot con reemplazo condicional, Q–Q, Shapiro–Wilk y Jarque–Bera.',
    tools: ['Banco Mundial', 'Unir series', 'Boxplot', 'Normalidad', 'OLS', 'Normalidad residuos'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'N01 · Normalidad e interés USA',
      nodes: [
        { id: 'wb1', type: 'worldbank', node_version: '1.0.0', label: 'Tasa interés USA', parameters: { country: 'USA', indicator: 'FR.INR.LEND', start: 1998, end: 2023 }, position: { x: 20, y: 80 }, visible: false },
        { id: 'wb2', type: 'worldbank', node_version: '1.0.0', label: 'Consumo pc USA', parameters: { country: 'USA', indicator: 'NE.CON.PRVT.PC.KD', start: 1998, end: 2023 }, position: { x: 20, y: 260 }, visible: false },
        { id: 'join', type: 'join_series', node_version: '1.0.0', label: 'Unir por año', parameters: { key: 'periodo', left_name: 'tasa_interes', right_name: 'consumo_pc' }, position: { x: 290, y: 170 }, visible: false },
        { id: 'bp', type: 'boxplot', node_version: '1.0.0', label: 'Boxplot tasa', parameters: { column: 'tasa_interes', title: 'Tasa de interés USA (%)', y_label: '% anual', color: '#6cc9ac', operator: '>', threshold: 8.5 }, position: { x: 560, y: 30 }, visible: true },
        { id: 'norm', type: 'normality', node_version: '1.0.0', label: 'Normalidad Q–Q', parameters: { columns: 'tasa_interes,consumo_pc' }, position: { x: 560, y: 195 }, visible: true },
        { id: 'ols', type: 'ols', node_version: '1.0.0', label: 'OLS consumo ~ tasa', parameters: { x: 'tasa_interes', y: 'consumo_pc', covariance: 'HC3' }, position: { x: 560, y: 350 }, visible: true },
        { id: 'rnorm', type: 'residual_normality', node_version: '1.0.0', label: 'Normalidad residuos', parameters: {}, position: { x: 840, y: 350 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'wb1', target: 'join', source_port: 'data', target_port: 'left' },
        { id: 'e2', source: 'wb2', target: 'join', source_port: 'data', target_port: 'right' },
        { id: 'e3', source: 'join', target: 'bp', source_port: 'data', target_port: 'data' },
        { id: 'e4', source: 'join', target: 'norm', source_port: 'data', target_port: 'data' },
        { id: 'e5', source: 'join', target: 'ols', source_port: 'data', target_port: 'data' },
        { id: 'e6', source: 'ols', target: 'rnorm', source_port: 'model', target_port: 'model' },
      ],
      lesson: {
        module: 'N01',
        title: 'Normalidad, atípicos y reemplazo condicional',
        objective: 'Evaluar supuestos de normalidad antes y después de estimar OLS.',
        references: ['B02', 'B17', 'B18'],
        steps: [
          { node_id: 'join', title: 'Unir series anuales', instruction: 'Combina tasa de interés y consumo privado per cápita por año.', expected: '26 observaciones anuales alineadas (1998–2023).', question: '¿Qué precaución requiere unir dos series de tiempo macroeconómicas?' },
          { node_id: 'bp', title: 'Boxplot y reemplazo condicional', instruction: 'Inspecciona cuartiles, bigotes y cuántos valores superan 8.5%.', expected: 'Reemplazo por media documentado sin alterar la fuente original.', question: '¿En qué casos es discutible reemplazar valores extremos por la media?' },
          { node_id: 'norm', title: 'Q–Q, Shapiro–Wilk y Jarque–Bera', instruction: 'Revisa los cuantiles teóricos frente a la muestra.', expected: 'Diagnóstico separado por variable.', question: '¿Se requiere normalidad de las variables explicativas para estimar OLS?' },
          { node_id: 'rnorm', title: 'Normalidad de los residuos', instruction: 'Evalúa Jarque–Bera y el gráfico Q–Q sobre los residuos del modelo.', expected: 'Evaluación directa del supuesto de normalidad residual.', question: '¿Cómo afecta la no normalidad a muestras pequeñas vs grandes?' },
        ],
      },
    },
  },
  {
    id: 'heterocedasticidad',
    module: 'C11',
    title: 'Diagnosticar heterocedasticidad',
    category: 'Diagnósticos',
    description: 'Compara errores estándar clásicos vs HC3 cuando la varianza del error crece con el ingreso.',
    tools: ['Escenarios', 'OLS Clásica', 'OLS HC3', 'Diagnósticos', 'Dispersión'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'C11 · Heterocedasticidad y HC3',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'DGP heterocedástico', parameters: { scenario: 'heterocedasticidad', n: 150, seed: 11 }, position: { x: 40, y: 165 }, visible: false },
        { id: 'ols_c', type: 'ols', node_version: '1.0.0', label: 'OLS clásica', parameters: { x: 'ingreso', y: 'consumo', covariance: 'classic' }, position: { x: 350, y: 40 }, visible: true },
        { id: 'ols_h', type: 'ols', node_version: '1.0.0', label: 'OLS HC3', parameters: { x: 'ingreso', y: 'consumo', covariance: 'HC3' }, position: { x: 350, y: 190 }, visible: true },
        { id: 'sc', type: 'scatter', node_version: '1.0.0', label: 'Dispersión abanico', parameters: { x: 'ingreso', y: 'consumo', title: 'Varianza creciente con el ingreso' }, position: { x: 350, y: 340 }, visible: true },
        { id: 'diag', type: 'diagnostics', node_version: '1.0.0', label: 'Test Breusch–Pagan', parameters: {}, position: { x: 670, y: 115 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'ols_c', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'd', target: 'ols_h', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'd', target: 'sc', source_port: 'data', target_port: 'data' },
        { id: 'e4', source: 'ols_h', target: 'diag', source_port: 'model', target_port: 'model' },
      ],
    },
  },
  {
    id: 'huber-outliers',
    module: 'C19',
    title: 'Regresión robusta frente a atípicos',
    category: 'Regresión',
    description: 'Contrasta cómo los valores atípicos distorsionan la pendiente OLS mientras Huber IRLS mantiene estabilidad.',
    tools: ['Escenarios', 'Boxplot', 'Regresión OLS', 'Regresión Huber', 'Comparar modelos'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'C19 · OLS vs Huber (atípicos)',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'Datos con atípicos', parameters: { scenario: 'outliers', n: 120, seed: 19 }, position: { x: 40, y: 165 }, visible: false },
        { id: 'bp', type: 'boxplot', node_version: '1.0.0', label: 'Detectar atípicos', parameters: { column: 'y', title: 'Outliers en Y', y_label: 'y', color: '#f59e0b', operator: 'none', threshold: 0 }, position: { x: 340, y: 20 }, visible: true },
        { id: 'ols', type: 'ols', node_version: '1.0.0', label: 'OLS sensible', parameters: { x: 'x', y: 'y', covariance: 'HC3' }, position: { x: 340, y: 175 }, visible: true },
        { id: 'hub', type: 'robust', node_version: '1.0.0', label: 'Huber robusto', parameters: { y: 'y', x_cols: 'x', delta: 1.345 }, position: { x: 340, y: 325 }, visible: true },
        { id: 'cmp', type: 'compare_models', node_version: '1.0.0', label: 'Comparar', parameters: {}, position: { x: 660, y: 245 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'bp', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'd', target: 'ols', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'd', target: 'hub', source_port: 'data', target_port: 'data' },
        { id: 'e4', source: 'ols', target: 'cmp', source_port: 'model', target_port: 'model_a' },
        { id: 'e5', source: 'hub', target: 'cmp', source_port: 'model', target_port: 'model_b' },
      ],
    },
  },
  {
    id: 'iv-2sls',
    module: 'C21',
    title: 'Endogeneidad y variables instrumentales (2SLS)',
    category: 'Inferencia causal',
    description: 'Muestra el sesgo por variable omitida (habilidad) y cómo un instrumento relevante (cercanía universitaria) corrige la estimación mediante 2SLS.',
    tools: ['Escenarios (IV)', 'OLS sesgado', 'IV / 2SLS', 'Comparar modelos'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'C21 · Endogeneidad y 2SLS',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'Datos retorno escolar', parameters: { scenario: 'iv_educ', n: 220, seed: 21 }, position: { x: 40, y: 165 }, visible: false },
        { id: 'ols', type: 'multiple_ols', node_version: '1.0.0', label: 'OLS (con sesgo)', parameters: { y: 'lwage', x_cols: 'educ,exper', covariance: 'HC3' }, position: { x: 350, y: 80 }, visible: true },
        { id: 'iv', type: 'iv2sls', node_version: '1.0.0', label: 'Estimador 2SLS', parameters: { y: 'lwage', endogenous: 'educ', instrument: 'nearc4', controls: 'exper' }, position: { x: 350, y: 240 }, visible: true },
        { id: 'cmp', type: 'compare_models', node_version: '1.0.0', label: 'Comparar OLS vs IV', parameters: {}, position: { x: 670, y: 160 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'ols', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'd', target: 'iv', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'ols', target: 'cmp', source_port: 'model', target_port: 'model_a' },
        { id: 'e4', source: 'iv', target: 'cmp', source_port: 'model', target_port: 'model_b' },
      ],
    },
  },
  {
    id: 'ar1-series',
    module: 'C14',
    title: 'Series de tiempo: AR(1), ACF y ADF',
    category: 'Series de tiempo',
    description: 'Evalúa estacionariedad mediante correlograma ACF, prueba de raíz unitaria ADF y genera pronósticos con bandas al 95%.',
    tools: ['Escenario AR(1)', 'Serie temporal', 'ACF', 'ADF', 'AR(p) Pronóstico'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'C14 · AR(1) y estacionariedad',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'Proceso AR(1)', parameters: { scenario: 'ar1', n: 120, seed: 14 }, position: { x: 40, y: 170 }, visible: false },
        { id: 'tp', type: 'time_plot', node_version: '1.0.0', label: 'Serie temporal', parameters: { time_col: 'periodo', value_col: 'valor', title: 'Trayectoria AR(1)', x_label: 'Período', y_label: 'Valor', color: '#6cc9ac', legend: 'on' }, position: { x: 360, y: 20 }, visible: true },
        { id: 'acf', type: 'acf', node_version: '1.0.0', label: 'Correlograma ACF', parameters: { column: 'valor', max_lag: 12 }, position: { x: 360, y: 165 }, visible: true },
        { id: 'adf', type: 'unit_root', node_version: '1.0.0', label: 'Raíz unitaria ADF', parameters: { column: 'valor' }, position: { x: 360, y: 310 }, visible: true },
        { id: 'ar', type: 'arima', node_version: '1.0.0', label: 'Pronóstico AR(1)', parameters: { column: 'valor', p: 1, horizon: 8 }, position: { x: 660, y: 165 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'tp', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'd', target: 'acf', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'd', target: 'adf', source_port: 'data', target_port: 'data' },
        { id: 'e4', source: 'd', target: 'ar', source_port: 'data', target_port: 'data' },
      ],
    },
  },
  {
    id: 'logit-binary',
    module: 'C12',
    title: 'Clasificación con regresión Logit',
    category: 'Modelos no lineales',
    description: 'Estima probabilidad de compra en función de ingreso y edad por máxima verosimilitud (Newton-Raphson).',
    tools: ['Escenario binario', 'Descriptivos', 'Logit binario', 'Resumen ejecutivo'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'C12 · Clasificación Logit',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'Datos binarios', parameters: { scenario: 'binario', n: 180, seed: 12 }, position: { x: 40, y: 150 }, visible: false },
        { id: 'desc', type: 'describe', node_version: '1.0.0', label: 'Descriptivos', parameters: {}, position: { x: 350, y: 55 }, visible: true },
        { id: 'lg', type: 'logit', node_version: '1.0.0', label: 'Modelo Logit', parameters: { y: 'compra', x_cols: 'ingreso,edad' }, position: { x: 350, y: 215 }, visible: true },
        { id: 'rep', type: 'report', node_version: '1.0.0', label: 'Resumen', parameters: { title: 'Clasificación Logit' }, position: { x: 660, y: 215 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'desc', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'd', target: 'lg', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'lg', target: 'rep', source_port: 'model', target_port: 'model' },
      ],
    },
  },
  {
    id: 'cobb-douglas',
    module: 'C13',
    title: 'Elasticidades de Cobb-Douglas',
    category: 'Regresión',
    description: 'Transforma trabajo (L), capital (K) y producción (Y) mediante logaritmos naturales y estima elasticidades constantes por OLS múltiple.',
    tools: ['Escenario Cobb-Douglas', 'Logaritmo (Y)', 'Logaritmo (L)', 'Logaritmo (K)', 'OLS múltiple'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'C13 · Elasticidades Cobb-Douglas',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'Producción L, K, Y', parameters: { scenario: 'cobb_douglas', n: 150, seed: 13 }, position: { x: 20, y: 165 }, visible: false },
        { id: 'ly', type: 'log', node_version: '1.0.0', label: 'ln(Y)', parameters: { column: 'Y', suffix: 'log_' }, position: { x: 260, y: 165 }, visible: false },
        { id: 'll', type: 'log', node_version: '1.0.0', label: 'ln(L)', parameters: { column: 'L', suffix: 'log_' }, position: { x: 490, y: 165 }, visible: false },
        { id: 'lk', type: 'log', node_version: '1.0.0', label: 'ln(K)', parameters: { column: 'K', suffix: 'log_' }, position: { x: 720, y: 165 }, visible: false },
        { id: 'ols', type: 'multiple_ols', node_version: '1.0.0', label: 'Elasticidades OLS', parameters: { y: 'log_Y', x_cols: 'log_L,log_K', covariance: 'HC3' }, position: { x: 960, y: 165 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'ly', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'ly', target: 'll', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'll', target: 'lk', source_port: 'data', target_port: 'data' },
        { id: 'e4', source: 'lk', target: 'ols', source_port: 'data', target_port: 'data' },
      ],
    },
  },
  {
    id: 'pca-kmeans',
    module: 'C25',
    title: 'Segmentación con K-means y PCA',
    category: 'Multivariado',
    description: 'Agrupa observaciones en 3 segmentos con índice de silueta y resume varianza explicada con componentes principales.',
    tools: ['Escenario clusters', 'K-means', 'PCA', 'Dispersión'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'C25 · K-means y PCA',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'Datos 3 segmentos', parameters: { scenario: 'clusters', n: 150, seed: 25 }, position: { x: 40, y: 150 }, visible: false },
        { id: 'km', type: 'kmeans', node_version: '1.0.0', label: 'K-means (k=3)', parameters: { x: 'x1', y: 'x2', k: 3 }, position: { x: 350, y: 70 }, visible: true },
        { id: 'pca', type: 'pca', node_version: '1.0.0', label: 'PCA estandarizado', parameters: { columns: 'x1,x2' }, position: { x: 350, y: 240 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'km', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'd', target: 'pca', source_port: 'data', target_port: 'data' },
      ],
    },
  },
  {
    id: 'multicollinearity',
    module: 'C10b',
    title: 'Multicolinealidad y auditoría VIF',
    category: 'Diagnósticos',
    description: 'Muestra cómo dos regresores fuertemente correlacionados (x₁, x₂) elevan el VIF y ensanchan los intervalos de confianza.',
    tools: ['Escenario multicolinealidad', 'Correlación', 'OLS múltiple', 'Diagnósticos'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'Multicolinealidad y VIF',
      nodes: [
        { id: 'd', type: 'synthetic', node_version: '1.0.0', label: 'Datos colineales', parameters: { scenario: 'multicolinealidad', n: 130, seed: 10 }, position: { x: 40, y: 150 }, visible: false },
        { id: 'corr', type: 'correlation', node_version: '1.0.0', label: 'Correlación', parameters: { columns: 'x1,x2,x3,y' }, position: { x: 350, y: 40 }, visible: true },
        { id: 'm', type: 'multiple_ols', node_version: '1.0.0', label: 'OLS múltiple', parameters: { y: 'y', x_cols: 'x1,x2,x3', covariance: 'HC3' }, position: { x: 350, y: 205 }, visible: true },
        { id: 'dg', type: 'diagnostics', node_version: '1.0.0', label: 'Auditoría VIF', parameters: {}, position: { x: 670, y: 205 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'd', target: 'corr', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'd', target: 'm', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'm', target: 'dg', source_port: 'model', target_port: 'model' },
      ],
    },
  },
  {
    id: 'fred-treasury-10y',
    module: 'F01',
    title: 'FRED en vivo: tasa del Tesoro 10 años',
    category: 'Finanzas',
    description: 'Descarga en vivo la serie DGS10 de la Reserva Federal de St. Louis, evalúa raíz unitaria (ADF) y ajusta un pronóstico AR(1).',
    tools: ['FRED (DGS10)', 'Serie temporal', 'Raíz unitaria (ADF)', 'AR(1)'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'F01 · Tasa del Tesoro 10 años (FRED)',
      nodes: [
        { id: 'fred', type: 'fred', node_version: '1.0.0', label: 'FRED DGS10', parameters: { series: 'DGS10', frequency: 'annual', start: 2000, end: 2025 }, position: { x: 40, y: 155 }, visible: true },
        { id: 'tp', type: 'time_plot', node_version: '1.0.0', label: 'Evolución DGS10', parameters: { time_col: 'periodo', value_col: 'valor', title: 'Rendimiento del Tesoro a 10 años (%)', x_label: 'Año', y_label: '%' }, position: { x: 360, y: 35 }, visible: true },
        { id: 'adf', type: 'unit_root', node_version: '1.0.0', label: 'Raíz unitaria ADF', parameters: { column: 'valor' }, position: { x: 360, y: 195 }, visible: true },
        { id: 'ar', type: 'arima', node_version: '1.0.0', label: 'AR(1) / Pronóstico', parameters: { column: 'valor', p: 1, horizon: 4 }, position: { x: 360, y: 345 }, visible: true },
      ],
      edges: [
        { id: 'e1', source: 'fred', target: 'tp', source_port: 'data', target_port: 'data' },
        { id: 'e2', source: 'fred', target: 'adf', source_port: 'data', target_port: 'data' },
        { id: 'e3', source: 'fred', target: 'ar', source_port: 'data', target_port: 'data' },
      ],
    },
  },
  {
    id: 'csv-matrix-wald-predict',
    module: 'M01',
    title: 'CSV · MCO matricial, Wald Test y Predicción',
    category: 'Regresión',
    description: 'Ejemplo completo sobre una tabla CSV de consumo, ingreso, riqueza y tasa de interés: estima Y = Xβ + u por vía matricial con estadísticos t y F, contrasta hipótesis lineales con Wald Test y calcula ŷ₀ con IC e IP.',
    tools: ['CSV', 'MCO matricial (Y = Xβ + u)', 'Wald Test', 'Predicción'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'M01 · CSV, MCO matricial, Wald Test y Predicción',
      nodes: [
        {
          id: 'csv_data',
          type: 'csv',
          node_version: '1.0.0',
          label: 'CSV Consumo y macro',
          parameters: {
            name: 'Consumo hogares (CSV)',
            csv_text: [
              'consumo,ingreso,riqueza,tasa',
              '24.2,30.0,85.0,6.5',
              '27.8,34.0,92.0,6.0',
              '31.5,38.5,104.0,5.8',
              '30.1,39.0,96.0,6.8',
              '35.4,44.0,115.0,5.2',
              '38.9,48.5,126.0,4.9',
              '37.2,50.0,118.0,6.1',
              '42.6,54.0,138.0,4.5',
              '45.1,58.0,145.0,4.2',
              '44.0,59.5,140.0,5.4',
              '49.3,64.0,158.0,3.9',
              '52.8,68.5,169.0,3.7',
              '51.2,70.0,162.0,4.8',
              '56.5,74.5,180.0,3.5',
              '59.4,78.0,192.0,3.3',
              '57.9,80.0,185.0,4.4',
              '63.1,84.0,204.0,3.1',
              '66.7,88.5,216.0,2.9',
              '65.0,90.0,208.0,4.0',
              '70.4,95.0,230.0,2.8',
            ].join('\n'),
          },
          position: { x: 40, y: 165 },
          visible: true,
        },
        {
          id: 'mat_ols',
          type: 'matrix_ols',
          node_version: '1.0.0',
          label: 'MCO matricial (Y = Xβ + u)',
          parameters: {
            y: 'consumo',
            x_cols: 'ingreso,riqueza,tasa',
            include_intercept: 'yes',
            covariance: 'classic',
          },
          position: { x: 350, y: 165 },
          visible: true,
        },
        {
          id: 'wald',
          type: 'wald_test',
          node_version: '1.0.0',
          label: 'Wald Test (H₀: Rβ = q)',
          parameters: {
            restrictions: 'ingreso = 0.6; tasa = 0',
            alpha: 0.05,
          },
          position: { x: 690, y: 75 },
          visible: true,
        },
        {
          id: 'pred',
          type: 'predict',
          node_version: '1.0.0',
          label: 'Predicción (ŷ₀ = x₀′β̂)',
          parameters: {
            values: 'ingreso=65, riqueza=160, tasa=4.0',
            level: 0.95,
          },
          position: { x: 690, y: 265 },
          visible: true,
        },
      ],
      edges: [
        { id: 'e_csv_mat', source: 'csv_data', target: 'mat_ols', source_port: 'data', target_port: 'data' },
        { id: 'e_mat_wald', source: 'mat_ols', target: 'wald', source_port: 'model', target_port: 'model' },
        { id: 'e_mat_pred', source: 'mat_ols', target: 'pred', source_port: 'model', target_port: 'model' },
      ],
      lesson: {
        module: 'M01',
        title: 'Regresión matricial, prueba de Wald y predicción',
        objective: 'Estimar Y = Xβ + u desde un CSV, auditar estadísticos t y F, contrastar restricciones lineales H₀: Rβ = q y generar pronósticos ŷ₀ con IC e IP al 95%.',
        references: ['B03', 'B04', 'B09', 'B10'],
        steps: [
          {
            node_id: 'csv_data',
            title: 'Cargar tabla CSV',
            instruction: 'Revisa las 20 observaciones de consumo, ingreso, riqueza y tasa de interés.',
            expected: '4 columnas numéricas sin valores faltantes.',
            question: '¿Qué signos esperas para ingreso, riqueza y tasa de interés al explicar el consumo?',
          },
          {
            node_id: 'mat_ols',
            title: 'Estimar β̂ = (X′X)⁻¹X′Y',
            instruction: 'Inspecciona las matrices X, Y, X′X, (X′X)⁻¹, X′Y, β̂, los estadísticos t individuales y la tabla ANOVA con F global.',
            expected: 'max|X′û| ≈ 0, tr(H) = 4 y F global significativo al 5%.',
            question: '¿Qué indica un estadístico F global significativo frente a un t individual no significativo?',
          },
          {
            node_id: 'wald',
            title: 'Contrastar H₀ con Wald Test',
            instruction: 'Evalúa conjuntamente H₀: ingreso = 0.6 y tasa = 0 observando R, q, W (χ²) y F.',
            expected: 'Decisión clara al 5% con p-valores para χ²(2) y F(2, 16).',
            question: '¿Cómo cambia la conclusión si modificas la restricción a "ingreso + riqueza = 0.7"?',
          },
          {
            node_id: 'pred',
            title: 'Predecir escenario x₀',
            instruction: 'Calcula ŷ₀ para ingreso=65, riqueza=160 y tasa=4.0 comparando el IC de la media frente al IP individual.',
            expected: 'IC contenido dentro del IP y verificación de interpolación dentro del rango muestral.',
            question: '¿Por qué el intervalo de predicción individual (IP) es siempre más ancho que el IC de la media esperada?',
          },
        ],
      },
    },
  },
  {
    id: 'game-theory-models',
    module: 'TJ01',
    title: 'Teoría de Juegos · Nash, Oligopolio y Dinámica Evolutiva',
    category: 'Teoría de Juegos',
    description: 'Explora los principales modelos matemáticos de teoría de juegos en paralelo: Equilibrio de Nash 2×2, Cournot vs Stackelberg, y Dinámica de Replicador (ESS).',
    tools: ['game_theory'],
    project: {
      schema_version: '1.0.0',
      app_version: APP_VERSION,
      title: 'Teoría de Juegos · Modelos principales',
      nodes: [
        {
          id: 'gt_nash',
          type: 'game_theory',
          node_version: '1.0.0',
          label: 'Equilibrio de Nash (2×2)',
          parameters: { model: 'nash_2x2', nash_preset: 'prisoner', r1_label: 'Cooperar', r2_label: 'Delatar', c1_label: 'Cooperar', c2_label: 'Delatar', u1_00: 3, u2_00: 3, u1_01: 0, u2_01: 5, u1_10: 5, u2_10: 0, u1_11: 1, u2_11: 1 },
          position: { x: 60, y: 80 },
          visible: true,
        },
        {
          id: 'gt_cournot',
          type: 'game_theory',
          node_version: '1.0.0',
          label: 'Duopolio de Cournot',
          parameters: { model: 'cournot', a: 100, b: 1, c1: 10, c2: 10 },
          position: { x: 350, y: 80 },
          visible: true,
        },
        {
          id: 'gt_stackelberg',
          type: 'game_theory',
          node_version: '1.0.0',
          label: 'Liderazgo de Stackelberg',
          parameters: { model: 'stackelberg', a: 100, b: 1, c1: 10, c2: 10 },
          position: { x: 60, y: 240 },
          visible: true,
        },
        {
          id: 'gt_replicator',
          type: 'game_theory',
          node_version: '1.0.0',
          label: 'Dinámica de Replicador (ESS)',
          parameters: { model: 'replicator', rep_preset: 'hawk_dove', rep_s1: 'Halcón', rep_s2: 'Paloma', rep_a: 0, rep_b: 5, rep_c: 1, rep_d: 3, rep_x0: 0.25, rep_T: 8 },
          position: { x: 350, y: 240 },
          visible: true,
        },
      ],
      edges: [],
      lesson: {
        module: 'TJ01',
        title: 'Modelos matemáticos aplicados a la Teoría de Juegos',
        objective: 'Comparar equilibrios estratégicos en juegos estáticos 2×2, oligopolios simultáneos y secuenciales, y dinámicas poblacionales evolutivas.',
        references: ['TJ01', 'TJ02', 'TJ03'],
        steps: [
          {
            node_id: 'gt_nash',
            title: 'Equilibrio de Nash y eficiencia de Pareto',
            instruction: 'Analiza el Dilema del Prisionero y cambia la plantilla a Halcón–Paloma o Caza del Ciervo para observar equilibrios mixtos.',
            expected: '(Delatar, Delatar) es único equilibrio de Nash puro pero no es óptimo de Pareto.',
            question: '¿Qué cambia en la correspondencia de mejores respuestas cuando pasas a Batalla de los Sexos?',
          },
          {
            node_id: 'gt_cournot',
            title: 'Competencia simultánea en cantidades',
            instruction: 'Observa la intersección de R₁(q₂) y R₂(q₁) y compara Cournot frente a competencia perfecta y cártel.',
            expected: 'q₁* = q₂* = 30, Q* = 60, P* = 40, π₁* = π₂* = 900.',
            question: '¿Qué ocurre con el beneficio de la empresa 1 si su costo marginal c₁ aumenta a 20?',
          },
          {
            node_id: 'gt_stackelberg',
            title: 'Ventaja del primer jugador (SPNE)',
            instruction: 'Compara el punto de tangencia entre la curva de isobeneficio del líder y la reacción de la seguidora.',
            expected: 'q₁ˢ = 45, q₂ˢ = 22.5, π₁ˢ = 1012.5 > 900 (Cournot).',
            question: '¿Por qué el compromiso secuencial permite al líder capturar más beneficio que en Cournot?',
          },
          {
            node_id: 'gt_replicator',
            title: 'Estabilidad evolutiva (ESS)',
            instruction: 'Revisa la línea de fase ẋ(x) y la convergencia de x(t) hacia el equilibrio polimórfico.',
            expected: 'Equilibrio interior estable (ESS) en x* = 2/3 ≈ 66.7% Halcón.',
            question: '¿Qué ocurre con las cuencas de atracción si seleccionas Caza del Ciervo?',
          },
        ],
      },
    },
  },
  ...TA_PRESETS,
  ...ML_PRESETS,
  ...FINANCIAL_PRESETS,
  ...QUANT_PRESETS,
  ...DL_PRESETS,
  ...RL_PRESETS,
  ...BIAS_VARIANCE_PRESETS,
];


for (const raw of lessons) {
  const project = raw as unknown as Project;
  project.app_version = APP_VERSION;
  project.nodes = project.nodes.map(node => {
    const def = NODE_CATALOG[node.type];
    return {...node, visible:true, label:def.label, parameters:{...def.defaults,...node.parameters}};
  });
  EXAMPLE_PROJECTS.push({
    id:'ia-'+raw.lesson.module, module:raw.lesson.module, title:raw.lesson.title,
    category:'Quantlabs IA', description:raw.lesson.objective,
    tools:project.nodes.map(n=>n.label ?? n.type), project
  });
}
