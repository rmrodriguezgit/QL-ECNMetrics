import type { GameTheoryResult } from './gameTheory';
import type { TechnicalAnalysisResult } from './taIndicators';
import type { MLPipelineResult, MLPipelineState } from './mlEngine';
import type { MultiTickerResult } from './multiTicker';
import type { PortfolioOptResult } from './portfolio';
import type { GarchResult, SarimaxResult, VarCointResult } from './econometricsSuite';
import type { MonteCarloResult, RiskMetricsResult, StatTestsResult } from './riskMetrics';
import type { EvalResult, NNArchitectureResult, NNNetworkSpec, NNTrainResult } from './neuralNet';
import type { RLTabularResult } from './rlTabular';
import type {
  BVArrayArtifact,
  BVEvalResult,
  BVModelArtifact,
  BVSeriesArtifact,
  BVSplitArtifact,
  BVVizResult,
} from './biasVariance';

export type NodeCategory =
  | 'Fuentes de datos'
  | 'Exploración'
  | 'Transformaciones'
  | 'Rendimientos'
  | 'Tendencia'
  | 'Momentum y Volatilidad'
  | 'Volumen y Velas'
  | 'Portafolio y Riesgo'
  | 'Series y Volatilidad'
  | 'ML · DL · RL · QL'
  | 'Econometría & Aprendizaje'
  | 'Modelos'
  | 'Teoría de Juegos'
  | 'Diagnósticos'
  | 'Salidas';

export type PortType =
  | 'Dataset'
  | 'FittedModel'
  | 'Result'
  | 'Split'
  | 'MLPipeline'
  | 'Network'
  | 'MultiTicker'
  | 'Portfolio'
  | 'BVSeries'
  | 'BVArray'
  | 'BVSplit'
  | 'BVModel';

export type NodeKind =
  | 'simulate'
  | 'synthetic'
  | 'random_gen'
  | 'csv'
  | 'worldbank'
  | 'fred'
  | 'yfinance'
  | 'ohlcv'
  | 'wooldridge'
  | 'describe'
  | 'scatter'
  | 'histogram'
  | 'time_plot'
  | 'boxplot'
  | 'correlation'
  | 'covariance_matrix'
  | 'mean_ci'
  | 'log'
  | 'difference'
  | 'lag'
  | 'growth'
  | 'standardize'
  | 'polynomial'
  | 'impute_mean'
  | 'join_series'
  | 'split'
  | 'simple_return'
  | 'log_return'
  | 'cumulative_return'
  | 'cumulative_log_return'
  | 'sma'
  | 'ema'
  | 'ma_crossover'
  | 'rsi'
  | 'macd'
  | 'bollinger_bands'
  | 'vwap'
  | 'volume_indicators'
  | 'candlestick_patterns'
  | 'ols'
  | 'multiple_ols'
  | 'matrix_ols'
  | 'robust'
  | 'logit'
  | 'iv2sls'
  | 'pca'
  | 'kmeans'
  | 'arima'
  | 'normality'
  | 'residual_normality'
  | 'diagnostics'
  | 'acf'
  | 'unit_root'
  | 'paired_test'
  | 'wald_test'
  | 'predict'
  | 'compare_models'
  | 'game_theory'
  | 'ml_input'
  | 'ml_hidden'
  | 'ml_output'
  | 'ml_optimizer'
  | 'ml_classical'
  | 'rl_agent'
  | 'ql_model'
  | 'ml_evaluator'
  | 'multi_ticker'
  | 'portfolio_opt'
  | 'sarimax_model'
  | 'garch_model'
  | 'var_coint'
  | 'risk_metrics'
  | 'stat_tests'
  | 'monte_carlo'
  | 'nn_input'
  | 'nn_layer'
  | 'nn_output'
  | 'nn_train'
  | 'evaluate'
  | 'data_yahoo_resample'
  | 'feature_grid_center'
  | 'split_tr_va_te'
  | 'model_ols_polynomial'
  | 'model_ridge_polynomial'
  | 'model_dnn_sequential'
  | 'eval_bias_variance'
  | 'viz_econometric_canvas'
  | 'report';

export type ParamValue = string | number;
export type NodeParams = Record<string, ParamValue>;

export interface ProjectNode {
  id: string;
  type: NodeKind;
  node_version: '1.0.0';
  label?: string;
  parameters: NodeParams;
  position: { x: number; y: number };
  visible?: boolean;
}

export interface ProjectEdge {
  id: string;
  source: string;
  target: string;
  source_port: string;
  target_port: string;
}

export interface LessonStep {
  node_id: string;
  title: string;
  instruction: string;
  expected: string;
  question: string;
}

export interface Lesson {
  module: string;
  title: string;
  objective: string;
  missing_tools?: string[];
  references: string[];
  steps: LessonStep[];
}

export interface MethodNote {
  title: string;
  objective: string;
  formula?: string;
  warnings: string[];
}

export interface Project {
  schema_version: '1.0.0';
  app_version: string;
  title: string;
  nodes: ProjectNode[];
  edges: ProjectEdge[];
  lesson?: Lesson;
  methodNote?: MethodNote;
}

export interface SavedProjectRecord {
  id: string;
  title: string;
  updatedAt: string;
  deletedAt?: string;
  project: Project;
}

export interface ToolParamSchema {
  key: string;
  label: string;
  type: 'number' | 'text' | 'select' | 'column' | 'columns' | 'color' | 'textarea';
  options?: { value: string; label: string }[];
  min?: number;
  max?: number;
  step?: number;
  placeholder?: string;
  help?: string;
}

export interface ToolDefinition {
  kind: NodeKind;
  label: string;
  detail: string;
  category: NodeCategory;
  accent: 'emerald' | 'blue' | 'violet' | 'amber';
  references: string[];
  explanation: string;
  defaults: NodeParams;
  inputs: Record<string, PortType>;
  outputs: Record<string, PortType>;
  params: ToolParamSchema[];
}

export interface DataRow {
  [col: string]: number | string | null;
}

export interface Dataset {
  name: string;
  source: string;
  columns: string[];
  numericColumns: string[];
  rows: DataRow[];
  meta?: Record<string, string | number>;
}

export interface CoefficientRow {
  term: string;
  estimate: number;
  stdError: number;
  tStat: number;
  pValue: number;
  ciLow: number;
  ciHigh: number;
  vif?: number;
}

export interface RegressionResult {
  kind: 'ols' | 'multiple_ols' | 'robust' | 'iv2sls' | 'logit';
  yCol: string;
  xCols: string[];
  covariance: string;
  n: number;
  k: number;
  dfResid: number;
  coefficients: CoefficientRow[];
  r2: number;
  adjR2: number;
  fStat: number | null;
  fPValue: number | null;
  rmse: number;
  ssr: number;
  sst: number;
  aic: number;
  bic: number;
  durbinWatson: number | null;
  logLik?: number;
  accuracy?: number;
  firstStageF?: number | null;
  instrumentCols?: string[];
  endogenousCol?: string;
  residuals: number[];
  fitted: number[];
  actual: number[];
  xMatrix?: number[][];
  leverage?: number[];
  covMatrix?: number[][];
  xtxInv?: number[][];
  formulaPopulation: string;
  formulaFitted: string;
  showGoodnessOfFit?: boolean;
  notes?: string[];
}

export interface MatrixOLSResult {
  model: RegressionResult;
  includeIntercept: boolean;
  termNames: string[];
  n: number;
  k: number;
  droppedRows: number;
  yVector: number[];
  xMatrix: number[][];
  xtx: number[][];
  xty: number[];
  xtxInv: number[][];
  beta: number[];
  covMatrix: number[][];
  detXTX: number;
  conditionNumber: number | null;
  s2: number;
  src: number;
  sec: number;
  stc: number;
  orthogonalityMax: number;
  hatTrace: number;
  tCrit: number;
  fCrit: number | null;
  dfModel: number;
}

export interface WaldTestResult {
  modelLabel: string;
  yCol: string;
  termNames: string[];
  restrictionsRaw: string[];
  isJointDefault: boolean;
  R: number[][];
  q: number[];
  rbMinusQ: number[];
  rVarRt: number[][];
  m: number; // number of restrictions
  n: number;
  k: number;
  dfResid: number;
  alpha: number;
  waldChi2: number;
  chi2Crit: number;
  chi2PValue: number;
  rejectChi2: boolean;
  fStat: number;
  fCrit: number;
  fPValue: number;
  rejectF: boolean;
  covariance: string;
  interpretation: string;
}

export interface PredictBreakdownRow {
  term: string;
  value: number;
  coef: number;
  contribution: number;
  sampleMin: number | null;
  sampleMean: number | null;
  sampleMax: number | null;
  isDefaultMean: boolean;
  extrapolated: boolean;
}

export interface PredictSamplePoint {
  fitted: number;
  actual: number;
  ciLow: number;
  ciHigh: number;
  piLow: number;
  piHigh: number;
}

export interface PredictResult {
  modelLabel: string;
  yCol: string;
  includeIntercept: boolean;
  level: number;
  tCrit: number;
  dfResid: number;
  yHat: number;
  seMean: number;
  sePred: number;
  ciLow: number;
  ciHigh: number;
  piLow: number;
  piHigh: number;
  s2: number;
  leverage0: number | null;
  maxSampleLeverage: number | null;
  hasExtrapolation: boolean;
  x0Vector: number[];
  termNames: string[];
  breakdown: PredictBreakdownRow[];
  samplePoints: PredictSamplePoint[];
  formulaEvaluated: string;
  interpretation: string;
}

export interface DescribeColumnStat {
  column: string;
  n: number;
  missing: number;
  mean: number;
  std: number;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  iqr: number;
  skewness: number;
  kurtosis: number;
}

export interface BoxplotResult {
  column: string;
  title: string;
  yLabel: string;
  color: string;
  n: number;
  missing: number;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  iqr: number;
  lowerFence: number;
  upperFence: number;
  lowerWhisker: number;
  upperWhisker: number;
  outliers: number[];
  mean: number;
  replacement?: {
    operator: string;
    threshold: number;
    replacedCount: number;
    originalMean: number;
  };
}

export interface HistogramResult {
  column: string;
  bins: { x0: number; x1: number; count: number; density: number }[];
  n: number;
  missing: number;
  mean: number;
  std: number;
}

export interface ScatterResult {
  xCol: string;
  yCol: string;
  title: string;
  points: { x: number; y: number; label?: string }[];
  slope: number;
  intercept: number;
  r2: number;
  corr: number;
  n: number;
  missing: number;
}

export interface TimePlotResult {
  timeCol: string;
  valueCol: string;
  title: string;
  xLabel: string;
  yLabel: string;
  color: string;
  showLegend: boolean;
  series: { label: string; x: number; y: number }[];
  n: number;
  missing: number;
}

export interface MatrixResult {
  kind: 'correlation' | 'covariance';
  columns: string[];
  values: number[][];
  n: number;
}

export interface NormalityColumnResult {
  column: string;
  n: number;
  missing: number;
  mean: number;
  std: number;
  skewness: number;
  excessKurtosis: number;
  jarqueBera: number;
  jbPValue: number;
  shapiroW: number;
  shapiroPValue: number;
  isNormal5pct: boolean;
  qq: { theoretical: number; sample: number }[];
}

export interface DiagnosticsResult {
  modelLabel: string;
  n: number;
  breuschPaganLM: number | null;
  breuschPaganP: number | null;
  durbinWatson: number | null;
  jarqueBera: number;
  jarqueBeraP: number;
  residualMean: number;
  residualStd: number;
  maxVIF: number | null;
  vifs: { term: string; vif: number }[];
  maxLeverage: number | null;
  flags: { severity: 'ok' | 'warn' | 'alert'; title: string; detail: string }[];
}

export interface PCAResult {
  columns: string[];
  n: number;
  components: {
    name: string;
    eigenvalue: number;
    varianceRatio: number;
    cumulativeRatio: number;
    loadings: number[];
  }[];
}

export interface KMeansResult {
  k: number;
  xCol: string;
  yCol: string;
  columns: string[];
  n: number;
  silhouette: number;
  inertia: number;
  centers: number[][];
  counts: number[];
  points: { x: number; y: number; cluster: number }[];
}

export interface ARIMAResult {
  column: string;
  p: number;
  horizon: number;
  n: number;
  intercept: number;
  phi: number[];
  sigma: number;
  aic: number;
  bic: number;
  fitted: number[];
  actual: number[];
  forecast: { step: number; value: number; low95: number; high95: number }[];
  isStationary: boolean;
}

export interface ACFResult {
  column: string;
  n: number;
  maxLag: number;
  lags: { lag: number; value: number; ci: number }[];
}

export interface KPSSResult {
  stat: number;
  critical10pct: number;
  critical5pct: number;
  critical2_5pct: number;
  critical1pct: number;
  pValueApprox: number;
  lags: number;
  stationary5pct: boolean;
}

export interface ADFResult {
  column: string;
  n: number;
  tauStat: number;
  pValueApprox: number;
  gamma: number;
  critical5pct: number;
  stationary5pct: boolean;
  kpss?: KPSSResult;
  jointDiagnosis?: string;
}

export interface MeanCIResult {
  column: string;
  n: number;
  mean: number;
  stdError: number;
  level: number;
  low: number;
  high: number;
  tCrit: number;
}

export interface PairedTestResult {
  colA: string;
  colB: string;
  n: number;
  meanDiff: number;
  stdDiff: number;
  tStat: number;
  pValue: number;
  ciLow: number;
  ciHigh: number;
}

export interface CompareModelsResult {
  models: {
    id: string;
    label: string;
    kind: string;
    n: number;
    k: number;
    r2: number;
    adjR2: number;
    rmse: number;
    aic: number;
    bic: number;
  }[];
}

export interface ReportResult {
  title: string;
  summary: string;
  bullets: string[];
  metrics: { label: string; value: string }[];
}

export type OutputPayload =
  | { type: 'dataset_preview'; dataset: Dataset; transformNote?: string }
  | { type: 'describe'; stats: DescribeColumnStat[]; n: number }
  | { type: 'scatter'; data: ScatterResult }
  | { type: 'histogram'; data: HistogramResult }
  | { type: 'boxplot'; data: BoxplotResult }
  | { type: 'time_plot'; data: TimePlotResult }
  | { type: 'matrix'; data: MatrixResult }
  | { type: 'normality'; columns: NormalityColumnResult[]; sourceName: string }
  | { type: 'regression'; data: RegressionResult }
  | { type: 'matrix_ols'; data: MatrixOLSResult }
  | { type: 'diagnostics'; data: DiagnosticsResult }
  | { type: 'pca'; data: PCAResult }
  | { type: 'kmeans'; data: KMeansResult }
  | { type: 'arima'; data: ARIMAResult }
  | { type: 'acf'; data: ACFResult }
  | { type: 'adf'; data: ADFResult }
  | { type: 'mean_ci'; data: MeanCIResult }
  | { type: 'paired_test'; data: PairedTestResult }
  | { type: 'wald_test'; data: WaldTestResult }
  | { type: 'predict'; data: PredictResult }
  | { type: 'compare_models'; data: CompareModelsResult }
  | { type: 'game_theory'; data: GameTheoryResult }
  | { type: 'technical_analysis'; data: TechnicalAnalysisResult }
  | { type: 'ml_pipeline'; data: MLPipelineResult }
  | { type: 'multi_ticker'; data: MultiTickerResult }
  | { type: 'portfolio_opt'; data: PortfolioOptResult }
  | { type: 'sarimax_model'; data: SarimaxResult }
  | { type: 'garch_model'; data: GarchResult }
  | { type: 'var_coint'; data: VarCointResult }
  | { type: 'risk_metrics'; data: RiskMetricsResult }
  | { type: 'stat_tests'; data: StatTestsResult }
  | { type: 'monte_carlo'; data: MonteCarloResult }
  | { type: 'nn_architecture'; data: NNArchitectureResult }
  | { type: 'nn_train'; data: NNTrainResult }
  | { type: 'evaluate'; data: EvalResult }
  | { type: 'rl_tabular'; data: RLTabularResult }
  | { type: 'bv_series'; data: BVSeriesArtifact }
  | { type: 'bv_array'; data: BVArrayArtifact }
  | { type: 'bv_split'; data: BVSplitArtifact }
  | { type: 'bv_model'; data: BVModelArtifact }
  | { type: 'bv_eval'; data: BVEvalResult }
  | { type: 'bv_viz'; data: BVVizResult }
  | { type: 'report'; data: ReportResult };

export interface NodeExecutionResult {
  nodeId: string;
  status: 'succeeded' | 'failed' | 'skipped';
  output?: OutputPayload;
  datasets?: Record<string, Dataset>;
  model?: RegressionResult;
  mlState?: MLPipelineState;
  nnSpec?: NNNetworkSpec;
  nnTrained?: NNTrainResult;
  evalResult?: EvalResult;
  rlTabular?: RLTabularResult;
  multiTicker?: MultiTickerResult;
  portfolio?: PortfolioOptResult;
  bvSeries?: BVSeriesArtifact;
  bvArray?: BVArrayArtifact;
  bvSplit?: BVSplitArtifact;
  bvModel?: BVModelArtifact;
  bvEval?: BVEvalResult;
  shape?: string;
  error?: string;
  message?: string;
  durationMs?: number;
}

export interface ExecutionRun {
  runId: string;
  timestamp: string;
  status: 'succeeded' | 'partial' | 'failed';
  nodes: Record<string, NodeExecutionResult>;
}

export interface WorldBankCountry {
  id: string;
  iso2: string;
  name: string;
  region: string;
}

export interface AIInterpretResponse {
  summary: string;
  findings: string[];
  assumptions: string[];
  risks: string[];
  nextSteps: string[];
  rawText?: string;
  engine?: 'gemini' | 'rules';
  model?: string | null;
  fallbackReason?: string | null;
}

export interface BrainSource {
  id: string;
  kind: 'tool' | 'concept' | 'module' | 'example';
  title: string;
  snippet?: string;
}

export type BrainAction =
  | { type: 'add_tool'; kind: NodeKind; label: string }
  | { type: 'open_example'; id: string; label: string };

export interface BrainAskResponse {
  question: string;
  answer: string;
  engine: 'gemini' | 'rules';
  model: string | null;
  fallbackReason: string | null;
  sources: BrainSource[];
  actions: BrainAction[];
  followUp: string[];
}

export interface BrainBlueprintStep {
  nodeId: string;
  tool: NodeKind;
  label: string;
  purpose: string;
  status?: 'succeeded' | 'failed' | 'skipped';
  error?: string;
}

export interface BrainPlanResponse {
  blueprintId: string;
  prompt: string;
  engine: 'gemini' | 'rules';
  model: string | null;
  fallbackReason: string | null;
  project: Project;
  steps: BrainBlueprintStep[];
  notes: string[];
  dropped: { tool: string; reason: string }[];
  sources: BrainSource[];
  domain?: string;
  extractedParams?: Record<string, string>;
  trace?: string[];
  repaired?: boolean;
  repairCount?: number;
}

export interface BrainHistoryItem {
  id: string;
  prompt: string;
  title: string;
  engine: 'gemini' | 'rules';
  createdAt: string;
  nodeTypes: NodeKind[];
  feedback?: 'up' | 'down' | null;
  project: Project;
}

export interface RepairChange {
  nodeId: string;
  label: string;
  field: string;
  before: unknown;
  after: unknown;
  reason: string;
}

export interface RepairUnresolved {
  nodeId: string | null;
  label: string;
  message: string;
}

export interface RepairResult {
  project: Project;
  changes: RepairChange[];
  unresolved: RepairUnresolved[];
  status: 'succeeded' | 'partial' | 'failed';
  nodes: Record<string, 'succeeded' | 'failed' | 'skipped'>;
  executed: boolean;
}
