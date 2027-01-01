import assert from 'node:assert/strict';
import test from 'node:test';
import { buildGroundedAnswer, buildRuleBlueprint, retrieveCards } from './brain';
import { NODE_CATALOG } from './catalog';
import { buildRuleInterpretation } from './interpret';
import { repairProject } from './repair';
import { executeProject } from './runner';
import { Project } from './types';

test('retrieveCards pulls real glossary definitions from QL-EconometricsIA', () => {
  const hits = retrieveCards('¿Qué es ARIMA?', undefined, 5);
  assert.ok(hits.length > 0, 'expected retrieval hits');
  assert.ok(
    hits.some((h) => h.kind === 'concept' || h.toolKind === 'arima'),
    'expected ARIMA concept or tool card'
  );
});

test('buildGroundedAnswer cites sources and suggests actions', () => {
  const answer = buildGroundedAnswer('¿Qué herramienta uso para regresión OLS?');
  assert.equal(answer.engine, 'rules');
  assert.ok(answer.sources.length > 0);
  assert.ok(answer.answer.length > 20);
  assert.ok(answer.actions.some((a) => a.type === 'add_tool'));
});

test('buildRuleBlueprint generates valid executable OLS blueprint', async () => {
  const plan = buildRuleBlueprint(
    'Estima cómo el ingreso explica el consumo con MCO robusto, revisa heterocedasticidad y normalidad'
  );
  assert.ok(plan.project.nodes.length >= 4);
  assert.ok(plan.project.edges.length >= 3);
  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded');
});

test('buildRuleBlueprint selects FRED live source for DGS10 prompt', () => {
  const plan = buildRuleBlueprint('Analiza la tasa del Tesoro a 10 años DGS10 de FRED con raíz unitaria');
  assert.equal(plan.project.nodes[0].type, 'fred');
  assert.equal(plan.project.nodes[0].parameters.series, 'DGS10');
});

test('buildRuleBlueprint selects wage1 multiple OLS for salary prompt', async () => {
  const plan = buildRuleBlueprint('Con wage1 estima una regresión múltiple del salario y audita VIF');
  assert.ok(plan.project.nodes.some((n) => n.type === 'wooldridge'));
  assert.ok(plan.project.nodes.some((n) => n.type === 'multiple_ols'));
  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded');
});

test('repairProject fixes genuinely failing nodes (empty FRED series & invalid bounds)', async () => {
  const broken: Project = {
    schema_version: '1.0.0',
    app_version: '0.47.0',
    title: 'Flujo roto',
    nodes: [
      {
        id: 'fred',
        type: 'fred',
        node_version: '1.0.0',
        label: 'FRED sin clave',
        parameters: { series: '', frequency: 'annual', start: 2000, end: 2025 },
        position: { x: 0, y: 0 },
      },
      {
        id: 'sim',
        type: 'simulate',
        node_version: '1.0.0',
        label: 'Simulación con n inválido',
        parameters: { n: 2, seed: 1, intercept: 10, slope: 0.5, noise: 5 },
        position: { x: 0, y: 150 },
      },
    ],
    edges: [],
  };
  assert.ok(NODE_CATALOG.fred);
  const result = await repairProject(broken, async (p) => {
    const fredNode = p.nodes.find((n) => n.id === 'fred')!;
    const simNode = p.nodes.find((n) => n.id === 'sim')!;
    const fredOk = Boolean(String(fredNode.parameters.series ?? '').trim());
    const simOk = Number(simNode.parameters.n) >= 15;
    return {
      runId: 'test',
      timestamp: new Date().toISOString(),
      status: fredOk && simOk ? 'succeeded' : 'failed',
      nodes: {
        fred: { nodeId: 'fred', status: fredOk ? 'succeeded' : 'failed', error: fredOk ? undefined : 'Serie vacía' },
        sim: { nodeId: 'sim', status: simOk ? 'succeeded' : 'failed', error: simOk ? undefined : 'n muy bajo' },
      },
    };
  });
  assert.equal(result.changes.length, 2, 'expected both nodes repaired');
  assert.equal(result.project.nodes[0].parameters.series, 'DGS10');
  assert.equal(result.project.nodes[1].parameters.n, 15);
  assert.equal(result.status, 'succeeded');
});

test('buildRuleInterpretation produces grounded analysis from real OLS output', async () => {
  const plan = buildRuleBlueprint('Estima ingreso y consumo con OLS');
  const run = await executeProject(plan.project);
  const olsNode = plan.project.nodes.find((n) => n.type === 'ols')!;
  const out = run.nodes[olsNode.id].output!;
  const interp = buildRuleInterpretation('Regresión OLS', out, '¿Cómo interpreto el R²?');
  assert.equal(interp.engine, 'rules');
  assert.ok(interp.summary.includes('R² ='));
  assert.ok(interp.findings.some((f) => f.includes('Respuesta sobre ajuste')));
  assert.ok(interp.assumptions.length >= 1);
  assert.ok(interp.nextSteps.length >= 1);
});

test('buildRuleBlueprint constructs and executes Finance/Portfolio/Risk/MC blueprint', async () => {
  const plan = buildRuleBlueprint(
    'Optimiza un portafolio Markowitz con AAPL, MSFT, NVDA y GLD (benchmark SPY) con riesgo VaR/CVaR y Monte Carlo'
  );
  assert.ok(plan.project.nodes.some((n) => n.type === 'multi_ticker'));
  assert.ok(plan.project.nodes.some((n) => n.type === 'portfolio_opt'));
  assert.ok(plan.project.nodes.some((n) => n.type === 'risk_metrics'));
  assert.ok(plan.project.nodes.some((n) => n.type === 'monte_carlo'));
  const mt = plan.project.nodes.find((n) => n.type === 'multi_ticker')!;
  assert.equal(mt.parameters.tickers, 'AAPL,MSFT,NVDA,GLD');
  assert.equal(mt.parameters.benchmark, 'SPY');
  assert.ok(plan.trace && plan.trace.length > 0);
  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded');
});

test('buildRuleBlueprint constructs and executes GARCH volatility blueprint on BTC-USD', async () => {
  const plan = buildRuleBlueprint('Modela la volatilidad de BTC-USD con EGARCH t de Student y pruebas ARCH-LM');
  assert.equal(plan.project.nodes[0].type, 'ohlcv');
  assert.equal(plan.project.nodes[0].parameters.ticker, 'BTC-USD');
  const garch = plan.project.nodes.find((n) => n.type === 'garch_model')!;
  assert.equal(garch.parameters.variant, 'EGARCH');
  assert.equal(garch.parameters.dist, 't');
  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded');
});

test('buildRuleBlueprint constructs and executes SARIMAX with TA exog on SPY', async () => {
  const plan = buildRuleBlueprint('Pronostica SPY con SARIMAX usando RSI y volumen como exógenas 2022-2026');
  const sarimax = plan.project.nodes.find((n) => n.type === 'sarimax_model')!;
  assert.ok(sarimax);
  assert.ok(String(sarimax.parameters.exog_cols).includes('rsi_value'));
  assert.ok(String(sarimax.parameters.exog_cols).includes('vol_ratio'));
  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded');
});

test('buildRuleBlueprint constructs and executes TA custom chain on NVDA', async () => {
  const plan = buildRuleBlueprint('Análisis técnico de NVDA con RSI, MACD y Bollinger 2023-2026');
  assert.equal(plan.project.nodes[0].parameters.ticker, 'NVDA');
  assert.ok(plan.project.nodes.some((n) => n.type === 'rsi'));
  assert.ok(plan.project.nodes.some((n) => n.type === 'macd'));
  assert.ok(plan.project.nodes.some((n) => n.type === 'bollinger_bands'));
  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded');
});

test('buildRuleBlueprint constructs and executes RL market blueprint on QQQ', async () => {
  const plan = buildRuleBlueprint('Construye un agente RL con Q-learning y SARSA sobre QQQ (5 pb y 50 pb) 2020-2026');
  assert.equal(plan.project.nodes[0].type, 'ohlcv');
  assert.equal(plan.project.nodes[0].parameters.ticker, 'QQQ');
  assert.equal(plan.project.nodes.filter((n) => n.type === 'rl_agent').length, 3);
  assert.ok(plan.project.nodes.some((n) => n.type === 'report'));
  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded');
});

test('buildRuleBlueprint constructs and executes modular DL vs Logit and LSTM pipeline', async () => {
  const dlCls = buildRuleBlueprint('Construye una red multicapa capa por capa para clasificación binaria frente a Logit');
  assert.ok(dlCls.project.nodes.some((n) => n.type === 'nn_input'));
  assert.ok(dlCls.project.nodes.some((n) => n.type === 'nn_train'));
  assert.ok(dlCls.project.nodes.some((n) => n.type === 'logit'));
  const runCls = await executeProject(dlCls.project);
  assert.equal(runCls.status, 'succeeded');

  const dlLstm = buildRuleBlueprint('Deep Learning LSTM para predecir SPY con 20 épocas');
  const h1 = dlLstm.project.nodes.find((n) => n.type === 'ml_hidden')!;
  assert.equal(h1.parameters.layer_type, 'LSTM');
  const runLstm = await executeProject(dlLstm.project);
  assert.equal(runLstm.status, 'succeeded');
});

test('buildRuleBlueprint constructs and executes QL quantile_reg P05/P50/P95 and ML RandomForest', async () => {
  const ql = buildRuleBlueprint('Modelo QL de regresión cuantílica P05/P50/P95 sobre NVDA con Bollinger y RSI');
  const qlNode = ql.project.nodes.find((n) => n.type === 'ql_model')!;
  assert.equal(qlNode.parameters.q_low, 0.05);
  assert.equal(qlNode.parameters.q_mid, 0.5);
  assert.equal(qlNode.parameters.q_high, 0.95);
  const runQl = await executeProject(ql.project);
  assert.equal(runQl.status, 'succeeded');

  const ml = buildRuleBlueprint('Predice SPY con Machine Learning Random Forest comparado contra Ridge');
  const mlNode = ml.project.nodes.find((n) => n.type === 'ml_classical')!;
  assert.equal(mlNode.parameters.model, 'random_forest');
  const runMl = await executeProject(ml.project);
  assert.equal(runMl.status, 'succeeded');
});

test('buildRuleBlueprint constructs and executes Game Theory and Matrix OLS/Wald', async () => {
  const gt = buildRuleBlueprint('Resuelve un duopolio de Stackelberg en teoría de juegos');
  assert.equal(gt.project.nodes[0].type, 'game_theory');
  assert.equal(gt.project.nodes[0].parameters.model, 'stackelberg');
  const runGt = await executeProject(gt.project);
  assert.equal(runGt.status, 'succeeded');

  const mat = buildRuleBlueprint('MCO matricial con prueba de Wald y predicción');
  assert.ok(mat.project.nodes.some((n) => n.type === 'matrix_ols'));
  assert.ok(mat.project.nodes.some((n) => n.type === 'wald_test'));
  assert.ok(mat.project.nodes.some((n) => n.type === 'predict'));
  const runMat = await executeProject(mat.project);
  assert.equal(runMat.status, 'succeeded');
});
