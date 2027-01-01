import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeBinaryClassificationMetrics,
  computeRegressionMetrics,
  diagnoseFit,
  fitScaler,
  transformWithScaler,
} from './mlMetrics';
import {
  computeEvaluatorNode,
  computeHiddenLayerNode,
  computeInputNode,
  computeMLClassicalNode,
  computeOptimizerNode,
  computeOutputNode,
  computeQLModelNode,
  computeRLTradingNode,
} from './mlEngine';
import { generateSyntheticOHLCV, computeTechnicalIndicator } from './taIndicators';
import { ML_PRESETS } from './mlPresets';
import { executeProject } from './runner';

test('MAE/MSA, MSE, RMSE and R² formulas match exact analytical values', () => {
  const yTrue = [10, 20, 30, 40];
  const yPred = [12, 18, 33, 37];
  // Errors: -2, +2, -3, +3 => |e|=[2,2,3,3] MAE=2.5; e²=[4,4,9,9] MSE=6.5; RMSE=sqrt(6.5)
  // meanY=25, SST=225+25+25+225=500, SSE=26 => R²=1-26/500=0.948
  const m = computeRegressionMetrics(yTrue, yPred, 1);
  assert.equal(m.n, 4);
  assert.ok(Math.abs(m.mae - 2.5) < 1e-12);
  assert.ok(Math.abs(m.mse - 6.5) < 1e-12);
  assert.ok(Math.abs(m.rmse - Math.sqrt(6.5)) < 1e-12);
  assert.ok(Math.abs(m.r2 - 0.948) < 1e-12);
});

test('Scaler fits strictly on TR without leaking VA/TE extreme values', () => {
  const Xtr = [[10], [20], [30]];
  const Xva = [[1000]];
  const Xte = [[5000]];

  const scaler = fitScaler(Xtr, 'StandardScaler');
  assert.equal(scaler.fitRowCount, 3);
  assert.equal(scaler.means[0], 20); // Must NOT be shifted by 1000 or 5000!

  const trScaled = transformWithScaler(Xtr, scaler);
  const trMean = trScaled.reduce((a, r) => a + r[0], 0) / trScaled.length;
  assert.ok(Math.abs(trMean) < 1e-12);

  const vaScaled = transformWithScaler(Xva, scaler);
  assert.ok(vaScaled[0][0] > 50); // Extreme VA value stays far above TR mean

  const teScaled = transformWithScaler(Xte, scaler);
  assert.ok(teScaled[0][0] > vaScaled[0][0]);

  // Verify MinMax, Robust, Quantile scalers never leak TR stats
  for (const kind of ['MinMaxScaler', 'RobustScaler', 'QuantileTransformer'] as const) {
    const s = fitScaler(Xtr, kind);
    assert.equal(s.fitRowCount, 3);
    const out = transformWithScaler(Xte, s);
    assert.ok(Number.isFinite(out[0][0]));
  }
});

test('Overfitting, Underfitting, and Good-Fit diagnostic states trigger accurately', () => {
  const overfit = diagnoseFit(
    { task: 'regression', regression: { n: 100, mae: 0.01, mse: 0.0001, rmse: 0.01, r2: 0.92, adjR2: 0.9, directionalAccuracy: 0.9, sharpeRatio: 2.5 } },
    { task: 'regression', regression: { n: 40, mae: 0.05, mse: 0.0025, rmse: 0.05, r2: 0.1, adjR2: 0.05, directionalAccuracy: 0.52, sharpeRatio: 0.1 } },
    null
  );
  assert.equal(overfit.status, 'overfitting');
  assert.ok(overfit.recommendations.length > 0);

  const underfit = diagnoseFit(
    { task: 'regression', regression: { n: 100, mae: 0.1, mse: 0.01, rmse: 0.1, r2: -0.05, adjR2: -0.1, directionalAccuracy: 0.48, sharpeRatio: -0.2 } },
    { task: 'regression', regression: { n: 40, mae: 0.105, mse: 0.011, rmse: 0.105, r2: -0.08, adjR2: -0.12, directionalAccuracy: 0.47, sharpeRatio: -0.3 } },
    null
  );
  assert.equal(underfit.status, 'underfitting');

  const goodFit = diagnoseFit(
    { task: 'regression', regression: { n: 100, mae: 0.02, mse: 0.0004, rmse: 0.02, r2: 0.55, adjR2: 0.52, directionalAccuracy: 0.72, sharpeRatio: 1.5 } },
    { task: 'regression', regression: { n: 40, mae: 0.021, mse: 0.00044, rmse: 0.021, r2: 0.5, adjR2: 0.47, directionalAccuracy: 0.7, sharpeRatio: 1.3 } },
    null
  );
  assert.equal(goodFit.status, 'good_fit');
});

test('Binary classification metrics compute exact confusion matrix, F1, Log-Loss and ROC-AUC', () => {
  const yTrue = [0, 0, 1, 1];
  const probs = [0.1, 0.4, 0.6, 0.9];
  const c = computeBinaryClassificationMetrics(yTrue, probs, 0.5);
  assert.equal(c.accuracy, 1);
  assert.equal(c.precision, 1);
  assert.equal(c.recall, 1);
  assert.equal(c.f1, 1);
  assert.equal(c.rocAuc, 1);
  assert.deepEqual(c.confusionMatrix, [[2, 0], [0, 2]]);
  assert.ok(c.logLoss < 0.35);
});

test('Modular DL pipeline executes step-by-step (Input -> Hidden -> Output -> Optimizer -> Evaluator)', () => {
  const syn = generateSyntheticOHLCV({ ticker: 'AAPL', n: 180, seed: 303 });
  const rLog = computeTechnicalIndicator('log_return', syn, { column: 'Close', periods: 1 });
  const rsi = computeTechnicalIndicator('rsi', rLog.dataset, { window: 14 });
  const inp = computeInputNode(rsi.dataset, {
    features: 'rsi_value,log_return',
    target: 'log_return',
    target_shift: 'next',
    task: 'classification_bin',
    scaler: 'StandardScaler',
  });
  assert.equal(inp.pipeline.scaler.fitRowCount, inp.pipeline.Xtr.length);

  const h1 = computeHiddenLayerNode(inp.pipeline, 'h1', 'Dense 32', { layer_type: 'Dense', units: '32', activation: 'ReLU', dropout: 0.2, norm: 'LayerNorm' });
  assert.ok(h1.layerInspection && h1.layerInspection.histogram.length === 12);

  const h2 = computeHiddenLayerNode(h1.pipeline, 'h2', 'LSTM 16', { layer_type: 'LSTM', units: '16', activation: 'Tanh' });
  assert.equal(h2.pipeline.hiddenLayers.length, 2);

  const out = computeOutputNode(h2.pipeline, { output_mode: 'classification_bin', activation: 'Sigmoid', optimize_threshold: 'true' });
  const opt = computeOptimizerNode(out.pipeline, { optimizer: 'AdamW', epochs: 12, batch_size: '32', early_stopping: '5', seed: 42 });
  assert.ok(opt.pipeline.lossCurve && opt.pipeline.lossCurve.length > 0);

  const ev = computeEvaluatorNode(opt.pipeline, { overfit_gap_pct: 20 });
  assert.ok(ev.pipeline.diagnostic);
});

test('ML Classical, RL Trading Agent, and QL QuantileRegressor execute cleanly', () => {
  const syn = generateSyntheticOHLCV({ ticker: 'SPY', n: 180, seed: 101 });
  const rLog = computeTechnicalIndicator('log_return', syn, { column: 'Close', periods: 1 });
  const rsi = computeTechnicalIndicator('rsi', rLog.dataset, { window: 14 });
  const inp = computeInputNode(rsi.dataset, {
    features: 'rsi_value,log_return',
    target: 'log_return',
    target_shift: 'next',
    task: 'regression',
    scaler: 'RobustScaler',
  });

  const ml = computeMLClassicalNode(inp.pipeline, { model: 'random_forest', n_estimators: 12, max_depth: 3, compare_baseline: 'ridge' });
  assert.ok(ml.pipeline.baselineTE?.regression);

  const rl = computeRLTradingNode(inp.pipeline, { algorithm: 'PPO', reward_fn: 'diff_sharpe', fee_bps: 5, episodes: 12 });
  assert.ok(rl.pipeline.equityCurve && rl.pipeline.equityCurve.length > 20);

  const ql = computeQLModelNode(inp.pipeline, { model: 'quantile_reg', alpha: 0.25 });
  assert.ok(ql.pipeline.quantileBands && ql.pipeline.quantileBands.length > 20);
});

test('All 4 ML/DL/RL/QL presets execute end-to-end without error', async () => {
  assert.equal(ML_PRESETS.length, 4);
  for (const preset of ML_PRESETS) {
    const run = await executeProject(preset.project);
    for (const node of preset.project.nodes) {
      const res = run.nodes[node.id];
      assert.ok(res, `Preset ${preset.id} missing result for ${node.id}`);
      assert.equal(res.status, 'succeeded', `Preset ${preset.id} node ${node.id} failed: ${res.error}`);
    }
  }
});

test('Generic QL models support custom quantiles, HAR-RV horizons, calibrated bins, custom names, and reproducible splits', () => {
  const syn = generateSyntheticOHLCV({ ticker: 'GENERIC', n: 220, seed: 777 });
  const rLog = computeTechnicalIndicator('log_return', syn, { column: 'Close', periods: 1 });
  const rsi = computeTechnicalIndicator('rsi', rLog.dataset, { window: 14 });

  // Reproducible seeded random split
  const inp1 = computeInputNode(rsi.dataset, {
    features: 'rsi_value,log_return',
    target: 'log_return',
    target_shift: 'same',
    task: 'regression',
    split_mode: 'random',
    seed: 123,
    scaler: 'StandardScaler',
  });
  const inp2 = computeInputNode(rsi.dataset, {
    features: 'rsi_value,log_return',
    target: 'log_return',
    target_shift: 'same',
    task: 'regression',
    split_mode: 'random',
    seed: 123,
    scaler: 'StandardScaler',
  });
  assert.deepEqual(inp1.pipeline.ytr, inp2.pipeline.ytr);
  assert.equal(inp1.pipeline.splitMode, 'random');

  // Custom quantiles P05/P50/P95 + custom name
  const qlQ = computeQLModelNode(
    inp1.pipeline,
    { model: 'quantile_reg', q_low: 0.05, q_mid: 0.5, q_high: 0.95, irls_iters: 25, alpha: 0.2, seed: 99 },
    'Mi Modelo Cuantílico 90%'
  );
  assert.equal(qlQ.title, 'Mi Modelo Cuantílico 90%');
  assert.equal(qlQ.pipeline.quantileMeta?.low, 0.05);
  assert.equal(qlQ.pipeline.quantileMeta?.high, 0.95);
  assert.ok(Math.abs((qlQ.pipeline.quantileMeta?.targetCoverage ?? 0) - 0.9) < 1e-9);
  assert.ok(qlQ.summaryCards[0].label.includes('P05–P95'));

  // Custom HAR-RV horizons
  const qlHar = computeQLModelNode(inp1.pipeline, { model: 'har_rv', har_short: 2, har_medium: 7, har_long: 15, alpha: 0.2 });
  assert.ok(qlHar.title.includes('(2/7/15)'));
  assert.ok(qlHar.pipeline.predictions && qlHar.pipeline.predictions.length > 0);

  // Custom calibrated probability bins
  const qlCal = computeQLModelNode(inp1.pipeline, {
    model: 'calibrated_prob',
    bin_threshold: 0,
    class_threshold: 0.55,
    cal_bins: 4,
    epochs: 80,
    learning_rate: 0.1,
    model_name: 'Probabilidad Custom',
  });
  assert.equal(qlCal.title, 'Probabilidad Custom');
  assert.equal(qlCal.pipeline.calibrationBins?.length, 4);
});

