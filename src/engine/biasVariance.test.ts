import test from 'node:test';
import assert from 'node:assert/strict';
import {
  assertSameLength1D,
  computeDnnSequential,
  computeGridAndCenter,
  computeMetrics1D,
  computeOlsPolynomial,
  computeRidgePolynomial,
  computeSplitTrVaTe,
  flatten1D,
  generateSyntheticEurUsdMonthly,
  mean1D,
} from './biasVariance';
import { BIAS_VARIANCE_PRESETS } from './biasVariancePresets';
import { executeProject } from './runner';
import { NODE_CATALOG } from './catalog';

test('Bias-Variance Lab: all 8 new nodes are registered in Econometría & Aprendizaje', () => {
  const expectedKinds = [
    'data_yahoo_resample',
    'feature_grid_center',
    'split_tr_va_te',
    'model_ols_polynomial',
    'model_ridge_polynomial',
    'model_dnn_sequential',
    'eval_bias_variance',
    'viz_econometric_canvas',
  ] as const;

  for (const kind of expectedKinds) {
    assert.ok(NODE_CATALOG[kind], `Missing node in NODE_CATALOG: ${kind}`);
    assert.equal(NODE_CATALOG[kind].category, 'Econometría & Aprendizaje');
  }
});

test('Guardia 1D: flattens (n,1) vectors and blocks broadcasting length mismatches', () => {
  const nested = [[1], [2], [3], [4]];
  const flat = flatten1D(nested, 'y_true');
  assert.deepEqual(flat, [1, 2, 3, 4]);

  const m = computeMetrics1D([[1], [2], [3]], [1, 2, 4]);
  assert.equal(m.n, 3);
  assert.ok(Math.abs(m.mse - 1 / 3) < 1e-12);
  assert.ok(Math.abs(m.mae - 1 / 3) < 1e-12);
  assert.ok(Math.abs(m.rmse - Math.sqrt(1 / 3)) < 1e-12);

  assert.throws(
    () => assertSameLength1D([1, 2, 3], [1, 2], 'test_mismatch'),
    /Guardia 1D/
  );
});

test('Zero Data Leakage: Split_TR_VA_TE computes mean_tr strictly on TR subset', () => {
  const synth = generateSyntheticEurUsdMonthly(181, 'EURUSD=X', 100);
  const gridUnCentered = computeGridAndCenter(synth.values, synth.dates, {
    rangeMin: -2,
    rangeMax: 2,
    centerTarget: false,
  });
  const split = computeSplitTrVaTe(gridUnCentered, {
    mode: 'random_sorted',
    trRatio: 0.5,
    vaRatio: 0.25,
    teRatio: 0.25,
    centerTr: true,
    seed: 100,
  });

  const expectedTrMean = mean1D(split.trIndices.map((i) => synth.values[i]));
  const fullMean = mean1D(synth.values);
  assert.ok(Math.abs(split.meanOffset - expectedTrMean) < 1e-12);
  assert.ok(Math.abs(mean1D(split.yTr)) < 1e-10, 'yTr must be zero-centered');
  assert.ok(
    Math.abs(split.meanOffset - fullMean) > 1e-6,
    'mean_tr should differ from full dataset mean (no leakage)'
  );
  assert.equal(split.zeroLeakageApplied, true);
});

test('Ridge L2 shrinks coefficient norm vs OLS(deg=9) and keeps intercept unpenalized', () => {
  const synth = generateSyntheticEurUsdMonthly(181, 'EURUSD=X', 100);
  const grid = computeGridAndCenter(synth.values, synth.dates, {
    rangeMin: -2,
    rangeMax: 2,
    centerTarget: false,
  });
  const split = computeSplitTrVaTe(grid, {
    mode: 'even_odd',
    takeFirst: 20,
    centerTr: true,
    seed: 100,
  });
  assert.equal(split.xTr.length, 10);
  assert.equal(split.xVa.length, 10);

  const ols9 = computeOlsPolynomial({ split }, { id: 'o9', degree: 9 });
  const ridge9 = computeRidgePolynomial({ split }, { id: 'r9', degree: 9, alpha: 0.1 });

  assert.ok(ridge9.coefNormL2 < ols9.coefNormL2, 'Ridge L2 must shrink norm vs OLS d=9');
  assert.ok(
    (ridge9.metricsVa?.mse ?? Infinity) < (ols9.metricsVa?.mse ?? 0),
    'Ridge L2 should generalize better on VA than interpolating OLS d=9'
  );
  assert.ok(ridge9.summaryTable?.[0].term.includes('sin penalizar'));
});

test('DNN Sequential runs fast with exact param count, finite losses, and early stopping', () => {
  const synth = generateSyntheticEurUsdMonthly(181, 'EURUSD=X', 100);
  const grid = computeGridAndCenter(synth.values, synth.dates, {
    rangeMin: -2,
    rangeMax: 2,
    centerTarget: false,
  });
  const split = computeSplitTrVaTe(grid, {
    mode: 'random_sorted',
    trRatio: 0.5,
    vaRatio: 0.25,
    teRatio: 0.25,
    centerTr: true,
    seed: 100,
  });

  const t0 = performance.now();
  const dnn = computeDnnSequential(
    { split },
    {
      id: 'dnn_2x256',
      hiddenLayers: 2,
      hiddenUnits: 256,
      activation: 'relu',
      optimizer: 'rmsprop',
      epochs: 3000,
      useEarlyStopping: true,
      monitor: 'val_loss',
      patience: 100,
      seed: 100,
    }
  );
  const elapsed = performance.now() - t0;

  // 1*256 + 256 + 256*256 + 256 + 256*1 + 1 = 512 + 65792 + 257 = 66,561
  assert.equal(dnn.totalParams, 66561);
  assert.ok(Number.isFinite(dnn.metricsTr.mse));
  assert.ok(Number.isFinite(dnn.metricsVa?.mse));
  assert.ok(Number.isFinite(dnn.metricsTe?.mse));
  assert.ok((dnn.history?.length ?? 0) > 2);
  assert.ok(elapsed < 4000, `DNN took too long: ${Math.round(elapsed)} ms`);
});

test('All 5 Bias-Variance Lab Blueprint presets execute end-to-end with succeeded status', async () => {
  assert.equal(BIAS_VARIANCE_PRESETS.length, 5);
  for (const preset of BIAS_VARIANCE_PRESETS) {
    const run = await executeProject(preset.project);
    assert.equal(run.status, 'succeeded', `Preset ${preset.title} failed: ${JSON.stringify(Object.values(run.nodes).filter((n) => n.status !== 'succeeded'))}`);
    assert.ok(preset.project.methodNote, `Preset ${preset.title} missing methodNote`);
  }

  // Verify capacity sweep monotonic training MSE decrease on Example 2
  const sweepPreset = BIAS_VARIANCE_PRESETS[1];
  const sweepRun = await executeProject(sweepPreset.project);
  const evalNode = sweepRun.nodes.bv2_eval?.bvEval;
  assert.ok(evalNode && evalNode.rows.length === 6, 'Example 2 should evaluate all 6 polynomial degrees');
  for (let i = 1; i < evalNode.rows.length; i++) {
    assert.ok(
      evalNode.rows[i].mseTr <= evalNode.rows[i - 1].mseTr + 1e-9,
      `Expected monotonic TR MSE decrease: deg step ${i - 1} (${evalNode.rows[i - 1].mseTr}) vs ${i} (${evalNode.rows[i].mseTr})`
    );
  }
  assert.ok(
    evalNode.rows.every((r) => r.diagnosis === 'Solo muestra (sin VA/TE)'),
    'In-sample sweep without VA/TE must be tagged Solo muestra (sin VA/TE)'
  );
  assert.ok(
    evalNode.summary.includes('Menor error en muestra'),
    'In-sample sweep summary must not claim out-of-sample superiority'
  );
});

test('Theoretical audit guarantees: basisLabel, unbiased s2/r2Adj, OLS zero residual mean, DNN effectiveParams', () => {
  const synth = generateSyntheticEurUsdMonthly(181, 'EURUSD=X', 100);
  const grid = computeGridAndCenter(synth.values, synth.dates, {
    rangeMin: -2,
    rangeMax: 2,
    centerTarget: false,
  });
  const split = computeSplitTrVaTe(grid, {
    mode: 'even_odd',
    takeFirst: 20,
    centerTr: true,
    seed: 100,
  });

  const ols5 = computeOlsPolynomial({ split }, { id: 'o5_audit', degree: 5 });
  const ridge9 = computeRidgePolynomial({ split }, { id: 'r9_audit', degree: 9, alpha: 0.1 });
  assert.equal(ols5.basisLabel, 'z');
  assert.equal(ridge9.basisLabel, 'x');
  assert.ok(Math.abs(ols5.metricsTr.biasSigned) < 1e-10, 'OLS with intercept must have ~0 signed residual mean in TR');
  assert.ok(ols5.metricsTr.s2 !== null && ols5.metricsTr.s2 !== undefined && Number.isFinite(ols5.metricsTr.s2));
  assert.ok(ols5.metricsTr.r2Adj !== null && ols5.metricsTr.r2Adj !== undefined && Number.isFinite(ols5.metricsTr.r2Adj));

  const dnn = computeDnnSequential(
    { split },
    {
      id: 'dnn_audit',
      hiddenLayers: 2,
      hiddenUnits: 256,
      activation: 'relu',
      optimizer: 'rmsprop',
      epochs: 50,
      useEarlyStopping: false,
      seed: 100,
    }
  );
  assert.equal(dnn.totalParams, 66561);
  assert.ok(dnn.effectiveParams !== undefined && dnn.effectiveParams < dnn.totalParams);
  assert.ok(dnn.effectiveUnits !== undefined && dnn.effectiveUnits < 256);
});
