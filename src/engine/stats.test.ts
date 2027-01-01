import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeBoxplot,
  computeCorrelationOrCovariance,
  computeDiagnostics,
  computeHistogram,
  computeHuberIRLS,
  computeIV2SLS,
  computeKMeans,
  computeLogit,
  computeNormalityForVector,
  computeOLS,
  computePCA,
  describeDataset,
  invertMatrix,
  parseCSV,
} from './stats';
import { generateScenarioDataset, loadReferenceDataset, simulateIngresoConsumo } from './datasets';
import { executeProject, retainResults, topologicalSort } from './runner';
import { createStarterProject, EXAMPLE_PROJECTS } from './examples';

test('invertMatrix recovers identity for 2x2 matrix', () => {
  const M = [
    [4, 7],
    [2, 6],
  ];
  const inv = invertMatrix(M);
  assert.ok(Math.abs(inv[0][0] - 0.6) < 1e-9);
  assert.ok(Math.abs(inv[0][1] - -0.7) < 1e-9);
  assert.ok(Math.abs(inv[1][0] - -0.2) < 1e-9);
  assert.ok(Math.abs(inv[1][1] - 0.4) < 1e-9);
});

test('OLS simple matches exact analytical line with zero noise', () => {
  const ds = {
    name: 'exact',
    source: 'test',
    columns: ['x', 'y'],
    numericColumns: ['x', 'y'],
    rows: [
      { x: 1, y: 5 },
      { x: 2, y: 7 },
      { x: 3, y: 9 },
      { x: 4, y: 11 },
      { x: 5, y: 13 },
    ],
  };
  const res = computeOLS(ds, 'y', ['x'], 'classic');
  assert.ok(Math.abs(res.coefficients[0].estimate - 3) < 1e-8);
  assert.ok(Math.abs(res.coefficients[1].estimate - 2) < 1e-8);
  assert.ok(Math.abs(res.r2 - 1) < 1e-8);
});

test('OLS classic and HC3 preserve point estimates while changing SEs', () => {
  const ds = generateScenarioDataset('heterocedasticidad', 120, 42);
  const classic = computeOLS(ds, 'consumo', ['ingreso'], 'classic');
  const hc3 = computeOLS(ds, 'consumo', ['ingreso'], 'HC3');
  assert.ok(Math.abs(classic.coefficients[1].estimate - hc3.coefficients[1].estimate) < 1e-10);
  assert.notEqual(classic.coefficients[1].stdError, hc3.coefficients[1].stdError);
  const diag = computeDiagnostics(hc3, 'OLS HC3');
  assert.ok(diag.breuschPaganP !== null && diag.breuschPaganP < 0.05);
});

test('Multiple OLS computes positive wage1 education return and VIF', () => {
  const ds = loadReferenceDataset('wage1');
  const res = computeOLS(ds, 'wage', ['educ', 'exper', 'tenure', 'female'], 'HC3');
  assert.equal(res.n, 526);
  assert.ok(res.coefficients[1].estimate > 0.3);
  assert.ok(res.coefficients[1].pValue < 0.01);
  assert.ok(typeof res.coefficients[1].vif === 'number' && res.coefficients[1].vif >= 1);
});

test('Boxplot conditional replacement replaces matching values by original mean', () => {
  const ds = parseCSV('val\n1\n2\n3\n4\n100', 'bp');
  const { result, dataset } = computeBoxplot(ds, 'val', { operator: '>', threshold: 10 });
  assert.equal(result.replacement?.replacedCount, 1);
  assert.ok(Math.abs(result.replacement!.originalMean - 22) < 1e-6);
  assert.equal(dataset.rows[4].val, 22);
  assert.equal(ds.rows[4].val, 100); // source untouched
});

test('Normality, histogram, describe, correlation work on simulated dataset', () => {
  const ds = simulateIngresoConsumo({ n: 100, seed: 12 });
  const desc = describeDataset(ds);
  assert.equal(desc.length, 3);
  const hist = computeHistogram(ds, 'consumo', 10);
  assert.equal(hist.bins.reduce((a, b) => a + b.count, 0), 100);
  const corr = computeCorrelationOrCovariance(ds, ['ingreso', 'consumo'], 'correlation');
  assert.ok(corr.values[0][1] > 0.85);
  const norm = computeNormalityForVector('ingreso', ds.rows.map((r) => r.ingreso as number));
  assert.equal(norm.qq.length, 100);
  assert.ok(norm.jbPValue >= 0 && norm.jbPValue <= 1);
});

test('Huber, Logit, 2SLS, PCA, and K-means converge cleanly', () => {
  const outliers = generateScenarioDataset('outliers', 120, 19);
  const ols = computeOLS(outliers, 'y', ['x'], 'classic');
  const huber = computeHuberIRLS(outliers, 'y', ['x'], 1.345);
  assert.ok(Math.abs(huber.coefficients[1].estimate - 1.45) < Math.abs(ols.coefficients[1].estimate - 1.45));

  const binary = generateScenarioDataset('binario', 160, 12);
  const logit = computeLogit(binary, 'compra', ['ingreso', 'edad']);
  assert.ok(logit.accuracy! > 0.65);

  const ivDs = generateScenarioDataset('iv_educ', 200, 21);
  const iv = computeIV2SLS(ivDs, 'lwage', 'educ', 'nearc4', ['exper']);
  assert.ok(iv.firstStageF! > 10);

  const multi = generateScenarioDataset('multicolinealidad', 100, 7);
  const pca = computePCA(multi, ['x1', 'x2', 'x3']);
  assert.equal(pca.components.length, 3);
  assert.ok(Math.abs(pca.components[2].cumulativeRatio - 1) < 1e-6);

  const clusters = generateScenarioDataset('clusters', 90, 25);
  const km = computeKMeans(clusters, 'x1', 'x2', 3);
  assert.ok(km.silhouette > 0.4);
});

test('CSV parser handles semicolons, quotes, and missing values', () => {
  const ds = parseCSV('periodo;"valor";nota\n2020;10.5;a\n2021;NA;b\n2022;14.2;c', 'test');
  assert.equal(ds.rows.length, 3);
  assert.equal(ds.rows[1].valor, null);
  assert.deepEqual(ds.numericColumns, ['periodo', 'valor']);
});

test('DAG topological sort detects cycles and retains unchanged node outputs', async () => {
  const starter = createStarterProject();
  const order = topologicalSort(starter);
  assert.equal(order[0].id, 'data');
  const run = await executeProject(starter);
  assert.equal(run.status, 'succeeded');
  assert.equal(run.nodes.model.status, 'succeeded');

  // Modify unrelated node label / add new node -> model result retained
  const updated = {
    ...starter,
    nodes: [
      ...starter.nodes,
      { id: 'h1', type: 'histogram' as const, node_version: '1.0.0' as const, parameters: { column: 'consumo', bins: 10 }, position: { x: 690, y: 325 }, visible: true },
    ],
  };
  const retained = retainResults(starter, updated, run);
  assert.ok(retained?.nodes.model);
  assert.equal(retained?.status, 'partial');

  // Detect cycle
  const cyclic = {
    ...starter,
    edges: [
      ...starter.edges,
      { id: 'cyc', source: 'diag', target: 'data', source_port: 'result', target_port: 'data' },
    ],
  };
  assert.throws(() => topologicalSort(cyclic), /ciclo/);
});

test('All curated examples execute without error', async () => {
  for (const ex of EXAMPLE_PROJECTS) {
    if (ex.id === 'fred-treasury-10y') continue; // Tested live against /api/fred in browser verification
    const run = await executeProject(ex.project);
    for (const [id, r] of Object.entries(run.nodes)) {
      assert.equal(r.status, 'succeeded', `Example ${ex.id} node ${id} failed: ${r.error}`);
    }
  }
});

test('El panel y el editor coinciden para la muestra inicial', () => {
  const fit = computeOLS(simulateIngresoConsumo({}), 'consumo', ['ingreso'], 'HC3');
  assert.ok(Math.abs(fit.rmse - 9.071978248103052) < 1e-9);
  assert.ok(Math.abs(fit.coefficients[1].stdError - 0.030638178110219183) < 1e-9);
});
