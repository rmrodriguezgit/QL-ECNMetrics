import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { executeProject } from './runner';
import { NODE_CATALOG } from './catalog';
import { DL_PRESETS } from './dlPresets';
import { Project } from './types';
import { appendNNLayer, buildNNInput, closeNNOutput, trainNNNetwork } from './neuralNet';
import { generateScenarioDataset } from './datasets';

test('uploaded quantlabs DL01 JSON has 0 missing node types and executes 12/12 steps', async () => {
  const raw = JSON.parse(fs.readFileSync('public/assets/aistudio/quantlabs-proyecto_8aac1276.json', 'utf8')) as Project;
  for (const n of raw.nodes) {
    assert.ok(NODE_CATALOG[n.type], `Node type "${n.type}" must exist in NODE_CATALOG`);
  }

  const run = await executeProject(raw);
  assert.equal(run.status, 'succeeded', `Expected succeeded run, got ${run.status}: ${JSON.stringify(Object.entries(run.nodes).filter(([, r]) => r.status !== 'succeeded'))}`);
  assert.equal(Object.keys(run.nodes).length, 12);

  // Verify split counts: 450 train / 150 test
  const split = run.nodes['particion'];
  assert.equal(split.datasets?.train?.rows.length, 450);
  assert.equal(split.datasets?.test?.rows.length, 150);

  // Verify exact architecture parameter counts matching PDF
  assert.equal(run.nodes['entrada'].nnSpec?.totalParams, 0);
  assert.equal(run.nodes['capa_1'].nnSpec?.totalParams, 64);
  assert.equal(run.nodes['dropout'].nnSpec?.totalParams, 64);
  assert.equal(run.nodes['capa_2'].nnSpec?.totalParams, 592);
  assert.equal(run.nodes['salida'].nnSpec?.totalParams, 609);
  assert.equal(run.nodes['salida'].nnSpec?.complete, true);

  // Verify NN outperforms MCO dramatically out-of-sample on y = sin(x) + noise
  const evRed = run.nodes['evaluar_red'].evalResult!;
  const evMco = run.nodes['evaluar_mco'].evalResult!;
  assert.equal(evRed.n, 150);
  assert.equal(evMco.n, 150);
  assert.ok(evRed.rmse < 0.16, `Expected NN test RMSE < 0.16, got ${evRed.rmse}`);
  assert.ok(evMco.rmse > 0.30, `Expected MCO test RMSE > 0.30, got ${evMco.rmse}`);
  assert.ok(evRed.rmse < evMco.rmse * 0.5, 'NN should beat MCO RMSE by > 2x on nonlinear data');

  // Verify executive report connects to evaluate result and runs cleanly
  assert.equal(run.nodes['reporte'].status, 'succeeded');
  assert.equal(run.nodes['reporte'].output?.type, 'report');
});

test('built-in DL01 preset executes cleanly', async () => {
  const preset = DL_PRESETS.find((p) => p.id === 'dl01-red-multicapa-mco');
  assert.ok(preset, 'DL01 preset should be registered');
  const run = await executeProject(preset.project);
  assert.equal(run.status, 'succeeded');
  assert.equal(run.nodes['salida'].nnSpec?.totalParams, 609);
  assert.ok((run.nodes['entrenar'].nnTrained?.valR2 ?? 0) > 0.9, 'Validation R² should exceed 0.90');
});

test('batchnorm intermediate layer counts 2*inDim params and trains cleanly', () => {
  const ds = generateScenarioDataset('nonlinear', 200, 7);
  const inp = buildNNInput({ features: 'x', standardize: 'si' }).network;
  const d1 = appendNNLayer(inp, { layer_type: 'densa', units: 16, activation: 'relu' }).network;
  const bn = appendNNLayer(d1, { layer_type: 'batchnorm' }).network;
  assert.equal(bn.totalParams, 32 + 32); // dense(1*16+16=32) + batchnorm(2*16=32)
  const out = closeNNOutput(bn, { task: 'regresion', y: 'y' }).network;
  assert.equal(out.totalParams, 81); // 64 + (16*1+1)
  const trained = trainNNNetwork(out, ds, { optimizer: 'adamw', epochs: 80, batch_size: 32, learning_rate: 0.02, patience: 25, validation: 0.2, seed: 42 });
  assert.ok(Number.isFinite(trained.valRMSE) && trained.valRMSE < 0.25);
});

test('DL01 report steps are grouped cleanly: Data -> MCO -> DL -> Comparison', async () => {
  const { getOrderedReportSteps } = await import('./report');
  const preset = DL_PRESETS.find((p) => p.id === 'dl01-red-multicapa-mco')!;
  const run = await executeProject(preset.project);
  const steps = getOrderedReportSteps(preset.project, run);
  const ids = steps.map((s) => s.node.id);
  assert.deepEqual(ids, [
    'datos',
    'particion',
    'mco',
    'evaluar_mco',
    'entrada',
    'capa_1',
    'dropout',
    'capa_2',
    'salida',
    'entrenar',
    'evaluar_red',
    'reporte',
  ]);
  assert.equal(steps[0].section, '0 · Datos y partición');
  assert.equal(steps[2].section, '1 · Modelo de referencia (MCO)');
  assert.equal(steps[4].section, '2 · Deep Learning (Red multicapa)');
  assert.equal(steps[11].section, '3 · Comparativa MCO vs. Deep Learning');
});

test('DL02 preset executes 11/11 steps, exact param counts (16/36/5=57), recovers Logit MLE, and consolidates report without explicit logit edge', async () => {
  const { getOrderedReportSteps, generateMarkdownReport } = await import('./report');
  const preset = DL_PRESETS.find((p) => p.id === 'dl02-red-clasificacion-logit');
  assert.ok(preset, 'DL02 preset must be registered in DL_PRESETS');
  assert.equal(preset.project.lesson?.module, 'DL02');
  assert.equal(preset.project.lesson?.steps.length, 11);
  assert.deepEqual(preset.project.lesson?.references, ['B06', 'B09']);
  assert.deepEqual(preset.project.lesson?.missing_tools, []);

  // Confirm evaluar_logit has NO explicit edge into reporte
  assert.equal(
    preset.project.edges.some((e) => e.source === 'evaluar_logit' && e.target === 'reporte'),
    false,
    'evaluar_logit should intentionally have no explicit edge into reporte'
  );

  const run = await executeProject(preset.project);
  assert.equal(
    run.status,
    'succeeded',
    `Expected DL02 succeeded, got ${run.status}: ${JSON.stringify(Object.entries(run.nodes).filter(([, r]) => r.status !== 'succeeded'))}`
  );
  assert.equal(Object.keys(run.nodes).length, 11);

  // 1. datos: 800 rows with x and binary clase
  const datos = run.nodes['datos'].datasets?.data;
  assert.ok(datos);
  assert.equal(datos.rows.length, 800);
  assert.deepEqual(datos.columns, ['x', 'clase']);
  assert.ok(datos.rows.every((r) => typeof r.x === 'number' && Number.isFinite(r.x) && (r.clase === 0 || r.clase === 1)));

  // 2. particion: 600 train / 200 test
  const split = run.nodes['particion'];
  assert.equal(split.datasets?.train?.rows.length, 600);
  assert.equal(split.datasets?.test?.rows.length, 200);

  // 3. Exact parameter counts per layer (16, 36, 5 -> 57 total)
  const c1 = run.nodes['capa_1'].nnSpec!;
  const c2 = run.nodes['capa_2'].nnSpec!;
  const sal = run.nodes['salida'].nnSpec!;
  assert.equal(c1.layers[c1.layers.length - 1].params, 16);
  assert.equal(c1.totalParams, 16);
  assert.equal(c2.layers[c2.layers.length - 1].params, 36);
  assert.equal(c2.totalParams, 52);
  assert.equal(sal.layers[sal.layers.length - 1].params, 5);
  assert.equal(sal.totalParams, 57);
  assert.equal(sal.complete, true);
  assert.equal(sal.task, 'clasificacion');

  // Verify nn_train produced accuracy history and loss history
  const tr = run.nodes['entrenar'].nnTrained!;
  assert.ok(tr.trainLossHistory.length > 0);
  assert.ok(tr.valLossHistory.length > 0);
  assert.ok((tr.trainAccHistory?.length ?? 0) === tr.trainLossHistory.length);
  assert.ok((tr.valAccHistory?.length ?? 0) === tr.valLossHistory.length);
  assert.ok((tr.valAcc ?? 0) > 0.65);

  // 4. Logit MLE recovers beta0 ~ -0.4 and beta1 ~ +1.2
  const logitModel = run.nodes['logit'].model!;
  const b0 = logitModel.coefficients.find((c) => c.term === 'Intercepto')!;
  const b1 = logitModel.coefficients.find((c) => c.term === 'x')!;
  assert.ok(Math.abs(b0.estimate - (-0.4)) < 0.35, `Expected beta0 close to -0.4, got ${b0.estimate}`);
  assert.ok(Math.abs(b1.estimate - 1.2) < 0.35, `Expected beta1 close to 1.2, got ${b1.estimate}`);
  assert.ok(b1.pValue < 1e-6, `Expected strong significance for x, got p=${b1.pValue}`);

  // 5. Evaluate NN and Logit produce comparable test accuracy & RMSE (sqrt Brier)
  const evRed = run.nodes['evaluar_red'].evalResult!;
  const evLogit = run.nodes['evaluar_logit'].evalResult!;
  assert.equal(evRed.isClassification, true);
  assert.equal(evLogit.isClassification, true);
  assert.equal(evRed.n, 200);
  assert.equal(evLogit.n, 200);
  assert.equal(evRed.paramCount, 57);
  assert.equal(evLogit.paramCount, 2);
  assert.ok(Math.abs((evRed.accuracy ?? 0) - (evLogit.accuracy ?? 0)) < 0.08, `Expected comparable accuracy: NN=${evRed.accuracy}, Logit=${evLogit.accuracy}`);
  assert.ok(Math.abs(evRed.rmse - evLogit.rmse) < 0.05, `Expected comparable RMSE (sqrt Brier): NN=${evRed.rmse}, Logit=${evLogit.rmse}`);
  assert.ok(Math.abs((evRed.brierScore ?? 0) - evRed.rmse * evRed.rmse) < 1e-12);
  assert.ok(Number.isFinite(evRed.logLoss) && Number.isFinite(evLogit.logLoss));
  assert.ok(evRed.confusionMatrix && (evRed.confusionMatrix.tp + evRed.confusionMatrix.tn + evRed.confusionMatrix.fp + evRed.confusionMatrix.fn === 200));
  assert.ok(evLogit.confusionMatrix && (evLogit.confusionMatrix.tp + evLogit.confusionMatrix.tn + evLogit.confusionMatrix.fp + evLogit.confusionMatrix.fn === 200));

  // Verify report node consolidates BOTH evaluations even without explicit edge from evaluar_logit
  const rep = run.nodes['reporte'].output!;
  assert.equal(rep.type, 'report');
  if (rep.type === 'report') {
    const joined = rep.data.bullets.join(' ');
    assert.ok(joined.includes('57'), 'Report bullets should mention 57 NN parameters');
    assert.ok(joined.includes('2'), 'Report bullets should mention 2 Logit parameters');
    assert.ok(joined.includes('Evaluar Logit') || joined.includes('LOGIT'), 'Report bullets should include sibling Logit evaluation');
  }

  // Verify ordered report grouping & Markdown table
  const steps = getOrderedReportSteps(preset.project, run);
  assert.equal(steps[0].section, '0 · Datos y partición');
  assert.equal(steps[2].section, '1 · Modelo de referencia (Logit)');
  assert.equal(steps[4].section, '2 · Deep Learning (Red multicapa)');
  assert.equal(steps[10].section, '3 · Comparativa Logit vs. Deep Learning');
  const md = generateMarkdownReport(preset.project, run);
  assert.ok(md.includes('RMSE (√Brier)'));
  assert.ok(md.includes('Log-Loss'));
  assert.ok(md.includes('| 57 |'));
  assert.ok(md.includes('| 2 |'));
});

