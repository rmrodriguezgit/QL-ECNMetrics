import assert from 'node:assert/strict';
import test from 'node:test';
import { chi2Crit, chi2PValue, fCrit, fPValue, parseCSV } from './stats';
import { computeMatrixOLS } from './matrixOls';
import { computePrediction, computeWaldTest, parseLinearRestrictions } from './inferenceTools';
import { EXAMPLE_PROJECTS } from './examples';
import { executeProject } from './runner';
import { generateMarkdownReport } from './report';

test('fCrit and chi2Crit invert fPValue and chi2PValue accurately', () => {
  const fc = fCrit(0.05, 3, 16);
  assert.ok(Math.abs(fPValue(fc, 3, 16) - 0.05) < 1e-6);

  const c1 = chi2Crit(0.05, 1);
  assert.ok(Math.abs(c1 - 3.8414588) < 1e-3);

  const c2 = chi2Crit(0.05, 2);
  assert.ok(Math.abs(chi2PValue(c2, 2) - 0.05) < 1e-6);

  const c3 = chi2Crit(0.05, 3);
  assert.ok(Math.abs(chi2PValue(c3, 3) - 0.05) < 1e-6);
});

test('parseLinearRestrictions parses joint default, simple, equality, and linear combinations', () => {
  const terms = ['Intercepto', 'ingreso', 'riqueza', 'tasa'];
  const def = parseLinearRestrictions('', terms);
  assert.equal(def.isJointDefault, true);
  assert.equal(def.R.length, 3);
  assert.deepEqual(def.q, [0, 0, 0]);

  const custom = parseLinearRestrictions('ingreso = 0.6; ingreso + 2*riqueza = 1; ingreso = tasa', terms);
  assert.equal(custom.isJointDefault, false);
  assert.deepEqual(custom.R[0], [0, 1, 0, 0]);
  assert.equal(custom.q[0], 0.6);
  assert.deepEqual(custom.R[1], [0, 1, 2, 0]);
  assert.equal(custom.q[1], 1);
  assert.deepEqual(custom.R[2], [0, 1, 0, -1]);
  assert.equal(custom.q[2], 0);

  assert.throws(() => parseLinearRestrictions('foo = 1', terms), /desconocida/i);
  assert.throws(() => parseLinearRestrictions('sin_igual', terms), /formato/i);
});

test('computeWaldTest joint default matches global ANOVA F statistic exactly for classic OLS', () => {
  const ex = EXAMPLE_PROJECTS.find((e) => e.id === 'csv-matrix-wald-predict')!;
  const csvNode = ex.project.nodes.find((n) => n.id === 'csv_data')!;
  const ds = parseCSV(String(csvNode.parameters.csv_text), 'CSV');
  const mat = computeMatrixOLS(ds, 'consumo', ['ingreso', 'riqueza', 'tasa'], {
    includeIntercept: true,
    covariance: 'classic',
  });

  const w = computeWaldTest(mat.model, 'MCO matricial', '', 0.05);
  assert.equal(w.m, 3);
  assert.ok(mat.model.fStat !== null);
  assert.ok(Math.abs(w.fStat - mat.model.fStat!) < 1e-6);
  assert.ok(Math.abs(w.fPValue - mat.model.fPValue!) < 1e-6);
  assert.equal(w.rejectF, true);
  assert.ok(mat.tCrit > 2.0);
  assert.ok(mat.fCrit !== null && mat.fCrit > 3.0);
});

test('computePrediction computes exact ŷ₀, wider PI than CI, defaults to means, and flags extrapolation', () => {
  const ex = EXAMPLE_PROJECTS.find((e) => e.id === 'csv-matrix-wald-predict')!;
  const csvNode = ex.project.nodes.find((n) => n.id === 'csv_data')!;
  const ds = parseCSV(String(csvNode.parameters.csv_text), 'CSV');
  const mat = computeMatrixOLS(ds, 'consumo', ['ingreso', 'riqueza', 'tasa'], {
    includeIntercept: true,
    covariance: 'classic',
  });

  const pIn = computePrediction(mat.model, 'MCO matricial', 'ingreso=65, riqueza=160, tasa=4.0', 0.95);
  assert.equal(pIn.hasExtrapolation, false);
  assert.ok(pIn.sePred > pIn.seMean);
  assert.ok(pIn.piLow < pIn.ciLow && pIn.ciHigh < pIn.piHigh);
  assert.ok(Math.abs(pIn.yHat - (mat.beta[0] + mat.beta[1] * 65 + mat.beta[2] * 160 + mat.beta[3] * 4.0)) < 1e-9);
  assert.equal(pIn.samplePoints.length, 20);
  for (let i = 0; i < pIn.samplePoints.length; i++) {
    const sp = pIn.samplePoints[i];
    assert.ok(sp.piLow < sp.ciLow && sp.ciLow <= sp.fitted && sp.fitted <= sp.ciHigh && sp.ciHigh < sp.piHigh);
    if (i > 0) assert.ok(sp.fitted >= pIn.samplePoints[i - 1].fitted);
  }

  // Extrapolation far outside observed sample range
  const pOut = computePrediction(mat.model, 'MCO matricial', 'ingreso=500, riqueza=900, tasa=0.5', 0.95);
  assert.equal(pOut.hasExtrapolation, true);

  // Empty values default to sample means
  const pMean = computePrediction(mat.model, 'MCO matricial', '', 0.95);
  assert.ok(pMean.breakdown.slice(1).every((b) => b.isDefaultMean));
});

test('curated example csv-matrix-wald-predict executes end-to-end and generates legible report', async () => {
  const ex = EXAMPLE_PROJECTS.find((e) => e.id === 'csv-matrix-wald-predict');
  assert.ok(ex, 'Curated example csv-matrix-wald-predict must exist');

  const run = await executeProject(ex.project);
  assert.equal(run.status, 'succeeded');
  assert.equal(run.nodes.csv_data.output?.type, 'dataset_preview');
  assert.equal(run.nodes.mat_ols.output?.type, 'matrix_ols');
  assert.equal(run.nodes.wald.output?.type, 'wald_test');
  assert.equal(run.nodes.pred.output?.type, 'predict');

  const md = generateMarkdownReport(ex.project, run);
  assert.match(md, /Solución matricial Y = Xβ \+ u/);
  assert.match(md, /t crítico/);
  assert.match(md, /F global/);
  assert.match(md, /Contraste de Wald/);
  assert.match(md, /Predicción \(ŷ₀ = x₀′β̂\)/);
  assert.match(md, /Signo esperado/);
  assert.match(md, /Elasticidad/);
});
