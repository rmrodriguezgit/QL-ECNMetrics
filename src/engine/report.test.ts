import assert from 'node:assert/strict';
import test from 'node:test';
import {
  analyzeModelCoefficients,
  buildWorkflowFingerprint,
  computeElasticity,
  computeGoodnessOfFit,
  computeHypothesisSteps,
  computeOutlierSummary,
  detectFunctionalForm,
  generateMarkdownReport,
  getOrderedReportSteps,
  inferExpectedSign,
} from './report';
import { createStarterProject } from './examples';
import { executeProject } from './runner';
import { RegressionResult } from './types';

function makeRegression(overrides: Partial<RegressionResult> = {}): RegressionResult {
  return {
    kind: 'ols',
    yCol: 'consumo',
    xCols: ['ingreso'],
    n: 100,
    k: 2,
    dfResid: 98,
    r2: 0.65,
    adjR2: 0.646,
    fStat: 182,
    fPValue: 1e-20,
    aic: 420.5,
    bic: 428.3,
    rmse: 1.0,
    ssr: 98,
    sst: 280,
    durbinWatson: 2.01,
    covariance: 'HC3',
    formulaPopulation: 'consumo = β₀ + β₁·ingreso + ε',
    formulaFitted: 'ŷ (consumo) = 2.0000 + 0.8000·ingreso',
    coefficients: [
      { term: 'const', estimate: 2, stdError: 0.2, tStat: 10, pValue: 1e-15, ciLow: 1.6, ciHigh: 2.4 },
      { term: 'ingreso', estimate: 0.8, stdError: 0.06, tStat: 13.33, pValue: 1e-22, ciLow: 0.68, ciHigh: 0.92 },
    ],
    fitted: Array.from({ length: 100 }, (_, i) => 2 + 0.8 * (10 + i * 0.1)),
    actual: Array.from({ length: 100 }, (_, i) => 2 + 0.8 * (10 + i * 0.1)),
    residuals: Array.from({ length: 100 }, (_, i) => (i === 0 ? 3.5 : 0.2)),
    leverage: Array.from({ length: 100 }, () => 0.02),
    xMatrix: Array.from({ length: 100 }, (_, i) => [1, 10 + i * 0.1]),
    ...overrides,
  };
}

test('inferExpectedSign classifies matching, opposite, and exploratory signs', () => {
  const match = inferExpectedSign('consumo', 'ingreso', 0.8);
  assert.equal(match.expected, '+');
  assert.equal(match.observed, '+');
  assert.equal(match.status, 'coincide');

  const opp = inferExpectedSign('inf', 'unem', 0.45);
  assert.equal(opp.expected, '-');
  assert.equal(opp.observed, '+');
  assert.equal(opp.status, 'opuesto');

  const wage = inferExpectedSign('lwage', 'educ', 0.09);
  assert.equal(wage.expected, '+');
  assert.equal(wage.status, 'coincide');

  const exp = inferExpectedSign('var_x', 'var_z', -0.2);
  assert.equal(exp.expected, '±');
  assert.equal(exp.status, 'exploratorio');
});

test('detectFunctionalForm identifies lin-lin, log-log, log-lin, lin-log, and logit', () => {
  assert.equal(detectFunctionalForm('consumo', 'ingreso', 'ols'), 'lin-lin');
  assert.equal(detectFunctionalForm('lwage', 'lsales', 'ols'), 'log-log');
  assert.equal(detectFunctionalForm('log_precio', 'metros', 'ols'), 'log-lin');
  assert.equal(detectFunctionalForm('consumo', 'ln_ingreso', 'ols'), 'lin-log');
  assert.equal(detectFunctionalForm('inlf', 'educ', 'logit'), 'logit');
});

test('computeElasticity handles all functional forms and near-zero means', () => {
  const linModel = makeRegression();
  const linCoef = linModel.coefficients[1];
  const linEl = computeElasticity(linModel, linCoef, 15, 14);
  assert.equal(linEl.form, 'lin-lin');
  assert.ok(linEl.value !== null);
  assert.ok(Math.abs(linEl.value! - 0.8 * (15 / 14)) < 1e-9);
  assert.equal(linEl.classification, 'Inelástica');

  // Centered/near-zero regressor mean should warn as not interpretable
  const centered = computeElasticity(linModel, linCoef, -0.04, 1.95);
  assert.equal(centered.classification, 'No interpretable');

  // Log-log constant elasticity
  const logModel = makeRegression({ yCol: 'lprice', xCols: ['lsales'] });
  const logEl = computeElasticity(logModel, { ...linCoef, term: 'lsales', estimate: 1.35 }, 4, 8);
  assert.equal(logEl.form, 'log-log');
  assert.equal(logEl.value, 1.35);
  assert.equal(logEl.classification, 'Elástica');

  // Log-lin semielasticity
  const logLinModel = makeRegression({ yCol: 'lwage', xCols: ['educ'] });
  const logLinEl = computeElasticity(logLinModel, { ...linCoef, term: 'educ', estimate: 0.08 }, 12.5, 1.6);
  assert.equal(logLinEl.form, 'log-lin');
  assert.ok(Math.abs(logLinEl.value! - 1.0) < 1e-9);
  assert.equal(logLinEl.classification, 'Unitaria');

  // Lin-log semielasticity
  const linLogModel = makeRegression({ yCol: 'consumo', xCols: ['log_ingreso'] });
  const linLogEl = computeElasticity(linLogModel, { ...linCoef, term: 'log_ingreso', estimate: 5 }, 3, 10);
  assert.equal(linLogEl.form, 'lin-log');
  assert.ok(Math.abs(linLogEl.value! - 0.5) < 1e-9);

  // Logit odds ratio
  const logitModel = makeRegression({ kind: 'logit', yCol: 'inlf', xCols: ['educ'] });
  const logitEl = computeElasticity(logitModel, { ...linCoef, term: 'educ', estimate: 0.2 }, 12, 0.5);
  assert.equal(logitEl.classification, 'Razón de momios (OR)');
  assert.ok(Math.abs(logitEl.value! - Math.exp(0.2)) < 1e-9);
});

test('analyzeModelCoefficients flags PMC case and provides math and economic readings', () => {
  const model = makeRegression();
  const analysis = analyzeModelCoefficients(model);
  assert.equal(analysis.length, 1);
  assert.equal(analysis[0].isMpcCase, true);
  assert.equal(analysis[0].significant, true);
  assert.match(analysis[0].mathInterpretation, /∂ŷ\(consumo\)\s*\/\s*∂ingreso/);
  assert.match(analysis[0].economicInterpretation, /propensión marginal a consumir/i);
  assert.equal(analysis[0].expectedSign.status, 'coincide');
});

test('computeHypothesisSteps returns 8 numbered steps matching significance decision', () => {
  const model = makeRegression();
  const stepsReject = computeHypothesisSteps(model, model.coefficients[1]);
  assert.equal(stepsReject.length, 8);
  assert.deepEqual(
    stepsReject.map((s) => s.num),
    [1, 2, 3, 4, 5, 6, 7, 8]
  );
  assert.match(stepsReject[7].text, /Se rechaza H₀/);

  const nonSig = { ...model.coefficients[1], tStat: 0.5, pValue: 0.62, ciLow: -0.1, ciHigh: 0.2 };
  const stepsKeep = computeHypothesisSteps(model, nonSig);
  assert.match(stepsKeep[7].text, /No se rechaza H₀/);
});

test('computeOutlierSummary, fingerprint, ordered steps, and markdown report', async () => {
  const model = makeRegression();
  const out = computeOutlierSummary(model);
  assert.equal(out.total, 100);
  assert.equal(out.outliers, 1);
  assert.equal(out.ok, true);

  const project = createStarterProject();
  const run = await executeProject(project);
  const fp = buildWorkflowFingerprint(project, run);
  assert.equal(fp.length, 12);

  const steps = getOrderedReportSteps(project, run);
  assert.ok(steps.length >= 2);
  assert.equal(steps[0].index, 1);

  const md = generateMarkdownReport(project, run);
  assert.match(md, /Resumen del flujo/);
  assert.match(md, /Signo esperado/);
  assert.match(md, /Interpretación matemática/);
  assert.match(md, /Interpretación económica/);
  assert.match(md, /Elasticidad/);
  assert.match(md, /Cómo leer las tablas/);
});

test('goodness_of_fit toggles STC, SEC, SRC and R2 in regression output and report', async () => {
  const base = createStarterProject();
  const olsNode = base.nodes.find((n) => n.type === 'ols');
  assert.ok(olsNode, 'Starter project should include an ols node');

  // Default / hide
  const runHide = await executeProject({
    ...base,
    nodes: base.nodes.map((n) =>
      n.id === olsNode.id ? { ...n, parameters: { ...n.parameters, goodness_of_fit: 'hide' } } : n
    ),
  });
  assert.equal(runHide.nodes[olsNode.id].model?.showGoodnessOfFit, false);
  const mdHide = generateMarkdownReport(base, runHide);
  assert.doesNotMatch(mdHide, /### Bondad de ajuste/);

  // Show STC, SEC, SRC y R2
  const projShow = {
    ...base,
    nodes: base.nodes.map((n) =>
      n.id === olsNode.id ? { ...n, parameters: { ...n.parameters, goodness_of_fit: 'show' } } : n
    ),
  };
  const runShow = await executeProject(projShow);
  const fitted = runShow.nodes[olsNode.id].model!;
  assert.equal(fitted.showGoodnessOfFit, true);
  const gof = computeGoodnessOfFit(fitted);
  assert.ok(Math.abs(gof.sec + gof.src - gof.stc) < 1e-6);
  assert.ok(Math.abs(gof.sec / gof.stc - gof.r2) < 1e-6);
  const mdShow = generateMarkdownReport(projShow, runShow);
  assert.match(mdShow, /### Bondad de ajuste \(STC, SEC, SRC y R²\)/);
  assert.match(mdShow, /\*\*STC\*\*/);
  assert.match(mdShow, /\*\*SEC\*\*/);
  assert.match(mdShow, /\*\*SRC\*\*/);
});
