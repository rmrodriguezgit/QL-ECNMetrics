import assert from 'node:assert/strict';
import test from 'node:test';
import { computeDeterminant, computeMatrixOLS } from './matrixOls';
import { computeOLS, parseCSV } from './stats';
import { executeProject } from './runner';
import { Project } from './types';
import { APP_VERSION } from './catalog';
import { generateMarkdownReport } from './report';

test('computeDeterminant matches analytical values for 2x2 and 3x3 matrices', () => {
  assert.ok(Math.abs(computeDeterminant([[4, 2], [1, 3]]) - 10) < 1e-12);
  assert.ok(Math.abs(computeDeterminant([[2, 4], [1, 2]])) < 1e-12);
  assert.ok(
    Math.abs(
      computeDeterminant([
        [1, 2, 3],
        [0, 1, 4],
        [5, 6, 0],
      ]) - 1
    ) < 1e-12
  );
});

test('computeMatrixOLS matches exact analytical solution β̂ = (X′X)⁻¹X′Y on CSV data', () => {
  const csv = [
    'y,x1,x2',
    '4.5,1,0',
    '8.5,2,1',
    '9.5,3,0',
    '13.5,4,1',
    '14.5,5,0',
    '18.5,6,1',
  ].join('\n');
  // Exact line: y = 2 + 2.5*x1 + 1.5*x2
  const ds = parseCSV(csv, 'Ejemplo CSV');
  const res = computeMatrixOLS(ds, 'y', ['x1', 'x2'], { includeIntercept: true, covariance: 'classic' });

  assert.equal(res.n, 6);
  assert.equal(res.k, 3);
  assert.deepEqual(res.termNames, ['Intercepto', 'x1', 'x2']);
  assert.ok(Math.abs(res.beta[0] - 2.0) < 1e-9);
  assert.ok(Math.abs(res.beta[1] - 2.5) < 1e-9);
  assert.ok(Math.abs(res.beta[2] - 1.5) < 1e-9);
  assert.ok(res.orthogonalityMax < 1e-9);
  assert.ok(Math.abs(res.hatTrace - 3) < 1e-9);
  assert.ok(res.src < 1e-12);
  assert.ok(res.detXTX > 0);
});

test('computeMatrixOLS agrees with computeOLS point estimates and classic/HC3 SEs', () => {
  const csv = [
    'consumo,ingreso,tasa',
    '12,10,5',
    '19,20,4',
    '24,30,6',
    '33,40,3',
    '39,50,5',
    '44,60,7',
    '54,70,2',
    '60,80,4',
  ].join('\n');
  const ds = parseCSV(csv, 'Macro CSV');

  for (const cov of ['classic', 'HC3'] as const) {
    const mat = computeMatrixOLS(ds, 'consumo', ['ingreso', 'tasa'], {
      includeIntercept: true,
      covariance: cov,
    });
    const ols = computeOLS(ds, 'consumo', ['ingreso', 'tasa'], cov);

    assert.equal(mat.beta.length, ols.coefficients.length);
    for (let j = 0; j < mat.beta.length; j++) {
      assert.ok(Math.abs(mat.beta[j] - ols.coefficients[j].estimate) < 1e-9);
      assert.ok(Math.abs(mat.model.coefficients[j].stdError - ols.coefficients[j].stdError) < 1e-9);
    }
    assert.ok(Math.abs(mat.model.r2 - ols.r2) < 1e-9);
    assert.ok(mat.orthogonalityMax < 1e-8);
    assert.ok(Math.abs(mat.hatTrace - mat.k) < 1e-9);
  }
});

test('computeMatrixOLS supports regression without intercept (origin) and drops NA rows', () => {
  const csv = ['y,x', '2,1', '4,2', '6,3', '8,4', 'NA,5'].join('\n');
  const ds = parseCSV(csv, 'Origen CSV');
  const res = computeMatrixOLS(ds, 'y', ['x'], { includeIntercept: false, covariance: 'classic' });

  assert.equal(res.n, 4);
  assert.equal(res.k, 1);
  assert.equal(res.droppedRows, 1);
  assert.deepEqual(res.termNames, ['x']);
  assert.ok(Math.abs(res.beta[0] - 2.0) < 1e-9);
  assert.ok(Math.abs(res.model.r2 - 1.0) < 1e-9);
  assert.ok(res.orthogonalityMax < 1e-9);
});

test('computeMatrixOLS throws descriptive error on singular X′X (collinearity)', () => {
  const csv = ['y,x1,x2', '1,1,2', '2,2,4', '3,3,6', '4,4,8', '5,5,10'].join('\n');
  const ds = parseCSV(csv, 'Colineal');
  assert.throws(
    () => computeMatrixOLS(ds, 'y', ['x1', 'x2']),
    /singular|colinealidad/i
  );
});

test('matrix_ols executes in DAG runner, feeds diagnostics, and exports in markdown report', async () => {
  const project: Project = {
    schema_version: '1.0.0',
    app_version: APP_VERSION,
    title: 'Prueba MCO matricial',
    nodes: [
      {
        id: 'csv1',
        type: 'csv',
        node_version: '1.0.0',
        label: 'Datos CSV',
        parameters: {
          name: 'Datos CSV',
          csv_text: 'consumo,ingreso\n10,12\n18,22\n25,31\n32,40\n41,52\n47,60\n55,70',
        },
        position: { x: 0, y: 0 },
      },
      {
        id: 'mat1',
        type: 'matrix_ols',
        node_version: '1.0.0',
        label: 'MCO matricial',
        parameters: { y: 'consumo', x_cols: 'ingreso', include_intercept: 'yes', covariance: 'classic' },
        position: { x: 260, y: 0 },
      },
      {
        id: 'diag1',
        type: 'diagnostics',
        node_version: '1.0.0',
        label: 'Diagnóstico',
        parameters: {},
        position: { x: 520, y: 0 },
      },
    ],
    edges: [
      { id: 'e1', source: 'csv1', target: 'mat1', source_port: 'data', target_port: 'data' },
      { id: 'e2', source: 'mat1', target: 'diag1', source_port: 'model', target_port: 'model' },
    ],
  };

  const run = await executeProject(project);
  assert.equal(run.status, 'succeeded');
  assert.equal(run.nodes.mat1.output?.type, 'matrix_ols');
  assert.equal(run.nodes.diag1.status, 'succeeded');

  const md = generateMarkdownReport(project, run);
  assert.match(md, /Solución matricial Y = Xβ \+ u/);
  assert.match(md, /det\(X′X\)/);
  assert.match(md, /Signo esperado/);
  assert.match(md, /Elasticidad/);
});
