import assert from 'node:assert/strict';
import test from 'node:test';
import {
  inferNodeNumericColumns,
  resolveMultipleOLSColumns,
  resolveOLSColumns,
} from './schema.ts';
import { computeOLS } from './stats.ts';
import { Dataset, ExecutionRun, ProjectNode } from './types.ts';
import { serializeWorldBankIndicators } from './worldbank.ts';

test('inferNodeNumericColumns derives live Banco Mundial aliases before execution', () => {
  const wbNode: ProjectNode = {
    id: 'wb1',
    type: 'worldbank',
    node_version: '1.0.0',
    parameters: {
      country: 'MEX',
      indicators: serializeWorldBankIndicators([
        { code: 'NY.GDP.PCAP.KD', name: 'PIB pc', alias: 'pib_pc' },
        { code: 'FP.CPI.TOTL.ZG', name: 'Inflación', alias: 'inflacion' },
        { code: 'SL.UEM.TOTL.ZS', name: 'Desempleo', alias: 'desempleo' },
      ]),
      start: 2000,
      end: 2024,
    },
    position: { x: 0, y: 0 },
  };
  assert.deepEqual(
    inferNodeNumericColumns(wbNode, 'data', null),
    ['periodo', 'pib_pc', 'inflacion', 'desempleo']
  );
});

test('resolveMultipleOLSColumns skips periodo and selects all remaining Banco Mundial indicators', () => {
  const cols = ['periodo', 'pib_pc', 'inflacion', 'desempleo', 'ied_pib'];
  // Stale Wooldridge defaults should be ignored and mapped cleanly
  const resolved = resolveMultipleOLSColumns(cols, 'wage', 'educ,exper,tenure');
  assert.equal(resolved.y, 'pib_pc');
  assert.deepEqual(resolved.xs, ['inflacion', 'desempleo', 'ied_pib']);

  // Single indicator falls back to periodo as x
  const single = resolveMultipleOLSColumns(['periodo', 'inflacion'], 'wage', '');
  assert.equal(single.y, 'inflacion');
  assert.deepEqual(single.xs, ['periodo']);
});

test('resolveOLSColumns skips periodo when two or more indicators exist', () => {
  const res = resolveOLSColumns(['periodo', 'inflacion', 'desempleo'], 'consumo', 'ingreso');
  assert.equal(res.y, 'inflacion');
  assert.equal(res.x, 'desempleo');

  const single = resolveOLSColumns(['periodo', 'inflacion'], undefined, undefined);
  assert.equal(single.y, 'inflacion');
  assert.equal(single.x, 'periodo');
});

test('computeOLS handles 6 regressors in O(k) time without VIF factorial hang and deduplicates xCols', () => {
  const n = 40;
  const rows = Array.from({ length: n }, (_, i) => {
    const x1 = Math.sin(i * 0.4) * 5;
    const x2 = Math.cos(i * 0.3) * 3;
    const x3 = (i % 7) - 3;
    const x4 = Math.sin(i * 0.9) * 2;
    const x5 = (i * 0.2) - 4;
    const x6 = ((i * i) % 11) - 5;
    const y = 3 + 1.5 * x1 - 0.8 * x2 + 0.5 * x3 + 0.2 * x4 + 0.4 * x5 - 0.1 * x6 + Math.sin(i * 2.1) * 0.3;
    return { y, x1, x2, x3, x4, x5, x6 };
  });
  const ds: Dataset = {
    name: '6-var test',
    source: 'test',
    columns: ['y', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6'],
    numericColumns: ['y', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6'],
    rows,
  };
  const t0 = performance.now();
  const model = computeOLS(ds, 'y', ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x1'], 'HC3');
  const dt = performance.now() - t0;

  assert.equal(model.xCols.length, 6);
  assert.ok(model.r2 > 0.95);
  assert.ok(model.coefficients.slice(1).every((c) => typeof c.vif === 'number' && Number.isFinite(c.vif)));
  assert.ok(dt < 500, `Expected fast O(k) VIF computation, took ${dt.toFixed(1)}ms`);
});

test('computeOLS documents dropped NA rows clearly in notes', () => {
  const ds: Dataset = {
    name: 'NA test',
    source: 'test',
    columns: ['periodo', 'y', 'x1', 'x2'],
    numericColumns: ['periodo', 'y', 'x1', 'x2'],
    rows: [
      { periodo: 2000, y: 1, x1: 2, x2: null },
      { periodo: 2001, y: 2, x1: 3, x2: 1 },
      { periodo: 2002, y: 3, x1: 4, x2: 3 },
      { periodo: 2003, y: 5, x1: 5, x2: 2 },
      { periodo: 2004, y: 6, x1: 7, x2: 4 },
      { periodo: 2005, y: 8, x1: 8, x2: 6 },
      { periodo: 2006, y: 9, x1: 9, x2: 5 },
    ],
  };
  const model = computeOLS(ds, 'y', ['x1', 'x2'], 'HC3');
  assert.equal(model.n, 6);
  assert.ok(model.notes?.some((n) => n.includes('Se omitió 1 observación')));
});

test('inferNodeNumericColumns returns all executed Wooldridge columns and falls back cleanly on dataset change', () => {
  const allWage1Cols = [
    'wage', 'educ', 'exper', 'tenure', 'nonwhite', 'female', 'married', 'numdep',
    'smsa', 'northcen', 'south', 'west', 'construc', 'ndurman', 'trcommpu', 'trade',
    'services', 'profserv', 'profocc', 'clerocc', 'servocc', 'lwage', 'expersq', 'tenursq',
  ];
  const node: ProjectNode = {
    id: 'w1',
    type: 'wooldridge',
    node_version: '1.0.0',
    parameters: { dataset: 'wage1' },
    position: { x: 0, y: 0 },
  };
  const fakeRun: ExecutionRun = {
    runId: 'r1',
    timestamp: '',
    status: 'succeeded',
    nodes: {
      w1: {
        nodeId: 'w1',
        status: 'succeeded',
        datasets: {
          data: {
            name: 'wage1 (Wooldridge completo)',
            source: 'test',
            columns: allWage1Cols,
            numericColumns: allWage1Cols,
            rows: [],
            meta: { dataset: 'wage1', n: 526, cols: 24, live: 1 },
          },
        },
      },
    },
  };

  assert.deepEqual(inferNodeNumericColumns(node, 'data', fakeRun), allWage1Cols);
  assert.equal(inferNodeNumericColumns(node, 'data', fakeRun).length, 24);

  // If the user switches to hprice1 without re-running yet, do not show stale wage1 columns
  const switched: ProjectNode = { ...node, parameters: { dataset: 'hprice1' } };
  assert.deepEqual(
    inferNodeNumericColumns(switched, 'data', fakeRun),
    ['price', 'assess', 'bdrms', 'lotsize', 'sqrft', 'colonial', 'lprice', 'lassess', 'llotsize', 'lsqrft']
  );
});
