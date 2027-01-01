import assert from 'node:assert/strict';
import test from 'node:test';
import * as XLSX from 'xlsx';
import { loadReferenceDataset } from './datasets';
import { generateRandomDataset, RANDOM_DISTRIBUTIONS } from './randomGen';
import { inferNodeNumericColumns } from './schema';
import { parseCSV } from './stats';
import { ProjectNode } from './types';
import { WOOLDRIDGE_CATALOG } from './wooldridgeCatalog';
import {
  ensureUniqueTickerAliases,
  mergeYFinanceSeries,
  parseYFinanceTickers,
  suggestTickerAlias,
} from './yfinance';

test('yfinance helpers suggest, deduplicate, parse, and merge series with date gaps', () => {
  assert.equal(suggestTickerAlias('^GSPC'), 'sp500');
  assert.equal(suggestTickerAlias('^MXX'), 'ipc_mexico');
  assert.equal(suggestTickerAlias('NVDA'), 'nvda');

  const unique = ensureUniqueTickerAliases([
    { ticker: '^GSPC', name: 'S&P 500', alias: 'indice' },
    { ticker: '^IXIC', name: 'NASDAQ', alias: 'indice' },
    { ticker: 'AAPL', name: 'Apple', alias: 'periodo' },
  ]);
  assert.deepEqual(
    unique.map((u) => u.alias),
    ['indice', 'indice_2', 'valor']
  );

  const parsed = parseYFinanceTickers({
    tickers: JSON.stringify([
      { ticker: 'aapl', name: 'Apple Inc.', alias: 'apple' },
      { ticker: 'msft', name: 'Microsoft', alias: 'msft' },
    ]),
  });
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].ticker, 'AAPL');

  const ds = mergeYFinanceSeries(
    [
      {
        spec: { ticker: '^GSPC', name: 'S&P 500', alias: 'sp500' },
        rows: [
          { periodo: 1, fecha: '2024-01-01', valor: 4700 },
          { periodo: 2, fecha: '2024-01-08', valor: 4780 },
        ],
      },
      {
        spec: { ticker: 'BTC-USD', name: 'Bitcoin', alias: 'btc' },
        rows: [
          { periodo: 1, fecha: '2024-01-08', valor: 46500 },
          { periodo: 2, fecha: '2024-01-15', valor: 42000 },
        ],
      },
    ],
    '2024-01-01',
    '2024-01-15',
    '1wk',
    'adjclose'
  );
  assert.deepEqual(ds.columns, ['periodo', 'fecha', 'sp500', 'btc']);
  assert.deepEqual(ds.numericColumns, ['periodo', 'sp500', 'btc']);
  assert.equal(ds.rows.length, 3);
  assert.equal(ds.rows[0].btc, null);
  assert.equal(ds.rows[1].sp500, 4780);
  assert.equal(ds.rows[1].btc, 46500);
  assert.equal(ds.rows[2].sp500, null);
});

test('all 115 Wooldridge catalog entries load cleanly with documented columns', () => {
  assert.equal(WOOLDRIDGE_CATALOG.length, 115);
  for (const meta of WOOLDRIDGE_CATALOG) {
    const ds = loadReferenceDataset(meta.id);
    assert.ok(ds.rows.length > 0, `${meta.id} debe tener filas`);
    assert.equal(ds.rows.length, meta.n, `${meta.id} debe coincidir en tamaño muestral n=${meta.n}`);
    for (const col of meta.columns) {
      assert.ok(
        ds.columns.includes(col),
        `${meta.id} debe incluir la columna documentada "${col}" (tiene: ${ds.columns.join(', ')})`
      );
    }
  }
});

test('random_gen supports all 11 distributions, deterministic seeds, and validation errors', () => {
  assert.equal(RANDOM_DISTRIBUTIONS.length, 11);
  for (const spec of RANDOM_DISTRIBUTIONS) {
    const ds1 = generateRandomDataset({
      distribution: spec.id,
      param1: spec.params[0]?.defaultValue ?? 1,
      param2: spec.params[1]?.defaultValue ?? 1,
      n: 60,
      cols: 2,
      col_name: 'muestra',
      seed: 77,
    });
    const ds2 = generateRandomDataset({
      distribution: spec.id,
      param1: spec.params[0]?.defaultValue ?? 1,
      param2: spec.params[1]?.defaultValue ?? 1,
      n: 60,
      cols: 2,
      col_name: 'muestra',
      seed: 77,
    });
    assert.equal(ds1.rows.length, 60, `${spec.id} n=60`);
    assert.deepEqual(ds1.columns, ['obs', 'muestra1', 'muestra2']);
    assert.deepEqual(ds1.rows, ds2.rows, `${spec.id} debe ser reproducible con semilla`);
    for (const r of ds1.rows) {
      assert.ok(typeof r.muestra1 === 'number' && Number.isFinite(r.muestra1), `${spec.id} finito`);
      assert.ok(typeof r.muestra2 === 'number' && Number.isFinite(r.muestra2), `${spec.id} finito`);
    }
  }

  assert.throws(
    () => generateRandomDataset({ distribution: 'uniform', param1: 10, param2: 5, n: 20, seed: 1 }),
    /Uniforme/
  );
  assert.throws(
    () => generateRandomDataset({ distribution: 'normal', param1: 0, param2: 0, n: 20, seed: 1 }),
    /desviación estándar/i
  );
  assert.throws(
    () => generateRandomDataset({ distribution: 'poisson', param1: -2, n: 20, seed: 1 }),
    /λ/
  );
});

test('parseCSV handles TSV, semicolon, escaped quotes, and Excel SheetJS round-trip', () => {
  const tsv = 'periodo\t"ingreso, neto"\tconsumo\n2020\t100\t80\n2021\t110\t88';
  const dsTsv = parseCSV(tsv, 'TSV');
  assert.deepEqual(dsTsv.columns, ['periodo', 'ingreso, neto', 'consumo']);
  assert.equal(dsTsv.rows.length, 2);
  assert.equal(dsTsv.rows[1].consumo, 88);

  const semi = 'x;y\n1;2.5\n2;"4.5"';
  const dsSemi = parseCSV(semi, 'Semi');
  assert.deepEqual(dsSemi.columns, ['x', 'y']);
  assert.equal(dsSemi.rows[1].y, 4.5);

  const wb = XLSX.utils.book_new();
  const ws = XLSX.utils.json_to_sheet([
    { anio: 2021, pib: 100, inf: 5.1 },
    { anio: 2022, pib: 104, inf: 7.9 },
    { anio: 2023, pib: 108, inf: 4.7 },
  ]);
  XLSX.utils.book_append_sheet(wb, ws, 'Macro');
  const csv = XLSX.utils.sheet_to_csv(wb.Sheets.Macro);
  const dsExcel = parseCSV(csv, 'Libro Excel');
  assert.deepEqual(dsExcel.numericColumns, ['anio', 'pib', 'inf']);
  assert.equal(dsExcel.rows.length, 3);
  assert.equal(dsExcel.rows[2].inf, 4.7);
});

test('schema.inferNodeNumericColumns exposes live columns for yfinance, wooldridge, and random_gen', () => {
  const yfNode: ProjectNode = {
    id: 'yf1',
    type: 'yfinance',
    node_version: '1.0.0',
    label: 'Yahoo',
    position: { x: 0, y: 0 },
    parameters: {
      tickers: JSON.stringify([
        { ticker: '^GSPC', name: 'S&P 500', alias: 'sp500' },
        { ticker: 'AAPL', name: 'Apple', alias: 'aapl' },
      ]),
    },
  };
  assert.deepEqual(inferNodeNumericColumns(yfNode, 'data', null), ['periodo', 'sp500', 'aapl']);

  const wNode: ProjectNode = {
    id: 'w1',
    type: 'wooldridge',
    node_version: '1.0.0',
    label: 'Wooldridge',
    position: { x: 0, y: 0 },
    parameters: { dataset: 'phillips' },
  };
  assert.deepEqual(
    inferNodeNumericColumns(wNode, 'data', null),
    ['year', 'unem', 'inf', 'inf_1', 'unem_1', 'cinf', 'cunem']
  );

  const voteNode: ProjectNode = {
    ...wNode,
    id: 'w_vote1',
    parameters: { dataset: 'vote1' },
  };
  assert.deepEqual(inferNodeNumericColumns(voteNode, 'data', null), [
    'district',
    'democA',
    'voteA',
    'expendA',
    'expendB',
    'prtystrA',
    'lexpendA',
    'lexpendB',
    'shareA',
  ]);

  const rNode: ProjectNode = {
    id: 'r1',
    type: 'random_gen',
    node_version: '1.0.0',
    label: 'Aleatorios',
    position: { x: 0, y: 0 },
    parameters: { cols: 3, col_name: 'z' },
  };
  assert.deepEqual(inferNodeNumericColumns(rNode, 'data', null), ['obs', 'z1', 'z2', 'z3']);
});
