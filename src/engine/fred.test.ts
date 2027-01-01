import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ensureUniqueFredAliases,
  FRED_ITEMS,
  mergeFredSeries,
  parseFredSeries,
  suggestFredAlias,
} from './fred';
import { inferNodeNumericColumns } from './schema';
import { ProjectNode } from './types';

test('fred helpers parse legacy and multi-series lists, suggest and deduplicate aliases', () => {
  assert.ok(FRED_ITEMS.length >= 200);
  assert.equal(suggestFredAlias('DGS10'), 'bono_10y');

  const legacy = parseFredSeries({ series: 'UNRATE' });
  assert.equal(legacy.length, 1);
  assert.equal(legacy[0].id, 'UNRATE');

  const multi = parseFredSeries({
    series_list: JSON.stringify([
      { id: 'dgs10', name: 'Tesoro 10A', alias: 'tasa' },
      { id: 'unrate', name: 'Desempleo', alias: 'tasa' },
      { id: 'cpiaucsl', name: 'CPI', alias: 'periodo' },
    ]),
  });
  const unique = ensureUniqueFredAliases(multi);
  assert.deepEqual(
    unique.map((s) => s.alias),
    ['tasa', 'tasa_2', 'valor']
  );
});

test('mergeFredSeries aligns annual series by periodo and raw series by fecha', () => {
  const annual = mergeFredSeries(
    [
      {
        spec: { id: 'DGS10', name: 'Tesoro 10A', alias: 'tbond_10y' },
        frequencyLabel: 'Anual',
        rows: [
          { periodo: 2022, valor: 2.95 },
          { periodo: 2023, valor: 3.96 },
        ],
      },
      {
        spec: { id: 'UNRATE', name: 'Desempleo', alias: 'unrate' },
        frequencyLabel: 'Anual',
        rows: [
          { periodo: 2023, valor: 3.63 },
          { periodo: 2024, valor: 4.02 },
        ],
      },
    ],
    'annual',
    2022,
    2024
  );
  assert.deepEqual(annual.columns, ['periodo', 'tbond_10y', 'unrate']);
  assert.equal(annual.rows.length, 3);
  assert.equal(annual.rows[0].unrate, null);
  assert.equal(annual.rows[1].tbond_10y, 3.96);
  assert.equal(annual.rows[1].unrate, 3.63);
  assert.equal(annual.rows[2].tbond_10y, null);

  const raw = mergeFredSeries(
    [
      {
        spec: { id: 'DGS10', name: 'Tesoro 10A', alias: 'dgs10' },
        frequencyLabel: 'Original',
        rows: [{ periodo: 1, fecha: '2024-01-02', valor: 3.95 }],
      },
      {
        spec: { id: 'DGS2', name: 'Tesoro 2A', alias: 'dgs2' },
        frequencyLabel: 'Original',
        rows: [
          { periodo: 1, fecha: '2024-01-02', valor: 4.33 },
          { periodo: 2, fecha: '2024-01-03', valor: 4.35 },
        ],
      },
    ],
    'raw',
    2024,
    2024
  );
  assert.deepEqual(raw.columns, ['periodo', 'fecha', 'dgs10', 'dgs2']);
  assert.equal(raw.rows.length, 2);
  assert.equal(raw.rows[1].dgs10, null);
  assert.equal(raw.rows[1].dgs2, 4.35);
});

test('schema.inferNodeNumericColumns exposes live FRED aliases before execution', () => {
  const fredNode: ProjectNode = {
    id: 'f1',
    type: 'fred',
    node_version: '1.0.0',
    label: 'FRED',
    position: { x: 0, y: 0 },
    parameters: {
      series_list: JSON.stringify([
        { id: 'DGS10', name: 'Tesoro 10A', alias: 'tbond_10y' },
        { id: 'UNRATE', name: 'Desempleo', alias: 'desempleo' },
      ]),
    },
  };
  assert.deepEqual(inferNodeNumericColumns(fredNode, 'data', null), [
    'periodo',
    'tbond_10y',
    'desempleo',
  ]);
});
