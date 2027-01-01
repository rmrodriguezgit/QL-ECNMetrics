import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ensureUniqueAliases,
  mergeWorldBankSeries,
  parseWorldBankIndicators,
  sanitizeAlias,
  serializeWorldBankIndicators,
  suggestAlias,
} from './worldbank.ts';

test('sanitizeAlias strips accents, punctuation, avoids periodo and leading digits', () => {
  assert.equal(sanitizeAlias('Inflación anual (%)', 'FP.CPI.TOTL.ZG'), 'inflacion_anual');
  assert.equal(sanitizeAlias('periodo', 'NY.GDP.PCAP.KD'), 'valor');
  assert.equal(sanitizeAlias('2020_PIB', 'X'), 'ind_2020_pib');
  assert.equal(sanitizeAlias('   ', 'NY.GDP.PCAP.KD'), 'ny_gdp_pcap_kd');
});

test('suggestAlias returns readable slugs for known and unknown indicators', () => {
  assert.equal(suggestAlias('NY.GDP.PCAP.KD'), 'pib_pc');
  assert.equal(suggestAlias('FP.CPI.TOTL.ZG'), 'inflacion');
  assert.equal(
    suggestAlias('SH.XPD.CHEX.GD.ZS', 'Gasto corriente en salud (% del PIB)'),
    'gasto_corriente_salud'
  );
});

test('ensureUniqueAliases deduplicates collisions and protects periodo', () => {
  const unique = ensureUniqueAliases([
    { code: 'A', name: 'A', alias: 'tasa' },
    { code: 'B', name: 'B', alias: 'tasa' },
    { code: 'C', name: 'C', alias: 'periodo' },
  ]);
  assert.deepEqual(
    unique.map((u) => u.alias),
    ['tasa', 'tasa_2', 'valor']
  );
});

test('parseWorldBankIndicators handles legacy single param and multi JSON list', () => {
  const legacy = parseWorldBankIndicators({ country: 'MEX', indicator: 'FP.CPI.TOTL.ZG' });
  assert.equal(legacy.length, 1);
  assert.equal(legacy[0].code, 'FP.CPI.TOTL.ZG');
  assert.equal(legacy[0].alias, 'inflacion');

  const multiRaw = serializeWorldBankIndicators([
    { code: 'NY.GDP.PCAP.KD', name: 'PIB per cápita', alias: 'pib_pc' },
    { code: 'SL.UEM.TOTL.ZS', name: 'Desempleo total', alias: 'desempleo_pct' },
  ]);
  const multi = parseWorldBankIndicators({ country: 'MEX', indicator: 'OLD', indicators: multiRaw });
  assert.equal(multi.length, 2);
  assert.equal(multi[0].alias, 'pib_pc');
  assert.equal(multi[1].alias, 'desempleo_pct');
});

test('mergeWorldBankSeries aligns multiple indicators by periodo with null gaps', () => {
  const ds = mergeWorldBankSeries(
    [
      {
        spec: { code: 'FP.CPI.TOTL.ZG', name: 'Inflación', alias: 'inflacion' },
        rows: [
          { periodo: 2020, valor: 3.4 },
          { periodo: 2021, valor: 5.7 },
          { periodo: 2022, valor: 7.9 },
        ],
      },
      {
        spec: { code: 'SL.UEM.TOTL.ZS', name: 'Desempleo', alias: 'desempleo' },
        rows: [
          { periodo: 2021, valor: 4.1 },
          { periodo: 2022, valor: 3.3 },
          { periodo: 2023, valor: 2.8 },
        ],
      },
    ],
    'MEX',
    2020,
    2023
  );

  assert.deepEqual(ds.columns, ['periodo', 'inflacion', 'desempleo']);
  assert.deepEqual(ds.numericColumns, ['periodo', 'inflacion', 'desempleo']);
  assert.equal(ds.rows.length, 4);
  assert.deepEqual(ds.rows[0], { periodo: 2020, inflacion: 3.4, desempleo: null });
  assert.deepEqual(ds.rows[1], { periodo: 2021, inflacion: 5.7, desempleo: 4.1 });
  assert.deepEqual(ds.rows[3], { periodo: 2023, inflacion: null, desempleo: 2.8 });
});
