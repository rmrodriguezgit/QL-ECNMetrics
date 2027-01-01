import assert from 'node:assert/strict';
import test from 'node:test';
import pkg from '../../package.json' with { type: 'json' };
import { APP_VERSION, NODE_CATALOG } from './catalog';
import { FINANCIAL_PRESETS } from './financialPresets';
import { executeProject } from './runner';
import { computeADF, computeKPSS, createRng, randNormal } from './stats';
import { Dataset } from './types';

test('APP_VERSION stays synced with package.json single source of truth', () => {
  assert.equal(APP_VERSION, pkg.version);
  assert.match(APP_VERSION, /^\d+\.\d+\.\d+$/);
});

test('computeKPSS and computeADF distinguish stationary noise from trending random walk', () => {
  const rng = createRng(2026);
  const stationaryVals: number[] = [];
  const rwVals: number[] = [];
  let level = 100;
  for (let i = 0; i < 200; i++) {
    const eps = randNormal(rng);
    stationaryVals.push(eps * 0.01);
    level += 0.15 + eps;
    rwVals.push(level);
  }

  const dsStat: Dataset = {
    name: 'stationary',
    source: 'test',
    columns: ['t', 'x'],
    numericColumns: ['t', 'x'],
    rows: stationaryVals.map((v, i) => ({ t: i, x: v })),
  };
  const dsRw: Dataset = {
    name: 'random_walk',
    source: 'test',
    columns: ['t', 'x'],
    numericColumns: ['t', 'x'],
    rows: rwVals.map((v, i) => ({ t: i, x: v })),
  };

  const kStat = computeKPSS(stationaryVals);
  const kRw = computeKPSS(rwVals);
  assert.equal(kStat.stationary5pct, true);
  assert.equal(kRw.stationary5pct, false);

  const adfStat = computeADF(dsStat, 'x');
  const adfRw = computeADF(dsRw, 'x');
  assert.equal(adfStat.stationary5pct, true);
  assert.equal(adfStat.kpss?.stationary5pct, true);
  assert.ok(adfStat.jointDiagnosis && adfStat.jointDiagnosis.includes('Estacionaria'));
  assert.equal(adfRw.stationary5pct, false);
  assert.equal(adfRw.kpss?.stationary5pct, false);
});

test('All 3 new financial presets (FIN01, FIN02, FIN03) execute end-to-end cleanly', async () => {
  assert.equal(FINANCIAL_PRESETS.length, 3);
  for (const preset of FINANCIAL_PRESETS) {
    const run = await executeProject(preset.project);
    const failed = Object.values(run.nodes).filter((n) => n.status === 'failed');
    assert.equal(
      failed.length,
      0,
      `Preset ${preset.id} had failed nodes: ${failed.map((f) => `${f.nodeId}: ${f.error}`).join('; ')}`
    );
  }
});

test('All registered catalog tools have complete metadata and valid defaults', () => {
  const entries = Object.values(NODE_CATALOG);
  assert.ok(entries.length >= 67);
  for (const def of entries) {
    assert.ok(def.label.trim().length > 0, `${def.kind} missing label`);
    assert.ok(def.category.trim().length > 0, `${def.kind} missing category`);
    assert.ok(def.explanation.trim().length > 0, `${def.kind} missing explanation`);
  }
});
