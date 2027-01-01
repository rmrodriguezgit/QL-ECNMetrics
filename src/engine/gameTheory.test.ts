import test from 'node:test';
import assert from 'node:assert/strict';
import { computeGameTheory } from './gameTheory';
import { executeProject } from './runner';
import { APP_VERSION } from './catalog';

test('nash_2x2 solves Prisoner Dilemma and Matching Pennies accurately', () => {
  const pd = computeGameTheory({ model: 'nash_2x2', nash_preset: 'prisoner' });
  assert.equal(pd.model, 'nash_2x2');
  if (pd.model === 'nash_2x2') {
    assert.equal(pd.pureEquilibria.length, 1);
    assert.equal(pd.pureEquilibria[0].i, 1);
    assert.equal(pd.pureEquilibria[0].j, 1);
    assert.equal(pd.pureEquilibria[0].isPareto, false);
    assert.equal(pd.mixedEquilibrium.exists, false);
    assert.ok(pd.dominatedJ1.length === 1);
  }

  const mp = computeGameTheory({ model: 'nash_2x2', nash_preset: 'matching_pennies' });
  assert.equal(mp.model, 'nash_2x2');
  if (mp.model === 'nash_2x2') {
    assert.equal(mp.pureEquilibria.length, 0);
    assert.equal(mp.mixedEquilibrium.exists, true);
    assert.ok(Math.abs((mp.mixedEquilibrium.p ?? 0) - 0.5) < 1e-6);
    assert.ok(Math.abs((mp.mixedEquilibrium.q ?? 0) - 0.5) < 1e-6);
  }
});

test('cournot, stackelberg, and bertrand satisfy canonical oligopoly formulas', () => {
  const c = computeGameTheory({ model: 'cournot', a: 100, b: 1, c1: 10, c2: 10 });
  assert.equal(c.model, 'cournot');
  if (c.model === 'cournot') {
    assert.ok(Math.abs(c.q1 - 30) < 1e-6);
    assert.ok(Math.abs(c.q2 - 30) < 1e-6);
    assert.ok(Math.abs(c.price - 40) < 1e-6);
    assert.ok(Math.abs(c.pi1 - 900) < 1e-6);
  }

  const s = computeGameTheory({ model: 'stackelberg', a: 100, b: 1, c1: 10, c2: 10 });
  assert.equal(s.model, 'stackelberg');
  if (s.model === 'stackelberg') {
    assert.ok(Math.abs(s.q1 - 45) < 1e-6);
    assert.ok(Math.abs(s.q2 - 22.5) < 1e-6);
    assert.ok(s.leaderAdvantage > 0);
    assert.ok(s.followerDelta < 0);
  }

  const bHom = computeGameTheory({ model: 'bertrand', bertrand_mode: 'homogeneous', a: 100, b: 1, c1: 10, c2: 10 });
  assert.equal(bHom.model, 'bertrand');
  if (bHom.model === 'bertrand') {
    assert.ok(Math.abs(bHom.p1 - 10) < 1e-6);
    assert.ok(Math.abs(bHom.pi1) < 1e-6);
  }

  const bDiff = computeGameTheory({ model: 'bertrand', bertrand_mode: 'differentiated', a: 100, b: 2, d: 1, c1: 10, c2: 10 });
  assert.equal(bDiff.model, 'bertrand');
  if (bDiff.model === 'bertrand') {
    assert.ok(bDiff.p1 > 10);
    assert.ok(bDiff.monopolyP1 !== null && bDiff.monopolyP1 > bDiff.p1);
  }
});

test('zero_sum, repeated_pd, auction, replicator, and shapley work accurately', () => {
  // Zero-sum RPS (value = 0, uniform ~1/3)
  const zs = computeGameTheory({ model: 'zero_sum', zs_preset: 'rps' });
  assert.equal(zs.model, 'zero_sum');
  if (zs.model === 'zero_sum') {
    assert.ok(Math.abs(zs.value) < 0.08);
  }

  // Repeated PD critical discount factor: (5-3)/(5-1) = 0.5
  const rpd = computeGameTheory({ model: 'repeated_pd', pd_T: 5, pd_R: 3, pd_P: 1, pd_S: 0, pd_delta: 0.85, pd_rounds: 10 });
  assert.equal(rpd.model, 'repeated_pd');
  if (rpd.model === 'repeated_pd') {
    assert.ok(Math.abs(rpd.deltaGrim - 0.5) < 1e-6);
    assert.equal(rpd.coopSustainableGrim, true);
    assert.equal(rpd.history.length, 10);
  }

  // Auction Revenue Equivalence Theorem: E[R_FPSB] == E[R_SPSB]
  const auc = computeGameTheory({ model: 'auction', auc_n: 4, auc_vmin: 0, auc_vmax: 100, auc_val: 80 });
  assert.equal(auc.model, 'auction');
  if (auc.model === 'auction') {
    assert.ok(Math.abs(auc.fpsbBidAtSample - 60) < 1e-6);
    assert.ok(Math.abs(auc.expectedRevenueFPSB - auc.expectedRevenueSPSB) < 1e-6);
    assert.ok(Math.abs(auc.expectedRevenueSPSB - 60) < 1e-6);
  }

  // Replicator Hawk-Dove: ESS at (3-5)/((0-1)+(3-5)) = -2/-3 = 2/3
  const rep = computeGameTheory({ model: 'replicator', rep_preset: 'hawk_dove', rep_x0: 0.2, rep_T: 10 });
  assert.equal(rep.model, 'replicator');
  if (rep.model === 'replicator') {
    const interior = rep.restPoints.find((r) => r.x > 0 && r.x < 1);
    assert.ok(interior && Math.abs(interior.x - 2 / 3) < 1e-6);
    assert.equal(interior?.stability, 'ESS (estable)');
  }

  // Shapley efficiency: sum(phi) == v(N)
  const sh = computeGameTheory({ model: 'shapley', sh_v1: 0, sh_v2: 0, sh_v3: 0, sh_v12: 4, sh_v13: 5, sh_v23: 6, sh_v123: 12 });
  assert.equal(sh.model, 'shapley');
  if (sh.model === 'shapley') {
    const sum = sh.shapleyValues[0] + sh.shapleyValues[1] + sh.shapleyValues[2];
    assert.ok(Math.abs(sum - 12) < 1e-6);
    assert.equal(sh.isSuperadditive, true);
    assert.equal(sh.isInCore, true);
  }
});

test('game_theory executes inside DAG runner cleanly', async () => {
  const res = await executeProject({
    schema_version: '1.0.0',
    app_version: APP_VERSION,
    title: 'Test TJ',
    nodes: [
      { id: 'gt1', type: 'game_theory', node_version: '1.0.0', parameters: { model: 'cournot', a: 100, b: 1, c1: 10, c2: 10 }, position: { x: 0, y: 0 } },
    ],
    edges: [],
  });
  assert.equal(res.status, 'succeeded');
  assert.equal(res.nodes.gt1.output?.type, 'game_theory');
});
