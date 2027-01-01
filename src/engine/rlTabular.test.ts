import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { buildBlueprintFromJson, buildRuleBlueprint } from './brain';
import { executeProject } from './runner';
import { getOrderedReportSteps } from './report';
import { RL_PRESETS } from './rlPresets';

test('Cerebro Constructor builds new verified RL01 blueprint from uploaded JSON', async () => {
  const rawText = fs.readFileSync('public/assets/aistudio/quantlabs-refuerzo_8a3f69d8.json', 'utf8');
  const plan = buildBlueprintFromJson(rawText);
  assert.equal(plan.dropped.length, 0, `Unexpected dropped tools: ${JSON.stringify(plan.dropped)}`);
  assert.equal(plan.project.nodes.length, 5);
  assert.equal(plan.project.edges.length, 4);
  assert.equal(plan.project.lesson?.steps.length, 5);

  const run = await executeProject(plan.project);
  assert.equal(run.status, 'succeeded', `Run failed: ${JSON.stringify(Object.entries(run.nodes).filter(([, r]) => r.status !== 'succeeded'))}`);

  // n=2500 rows with regime_returns columns
  const dataNode = plan.project.nodes.find((n) => n.type === 'synthetic')!;
  assert.equal(run.nodes[dataNode.id].datasets?.data?.rows.length, 2500);

  // Q-learning, SARSA, and High-cost Q-learning all executed cleanly
  const agents = plan.project.nodes.filter((n) => n.type === 'rl_agent');
  assert.equal(agents.length, 3);
  for (const a of agents) {
    const res = run.nodes[a.id].rlTabular!;
    assert.equal(res.qTable.length, 9);
    assert.ok(res.nTrain > 1500 && res.nTest > 650);
    assert.ok(res.equityCurve.length > 650);
  }

  // Policy timing check: low-cost Q-learning stays Long in low volatility and exits (Cash/Short) in high volatility
  const lowCost = run.nodes[agents[0].id].rlTabular!;
  const highCost = run.nodes[agents[2].id].rlTabular!;
  assert.ok(highCost.costBps === 50 && lowCost.costBps === 5);
  const lowVolLong = lowCost.qTable.find((r) => r.stateBin === 0 && r.currentPos === 1)!;
  const highVolLong = lowCost.qTable.find((r) => r.stateBin === 2 && r.currentPos === 1)!;
  const highVolShort = lowCost.qTable.find((r) => r.stateBin === 2 && r.currentPos === -1)!;
  assert.equal(lowVolLong.bestAction, 1);
  assert.ok(highVolLong.bestAction <= 0);
  assert.ok(highVolShort.bestAction <= 0);

  // Higher cost (50 bps) creates a much larger Q-value penalty for flipping from Long to Short in low vol
  const lowCostGap = Math.abs(lowVolLong.qLong - lowVolLong.qShort);
  const highVolLong50 = highCost.qTable.find((r) => r.stateBin === 0 && r.currentPos === 1)!;
  const highCostGap = Math.abs(highVolLong50.qLong - highVolLong50.qShort);
  assert.ok(highCostGap > lowCostGap * 2, `Expected 50 bps switching gap (${highCostGap}) > 2x 5 bps gap (${lowCostGap})`);

  // Extreme cost (200 bps) teaches the agent to stay completely in cash (0 trades)
  const { computeRLTabular } = await import('./rlTabular');
  const extreme = computeRLTabular(run.nodes[dataNode.id].datasets!.data!, {
    method: 'q_learning', returns: 'retorno', state: 'volatilidad_20', bins: 3, cost_bps: 200,
    alpha: 0.01, gamma: 0.9, epsilon: 0.05, episodes: 200, fraction: 0.7, seed: 42,
  });
  assert.equal(extreme.positionChanges, 0);
  assert.equal(extreme.pctCash, 100);
});

test('RL01 preset executes and report orders Datos -> Agentes -> Comparativa', async () => {
  const preset = RL_PRESETS.find((p) => p.id === 'rl01-agente-activo-regimenes')!;
  assert.ok(preset);
  const run = await executeProject(preset.project);
  assert.equal(run.status, 'succeeded');

  const steps = getOrderedReportSteps(preset.project, run);
  assert.deepEqual(
    steps.map((s) => s.node.id),
    ['datos', 'agente', 'agente_sarsa', 'agente_costoso', 'reporte']
  );
  assert.equal(steps[0].section, '0 · Datos y regímenes');
  assert.equal(steps[1].section, '1 · Agentes de Aprendizaje por Refuerzo');
  assert.equal(steps[4].section, '2 · Comparativa RL vs. Comprar y mantener');
});

test('Cerebro Constructor builds RL blueprint from text prompt and drops unknown tools safely', () => {
  const textPlan = buildRuleBlueprint('Construye un agente de aprendizaje por refuerzo Q-learning y SARSA con regímenes');
  assert.equal(textPlan.project.nodes.length, 5);
  assert.ok(textPlan.project.nodes.some((n) => n.type === 'rl_agent'));

  const messy = buildBlueprintFromJson(
    JSON.stringify({
      title: 'Test mixto',
      nodes: [
        { id: 'a', type: 'synthetic', parameters: { scenario: 'regime_returns', n: 120, seed: 1 } },
        { id: 'b', type: 'herramienta_inexistente', parameters: {} },
      ],
      edges: [{ source: 'a', target: 'b' }],
    })
  );
  assert.equal(messy.project.nodes.length, 1);
  assert.equal(messy.dropped.length, 1);
  assert.equal(messy.dropped[0].tool, 'herramienta_inexistente');
});

test('RL02 yfinance SPY preset executes end-to-end and orders report cleanly', async () => {
  const preset = RL_PRESETS.find((p) => p.id === 'rl02-yfinance-spy')!;
  assert.ok(preset, 'RL02 preset should exist');
  const run = await executeProject(preset.project);
  assert.equal(run.status, 'succeeded', `RL02 failed: ${JSON.stringify(Object.entries(run.nodes).filter(([, r]) => r.status !== 'succeeded'))}`);

  const agents = preset.project.nodes.filter((n) => n.type === 'rl_agent');
  assert.equal(agents.length, 3);
  for (const a of agents) {
    const res = run.nodes[a.id].rlTabular!;
    assert.equal(res.returnsCol, 'simple_return');
    assert.equal(res.stateCol, 'bb_width');
    assert.equal(res.qTable.length, 9);
    assert.ok(res.nTrain > 1000 && res.nTest > 400);
    assert.ok(res.equityCurve.length > 400);
    // Labels should be ISO dates from SPY OHLCV instead of bare numeric indices
    assert.ok(res.equityCurve[0].label.includes('-'), `Expected date label, got ${res.equityCurve[0].label}`);
  }

  const steps = getOrderedReportSteps(preset.project, run);
  assert.deepEqual(
    steps.map((s) => s.node.id),
    ['datos_spy', 'ret_spy', 'vol_spy', 'agente_spy', 'agente_spy_sarsa', 'agente_spy_costoso', 'reporte_spy']
  );
  assert.equal(steps[3].section, '1 · Agentes de Aprendizaje por Refuerzo');
  assert.equal(steps[6].section, '2 · Comparativa RL vs. Comprar y mantener');
});

test('computeRLTabular skips null warmup rows instead of coercing to zero', async () => {
  const { computeRLTabular } = await import('./rlTabular');
  const rows = Array.from({ length: 100 }, (_, i) => ({
    periodo: i + 1,
    fecha: `2024-01-${String((i % 28) + 1).padStart(2, '0')}`,
    simple_return: i < 10 ? null : Math.sin(i / 5) * 0.01,
    bb_width: i < 15 ? null : 0.02 + Math.abs(Math.cos(i / 7)) * 0.03,
  }));
  const res = computeRLTabular(
    {
      name: 'Test Nulls',
      source: 'unit',
      columns: ['periodo', 'fecha', 'simple_return', 'bb_width'],
      numericColumns: ['periodo', 'simple_return', 'bb_width'],
      rows,
    },
    { method: 'q_learning', returns: 'simple_return', state: 'bb_width', bins: 3, cost_bps: 5, episodes: 30, fraction: 0.7, seed: 42 }
  );
  assert.equal(res.nTrain + res.nTest, 85);
});

