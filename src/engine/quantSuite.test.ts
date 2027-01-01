import test from 'node:test';
import assert from 'node:assert/strict';
import {
  alignMultiTickerBars,
  buildMultiTickerResult,
  computeCorrelationAndCov,
  generateSyntheticMultiOHLCV,
} from './multiTicker';
import { computePortfolioOptimization } from './portfolio';
import { computeGarch, computeSarimax, computeVarCoint } from './econometricsSuite';
import { computeMonteCarlo, computeMonteCarloFromMulti, computeRiskMetricsFromMulti, computeStatTestsBattery } from './riskMetrics';
import { QUANT_PRESETS } from './quantPresets';
import { executeProject } from './runner';
import { Dataset } from './types';

function makeMultiFixture(tickers: string[] = ['AAPL', 'MSFT', 'NVDA', 'GOOGL'], bars = 260, benchmark = 'SPY') {
  const fetchList = benchmark ? Array.from(new Set([...tickers, benchmark])) : tickers;
  const raw = generateSyntheticMultiOHLCV(fetchList, bars, '1d');
  return buildMultiTickerResult(raw, tickers, '1d', 'ffill', 'fixture', 9, 21, 0.04, benchmark);
}

test('multi_ticker aligns dates (inner & ffill), starts Base-100 at 100, and computes symmetric correlation', () => {
  const tickers = ['AAPL', 'MSFT', 'SPY'];
  const raw = generateSyntheticMultiOHLCV(tickers, 180, '1d');
  const asymmetric = {
    ...raw,
    MSFT: raw.MSFT.filter((_, i) => i % 15 !== 0),
  };
  const alignedInner = alignMultiTickerBars(asymmetric, tickers, 'inner');
  const alignedFfill = alignMultiTickerBars(asymmetric, tickers, 'ffill');
  assert.ok(alignedInner.dates.length < alignedFfill.dates.length, 'ffill should preserve more dates than inner');

  const multi = buildMultiTickerResult(asymmetric, ['AAPL', 'MSFT'], '1d', 'ffill', 'test', 9, 21, 0.04, 'SPY');
  assert.deepEqual(multi.tickers, ['AAPL', 'MSFT'], 'Benchmark SPY must be excluded from investable tickers');
  assert.equal(multi.benchmarkTicker, 'SPY');
  assert.ok(multi.benchmarkSummary && multi.benchmarkSeries && multi.benchmarkReturns);
  assert.equal(multi.benchmarkCorr?.length, 2);

  for (const t of ['AAPL', 'MSFT']) {
    assert.ok(Math.abs(multi.seriesByTicker[t].base100[0] - 100) < 1e-6, `Base-100 for ${t} must start at 100`);
    const snap = multi.summaries.find((c) => c.ticker === t);
    assert.ok(snap, `Summary row missing for ${t}`);
    assert.ok(Number.isFinite(snap.annualizedReturn));
    assert.ok(Number.isFinite(snap.rsi14));
  }
  const { corrMatrix } = computeCorrelationAndCov(multi.tickers, multi.returnsByTicker, 252);
  for (let i = 0; i < multi.tickers.length; i++) {
    assert.ok(Math.abs(corrMatrix[i][i] - 1) < 1e-6, 'Correlation diagonal must be 1');
    for (let j = 0; j < multi.tickers.length; j++) {
      assert.ok(Math.abs(corrMatrix[i][j] - corrMatrix[j][i]) < 1e-6, 'Correlation matrix must be symmetric');
    }
  }
});

test('portfolio_opt weights sum to 1, GMVP variance <= 1/N, Risk Parity balances risk, and OOS backtest is valid', () => {
  const multi = makeMultiFixture(['SPY', 'QQQ', 'GLD', 'TLT', 'BTC-USD'], 300);
  const res = computePortfolioOptimization(multi, {
    benchmarkTicker: 'SPY',
    rfAnnual: 0.04,
    covEstimator: 'ledoit_wolf',
    allowShort: false,
    minWeight: 0,
    maxWeight: 0.6,
    mcSamples: 800,
    rebalance: 'monthly',
    feeBps: 5,
    slippageBps: 2,
    trainRatio: 0.7,
    blViews: 'GLD>TLT:0.03',
  });

  assert.ok(!res.tickers.includes('SPY'), 'Benchmark SPY must NOT be part of optimized portfolio weights');
  assert.equal(res.benchmarkTicker, 'SPY');
  assert.ok(res.benchmarkPoint && Number.isFinite(res.benchmarkPoint.vol) && Number.isFinite(res.benchmarkPoint.ret));
  assert.equal(res.portfolios.length, 5);
  for (const p of res.portfolios) {
    assert.equal(p.weights.length, res.tickers.length);
    const sumW = p.weights.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sumW - 1) < 1e-5, `${p.id} weights sum=${sumW}`);
    assert.ok(Number.isFinite(p.volatility) && p.volatility > 0, `${p.id} volatility invalid`);
    assert.ok(Number.isFinite(p.sharpe), `${p.id} sharpe invalid`);
    assert.ok(Number.isFinite(p.finalValue10k) && p.finalValue10k > 0, `${p.id} finalValue10k invalid`);
  }

  const gmvp = res.portfolios.find((p) => p.id === 'gmvp')!;
  const eq = res.portfolios.find((p) => p.id === 'equal_weight')!;
  assert.ok(gmvp.volatility <= eq.volatility + 1e-6, 'GMVP volatility must be <= Equal Weight');

  const rp = res.portfolios.find((p) => p.id === 'risk_parity')!;
  const rpRange = Math.max(...rp.riskContributions) - Math.min(...rp.riskContributions);
  assert.ok(rpRange < 0.25, `Risk Parity contributions should be reasonably balanced (range=${rpRange})`);
  assert.ok(res.frontierCurve.length > 5, 'Frontier curve should be populated');
  assert.ok(res.backtest.length > 50, 'Backtest series should be populated');
});

test('SARIMAX (manual & auto_select with shift(1) exog), GARCH family, and VAR/Coint run cleanly', () => {
  const multi = makeMultiFixture(['AAPL', 'MSFT', 'SPY'], 220);
  const ds: Dataset = multi.dataset;
  const priceCol = 'AAPL';
  const retCol = 'AAPL_ret';

  const cleanRows = ds.rows.slice(1).map((r, i) => ({
    ...r,
    [retCol]: multi.returnsByTicker.AAPL[i] ?? 0,
    exog_sig: Math.sin(i / 7),
  }));
  const enriched: Dataset = {
    ...ds,
    rows: cleanRows,
    columns: [...ds.columns, retCol, 'exog_sig'],
    numericColumns: [...ds.numericColumns, retCol, 'exog_sig'],
  };

  const sManual = computeSarimax(enriched, {
    column: retCol,
    exogCols: ['exog_sig'],
    p: 1,
    d: 0,
    q: 1,
    P: 0,
    D: 0,
    Q: 0,
    s: 5,
    horizon: 8,
    autoSelect: false,
  });
  assert.equal(sManual.forecast.length, 8);
  assert.ok(Number.isFinite(sManual.aic));
  assert.ok(sManual.exogCols.includes('exog_sig'), 'Exogenous column exog_sig should be recorded');
  assert.ok(sManual.notes.some((n) => n.includes('shift(1)')), 'Notes must document anti-leakage shift(1)');

  const sAuto = computeSarimax(enriched, {
    column: retCol,
    p: 1,
    d: 0,
    q: 1,
    horizon: 6,
    autoSelect: true,
  });
  assert.equal(sAuto.forecast.length, 6);
  assert.ok(Number.isFinite(sAuto.bic));

  const gRes = computeGarch(enriched, {
    column: retCol,
    variant: 'GJR-GARCH',
    dist: 't',
    horizon: 10,
    compareVariants: true,
  });
  assert.ok(Number.isFinite(gRes.aic) && Number.isFinite(gRes.bic));
  assert.ok(Number.isFinite(gRes.persistence) && gRes.persistence >= 0 && gRes.persistence < 1.05);
  assert.equal(gRes.forecastVolPct.length, 10);
  assert.ok((gRes.comparison ?? []).length >= 3, 'GARCH comparison should include GARCH, EGARCH, GJR-GARCH');

  const egRes = computeGarch(enriched, {
    column: retCol,
    variant: 'EGARCH',
    dist: 't',
    horizon: 5,
    compareVariants: false,
  });
  assert.ok(Number.isFinite(egRes.aic));

  const vc = computeVarCoint(ds, [priceCol, 'MSFT', 'SPY'], 2);
  assert.ok(vc.grangerPValues.length > 0, 'Granger causality table should be non-empty');
  assert.ok(vc.engleGranger && Number.isFinite(vc.engleGranger.adfTau));
});

test('risk_metrics, stat_tests, and monte_carlo satisfy core mathematical invariants', () => {
  const multi = makeMultiFixture(['AAPL', 'MSFT', 'SPY'], 240);
  const port = computePortfolioOptimization(multi, { mcSamples: 500, trainRatio: 0.7 });
  const rm = computeRiskMetricsFromMulti(multi, port, 0.04, 'SPY');
  assert.ok(rm.rows.length >= multi.tickers.length + 1);
  for (const row of rm.rows) {
    assert.ok(Number.isFinite(row.sharpe), `${row.label} Sharpe must be finite`);
    assert.ok(Number.isFinite(row.sortino), `${row.label} Sortino must be finite`);
    assert.ok(Number.isFinite(row.alphaJensen), `${row.label} Jensen alpha must be finite`);
    assert.ok(row.cvar95 + 1e-8 >= row.var95Hist, `${row.label} CVaR95 must be >= VaR95 Hist`);
  }

  assert.ok(rm.rows.some((r) => r.kind === 'Benchmark' && r.label === 'SPY'), 'Risk matrix must include separate Benchmark row');

  const st = computeStatTestsBattery(multi.dataset, ['AAPL', 'MSFT']);
  assert.equal(st.items.length, 2);
  assert.ok(st.items[0].recommendation.length > 0);

  const mcMulti = computeMonteCarloFromMulti(multi, {
    defaultAsset: 'AAPL',
    method: 'gbm',
    horizonDays: 30,
    pathsCount: 250,
    seed: 99,
  });
  assert.ok((mcMulti.availableAssets ?? []).includes('AAPL') && (mcMulti.availableAssets ?? []).includes('MSFT'));
  assert.equal(mcMulti.benchmarkTicker, 'SPY');
  assert.ok(mcMulti.benchmarkSim && mcMulti.benchmarkSim.bands.length === 31);
  assert.ok(mcMulti.simulationsByAsset && mcMulti.simulationsByAsset.MSFT);
  for (const b of mcMulti.bands) {
    assert.ok(b.p5 <= b.p50 + 1e-8 && b.p50 <= b.p95 + 1e-8, 'Monte Carlo quantiles must be ordered');
  }

  const mcBoot = computeMonteCarlo(multi.dataset, {
    column: 'AAPL',
    method: 'bootstrap',
    horizonDays: 20,
    pathsCount: 200,
    seed: 77,
  });
  assert.equal(mcBoot.bands.length, 21);
});

test('all 4 QUANT_PRESETS (Q01-Q04) execute end-to-end with zero failed nodes', async () => {
  assert.equal(QUANT_PRESETS.length, 4);
  for (const preset of QUANT_PRESETS) {
    const run = await executeProject(preset.project);
    const failed = Object.values(run.nodes).filter((r) => r.status === 'failed');
    assert.equal(
      failed.length,
      0,
      `Preset ${preset.module} had failed nodes: ${failed.map((f) => `${f.nodeId}: ${f.error}`).join('; ')}`
    );
  }
});
