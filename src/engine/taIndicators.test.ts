import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeEMASeries,
  computeSMASeries,
  computeTechnicalIndicator,
  computeWilderRSISeries,
  generateSyntheticOHLCV,
  TA_TOOL_CONTRACTS,
} from './taIndicators';
import { TA_PRESETS } from './taPresets';
import { executeProject } from './runner';
import { Dataset } from './types';

function makeSimpleDataset(closes: number[], opens?: number[], highs?: number[], lows?: number[], volumes?: number[]): Dataset {
  return {
    name: 'Test OHLCV',
    source: 'unit-test',
    columns: ['periodo', 'fecha', 'Open', 'High', 'Low', 'Close', 'Volume'],
    numericColumns: ['periodo', 'Open', 'High', 'Low', 'Close', 'Volume'],
    rows: closes.map((c, i) => ({
      periodo: i + 1,
      fecha: `2024-01-${String((i % 28) + 1).padStart(2, '0')}`,
      Open: opens ? opens[i] : c,
      High: highs ? highs[i] : c + 1,
      Low: lows ? lows[i] : Math.max(0.1, c - 1),
      Close: c,
      Volume: volumes ? volumes[i] : 1000 + i * 50,
    })),
  };
}

test('TA_TOOL_CONTRACTS registers all 13 indicators with metadata', () => {
  const keys = Object.keys(TA_TOOL_CONTRACTS);
  assert.equal(keys.length, 13);
  for (const k of keys) {
    const c = TA_TOOL_CONTRACTS[k as keyof typeof TA_TOOL_CONTRACTS];
    assert.ok(c.requiredColumns.length > 0);
    assert.ok(c.generatedColumns.length > 0);
    assert.ok(c.warmupFormula.length > 0);
  }
});

test('simple_return, log_return, cumulative_return and RLA satisfy mathematical identities', () => {
  const ds = makeSimpleDataset([100, 110, 99, 121, 133.1]);
  const r1 = computeTechnicalIndicator('simple_return', ds, { column: 'Close', periods: 1 });
  assert.equal(r1.dataset.rows[0].simple_return, null);
  assert.ok(Math.abs(Number(r1.dataset.rows[1].simple_return) - 0.1) < 1e-6);
  assert.ok(Math.abs(Number(r1.dataset.rows[2].simple_return) - (-0.1)) < 1e-6);

  const rLog = computeTechnicalIndicator('log_return', r1.dataset, { column: 'Close', periods: 1 });
  assert.equal(rLog.dataset.rows[0].log_return, null);
  assert.ok(Math.abs(Number(rLog.dataset.rows[1].log_return) - Math.log(1.1)) < 1e-5);

  const rCR = computeTechnicalIndicator('cumulative_return', rLog.dataset, { return_col: 'simple_return', base_value: 100 });
  const rRLA = computeTechnicalIndicator('cumulative_log_return', rCR.dataset, { column: 'log_return', input_mode: 'log_return', window: 0 });

  const lastRow = rRLA.dataset.rows[rRLA.dataset.rows.length - 1];
  const expectedRLA = Math.log(133.1 / 100);
  assert.ok(Math.abs(Number(lastRow.rla) - expectedRLA) < 1e-4, `RLA=${lastRow.rla} vs ${expectedRLA}`);
  assert.ok(Math.abs(Number(lastRow.rla_simple_equiv) - Number(lastRow.cumulative_return)) < 1e-4);
  assert.ok(Math.abs(Number(lastRow.cumulative_equity) - 133.1) < 1e-2);
});

test('SMA, EMA (adjust=false/true) and hybrid EMA/SMA crossover signals', () => {
  const prices = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
  const sma3 = computeSMASeries(prices, 3);
  assert.equal(sma3[0], null);
  assert.equal(sma3[1], null);
  assert.equal(sma3[2], 11);
  assert.equal(sma3[10], 19);

  const emaFalse = computeEMASeries(prices, 3, false);
  const emaTrue = computeEMASeries(prices, 3, true);
  assert.ok(emaFalse[0] === 10 && emaTrue[0] === 10);
  assert.ok(Math.abs((emaFalse[1] as number) - 10.5) < 1e-9); // alpha=0.5
  assert.ok(Math.abs((emaTrue[1] as number) - (10 * 0.5 + 11) / 1.5) < 1e-9);

  const syn = generateSyntheticOHLCV({ ticker: 'BTC-USD', n: 120, seed: 202 });
  const cross = computeTechnicalIndicator('ma_crossover', syn, {
    column: 'Close',
    fast_type: 'EMA',
    fast_window: 9,
    slow_type: 'SMA',
    slow_window: 21,
  });
  assert.ok(cross.generatedColumns.includes('ma_spread'));
  assert.ok(cross.generatedColumns.includes('ma_signal'));
  assert.ok(cross.generatedColumns.includes('ma_regime'));
  const signals = cross.dataset.rows.map((r) => Number(r.ma_signal));
  assert.ok(signals.every((s) => s === -1 || s === 0 || s === 1));
});

test('Wilder RSI bounds [0,100], states, and ma_regime filter signal', () => {
  const up = Array.from({ length: 30 }, (_, i) => 100 + i * 2);
  const rsiUp = computeWilderRSISeries(up, 14);
  assert.equal(rsiUp[13], null);
  assert.equal(rsiUp[14], 100);

  const syn = generateSyntheticOHLCV({ ticker: 'SPY', n: 120, seed: 101 });
  const cross = computeTechnicalIndicator('ma_crossover', syn, { fast_type: 'EMA', fast_window: 9, slow_type: 'SMA', slow_window: 21 });
  const rsi = computeTechnicalIndicator('rsi', cross.dataset, { window: 14, overbought: 70, oversold: 30 });
  assert.ok(rsi.generatedColumns.includes('rsi_filter_signal'));
  for (const row of rsi.dataset.rows) {
    if (row.rsi_value !== null) {
      const v = Number(row.rsi_value);
      assert.ok(v >= 0 && v <= 100);
      if (v >= 70) assert.equal(row.rsi_state, 'overbought');
      else if (v <= 30) assert.equal(row.rsi_state, 'oversold');
      else assert.equal(row.rsi_state, 'neutral');
    }
  }
});

test('MACD and Bollinger Bands formulas are exact', () => {
  const ds = generateSyntheticOHLCV({ ticker: 'AAPL', n: 100, seed: 303 });
  const macd = computeTechnicalIndicator('macd', ds, { fast_period: 12, slow_period: 26, signal_period: 9 });
  assert.equal(macd.warmupPeriod, 33);
  const lastM = macd.dataset.rows[macd.dataset.rows.length - 1];
  assert.ok(Math.abs(Number(lastM.macd_line) - Number(lastM.macd_signal) - Number(lastM.macd_hist)) < 1e-3);

  const bb = computeTechnicalIndicator('bollinger_bands', ds, { window: 20, num_std: 2 });
  const lastB = bb.dataset.rows[bb.dataset.rows.length - 1];
  const expectedWidth = (Number(lastB.bb_upper) - Number(lastB.bb_lower)) / Number(lastB.bb_middle);
  assert.ok(Math.abs(Number(lastB.bb_width) - expectedWidth) < 1e-4);
  const expectedPctB = (Number(lastB.Close) - Number(lastB.bb_lower)) / (Number(lastB.bb_upper) - Number(lastB.bb_lower));
  assert.ok(Math.abs(Number(lastB.bb_pct_b) - expectedPctB) < 1e-3);
});

test('VWAP and volume indicators (OBV, vol_ratio, MFI, CMF)', () => {
  const ds = makeSimpleDataset(
    Array.from({ length: 30 }, (_, i) => 100 + Math.sin(i / 2) * 5 + i * 0.2),
    Array.from({ length: 30 }, (_, i) => 100 + Math.sin(i / 2) * 5 + i * 0.2 - 0.5),
    Array.from({ length: 30 }, (_, i) => 102 + Math.sin(i / 2) * 5 + i * 0.2),
    Array.from({ length: 30 }, (_, i) => 98 + Math.sin(i / 2) * 5 + i * 0.2),
    Array.from({ length: 30 }, (_, i) => (i === 25 ? 10000 : 1000))
  );
  const vw = computeTechnicalIndicator('vwap', ds, { window: 10 });
  assert.equal(vw.dataset.rows[0].vwap, null);
  assert.ok(typeof vw.dataset.rows[10].vwap === 'number');

  const vi = computeTechnicalIndicator('volume_indicators', vw.dataset, { vol_window: 10, mfi_window: 14, spike_threshold: 1.5 });
  assert.equal(vi.dataset.rows[25].vol_spike, 1);
  assert.ok(Number(vi.dataset.rows[25].vol_ratio) > 3);
  const lastMfi = Number(vi.dataset.rows[29].mfi);
  const lastCmf = Number(vi.dataset.rows[29].cmf);
  assert.ok(lastMfi >= 0 && lastMfi <= 100);
  assert.ok(lastCmf >= -1 && lastCmf <= 1);
});

test('candlestick_patterns detects Doji, Hammer, Engulfing and Morning Star', () => {
  // idx 0: bearish candle, idx 1: small doji, idx 2: bullish recovery -> Morning Star
  // idx 3: bearish candle, idx 4: bullish engulfing -> pat_engulfing = 1
  // idx 5: hammer (small body near top, long lower shadow)
  const opens  = [110, 99.9, 100, 108, 101, 106];
  const closes = [100, 100.0, 107, 102, 110, 107];
  const highs  = [111, 102, 108, 109, 111, 107.2];
  const lows   = [99, 98, 99, 101, 100.5, 100];
  const ds = makeSimpleDataset(closes, opens, highs, lows);
  const cp = computeTechnicalIndicator('candlestick_patterns', ds, { doji_threshold: 0.1 });
  assert.equal(cp.dataset.rows[1].pat_doji, 1);
  assert.equal(cp.dataset.rows[2].pat_morning_star, 1);
  assert.equal(cp.dataset.rows[4].pat_engulfing, 1);
  assert.equal(cp.dataset.rows[5].pat_hammer, 1);
});

test('Anti-data-leakage shift(1) guarantees zero look-ahead bias under future price mutation', () => {
  const base = generateSyntheticOHLCV({ ticker: 'SPY', n: 80, seed: 77 });
  const mutated: Dataset = {
    ...base,
    rows: base.rows.map((r, i) =>
      i === 50 ? { ...r, Close: Number(r.Close) * 5, High: Number(r.High) * 5, Low: Number(r.Low) * 5 } : { ...r }
    ),
  };

  for (const kind of ['sma', 'rsi', 'macd', 'bollinger_bands', 'log_return'] as const) {
    const a = computeTechnicalIndicator(kind, base, { anti_leakage: 'shift1', nan_policy: 'keep' });
    const b = computeTechnicalIndicator(kind, mutated, { anti_leakage: 'shift1', nan_policy: 'keep' });
    assert.equal(a.antiLeakageApplied, true);
    for (const col of a.generatedColumns) {
      // At t=50, shifted feature MUST only depend on t<=49 -> identical despite t=50 spike!
      assert.equal(
        a.dataset.rows[50][col],
        b.dataset.rows[50][col],
        `Look-ahead leak detected in ${kind}.${col} at t=50`
      );
    }
  }
});

test('nan_policy supports keep, drop, and bfill_warmup with accurate droppedWarmupRows', () => {
  const ds = generateSyntheticOHLCV({ ticker: 'SPY', n: 60, seed: 55 });
  const keep = computeTechnicalIndicator('sma', ds, { window: 10, nan_policy: 'keep' });
  assert.equal(keep.dataset.rows.length, 60);
  assert.equal(keep.droppedWarmupRows, 9);
  assert.equal(keep.dataset.rows[0].sma_10, null);

  const drop = computeTechnicalIndicator('sma', ds, { window: 10, nan_policy: 'drop' });
  assert.equal(drop.dataset.rows.length, 51);
  assert.equal(drop.droppedWarmupRows, 9);
  assert.ok(typeof drop.dataset.rows[0].sma_10 === 'number');

  const bfill = computeTechnicalIndicator('sma', ds, { window: 10, nan_policy: 'bfill_warmup' });
  assert.equal(bfill.dataset.rows.length, 60);
  assert.equal(bfill.dataset.rows[0].sma_10, bfill.dataset.rows[9].sma_10);
});

test('All 4 TA presets execute end-to-end without error', async () => {
  assert.equal(TA_PRESETS.length, 4);
  for (const preset of TA_PRESETS) {
    const run = await executeProject(preset.project);
    for (const node of preset.project.nodes) {
      const res = run.nodes[node.id];
      assert.ok(res, `Preset ${preset.id} missing result for ${node.id}`);
      assert.equal(res.status, 'succeeded', `Preset ${preset.id} node ${node.id} failed: ${res.error}`);
    }
  }
});
