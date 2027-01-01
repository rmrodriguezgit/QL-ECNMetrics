import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeFitBand,
  computeResidualBand,
  computeResidualDistribution,
} from './regressionChart';
import { computeOLSFromArrays } from './stats';

test('simple OLS 95% IC band is narrowest at xMean and widens at extremes', () => {
  const xs = Array.from({ length: 21 }, (_, i) => i);
  const X = xs.map((x) => [1, x]);
  const noise = [1.2, -0.8, 0.4, -1.5, 0.9, -0.3, 1.1, -0.6, 0.2, 0.5, -0.1, -0.9, 1.3, -0.7, 0.3, -1.0, 0.8, -0.4, 0.6, -1.1, 0.7];
  const y = xs.map((x, i) => 5 + 2 * x + noise[i]);
  const ols = computeOLSFromArrays(y, X, ['Intercepto', 'x'], 'y', ['x'], 'classic', 'ols');

  const band = computeFitBand(ols, 41);
  assert.equal(band.isSimple, true);
  assert.equal(band.curve.length, 41);

  const mid = band.curve[20];
  const left = band.curve[0];
  const right = band.curve[40];
  const midWidth = mid.high - mid.low;
  const leftWidth = left.high - left.low;
  const rightWidth = right.high - right.low;

  assert.ok(midWidth > 0);
  assert.ok(leftWidth > midWidth);
  assert.ok(Math.abs(leftWidth - rightWidth) < 1e-9);
  for (let i = 0; i < y.length; i++) {
    assert.ok(band.obsLow[i] < ols.fitted[i]);
    assert.ok(band.obsHigh[i] > ols.fitted[i]);
  }
});

test('multiple OLS 95% IC band uses leverage and sorts monotonically along y_hat', () => {
  const n = 30;
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const x1 = i * 0.5;
    const x2 = Math.sin(i * 0.8) * 3 + (i % 5);
    const e = ((i * 7) % 11) - 5;
    X.push([1, x1, x2]);
    y.push(10 + 1.5 * x1 - 0.8 * x2 + e * 0.4);
  }
  const ols = computeOLSFromArrays(y, X, ['Intercepto', 'x1', 'x2'], 'y', ['x1', 'x2'], 'HC3', 'multiple_ols');
  const band = computeFitBand(ols);

  assert.equal(band.isSimple, false);
  assert.ok(band.curve.length >= 2);
  for (let i = 1; i < band.curve.length; i++) {
    assert.ok(band.curve[i].x >= band.curve[i - 1].x);
    assert.ok(band.curve[i].low <= band.curve[i].yHat);
    assert.ok(band.curve[i].high >= band.curve[i].yHat);
  }
});

test('residual band detects points outside +/- t*s and reports accurate insidePct', () => {
  const residuals = [-0.5, 0.2, 0.1, -0.3, 0.4, 5.0];
  const fake = {
    residuals,
    ssr: 20, // s = √(SSR / gl) = 1
    dfResid: 20,
  } as Parameters<typeof computeResidualBand>[0];
  const rb = computeResidualBand(fake);
  assert.ok(rb.halfWidth > 2.0 && rb.halfWidth < 2.2);
  assert.equal(rb.outside[5], true);
  assert.equal(rb.insideCount, 5);
  assert.ok(Math.abs(rb.insidePct - (5 / 6) * 100) < 1e-6);
});

test('residual distribution bins sum to n and normal curve peaks at 0', () => {
  const residuals = [-2.4, -1.8, -1.1, -0.7, -0.3, -0.1, 0.0, 0.2, 0.4, 0.8, 1.3, 1.9, 1.8];
  const dist = computeResidualDistribution(residuals, 41);
  const totalCount = dist.bins.reduce((acc, b) => acc + b.count, 0);
  assert.equal(totalCount, residuals.length);
  assert.ok(dist.sd > 0);
  assert.notEqual(dist.skewness, null);
  assert.notEqual(dist.excessKurtosis, null);

  // Peak of N(0, sd^2) curve is near x = 0
  const peak = dist.curve.reduce((best, pt) => (pt.y > best.y ? pt : best), dist.curve[0]);
  assert.ok(Math.abs(peak.x) < dist.binWidth);

  const empty = computeResidualDistribution([]);
  assert.equal(empty.bins.length, 0);
  assert.equal(empty.mean, 0);
});
