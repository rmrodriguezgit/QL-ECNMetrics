import { useState } from 'react';
import { MultiTickerResult } from '../engine/multiTicker';
import { PortfolioOptResult } from '../engine/portfolio';
import { GarchResult, SarimaxResult, VarCointResult } from '../engine/econometricsSuite';
import { MonteCarloResult, RiskMetricsResult, StatTestsResult } from '../engine/riskMetrics';

const SERIES_COLORS = ['#6cc9ac', '#facc15', '#60a5fa', '#f472b6', '#a78bfa', '#fb923c', '#38bdf8', '#4ade80'];

function fmt(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

function pct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

/* ==================== 1. MULTI-TICKER VIEW ==================== */

export function MultiTickerView({ data, compact = false }: { data: MultiTickerResult; compact?: boolean }) {
  const [normMode, setNormMode] = useState<'base100' | 'rla'>('base100');
  const [indTab, setIndTab] = useState<'rsi' | 'macd' | 'bb' | 'vwap'>('rsi');
  const allIndicatorTickers = data.benchmarkTicker && data.benchmarkSeries
    ? [...data.tickers, data.benchmarkTicker]
    : data.tickers;
  const [selectedTicker, setSelectedTicker] = useState<string>(data.tickers[0] ?? '');
  const activeTk =
    selectedTicker === data.benchmarkTicker && data.benchmarkSeries
      ? selectedTicker
      : data.seriesByTicker[selectedTicker]
        ? selectedTicker
        : data.tickers[0];

  const W = 780;
  const H = compact ? 160 : 250;
  const pad = { l: 48, r: 18, t: 18, b: 26 };
  const innerW = W - pad.l - pad.r;
  const innerH = H - pad.t - pad.b;

  const seriesValues = data.tickers.map((t) =>
    normMode === 'base100' ? data.seriesByTicker[t].base100 : data.seriesByTicker[t].rlaPct
  );
  const benchVals =
    data.benchmarkTicker && data.benchmarkSeries
      ? normMode === 'base100'
        ? data.benchmarkSeries.base100
        : data.benchmarkSeries.rlaPct
      : null;
  const allVals = [...seriesValues.flat(), ...(benchVals ?? [])];
  const yMin = Math.min(...allVals, normMode === 'base100' ? 95 : -5);
  const yMax = Math.max(...allVals, normMode === 'base100' ? 105 : 5);
  const ySpan = Math.max(1e-6, yMax - yMin);
  const n = data.dates.length;
  const toX = (i: number) => pad.l + (n > 1 ? (i / (n - 1)) * innerW : innerW / 2);
  const toY = (v: number) => pad.t + innerH - ((v - yMin) / ySpan) * innerH;

  // Indicator sub-chart for selectedTicker (full width)
  const indSeries =
    activeTk === data.benchmarkTicker && data.benchmarkSeries
      ? data.benchmarkSeries
      : activeTk
        ? data.seriesByTicker[activeTk]
        : undefined;
  const renderIndicatorSvg = () => {
    if (!indSeries) return null;
    const h2 = 230;
    const ih = h2 - pad.t - pad.b;
    let lines: { color: string; vals: (number | null)[]; label: string; dash?: string }[] = [];
    let refLines: { val: number; color: string; label: string }[] = [];
    if (indTab === 'rsi') {
      lines = [{ color: '#60a5fa', vals: indSeries.rsi, label: 'RSI(14)' }];
      refLines = [
        { val: 70, color: '#f87171', label: '70' },
        { val: 30, color: '#6cc9ac', label: '30' },
      ];
    } else if (indTab === 'macd') {
      lines = [
        { color: '#6cc9ac', vals: indSeries.macdLine, label: 'MACD' },
        { color: '#facc15', vals: indSeries.macdSignal, label: 'Signal' },
      ];
      refLines = [{ val: 0, color: '#475569', label: '0' }];
    } else if (indTab === 'bb') {
      lines = [
        { color: '#e4edf5', vals: indSeries.close, label: 'Close' },
        { color: '#facc15', vals: indSeries.bbUpper, label: 'BB Sup', dash: '3,3' },
        { color: '#60a5fa', vals: indSeries.bbMiddle, label: 'BB Mid' },
        { color: '#facc15', vals: indSeries.bbLower, label: 'BB Inf', dash: '3,3' },
      ];
    } else {
      lines = [
        { color: '#e4edf5', vals: indSeries.close, label: 'Close' },
        { color: '#a78bfa', vals: indSeries.vwap, label: 'VWAP(20)' },
        { color: '#6cc9ac', vals: indSeries.emaFast, label: 'EMA Fast', dash: '3,2' },
        { color: '#facc15', vals: indSeries.smaSlow, label: 'SMA Slow', dash: '4,2' },
      ];
    }
    const nums = lines.flatMap((l) => l.vals.filter((v): v is number => v !== null && Number.isFinite(v)));
    refLines.forEach((r) => nums.push(r.val));
    const mn = indTab === 'rsi' ? 0 : Math.min(...nums, 0);
    const mx = indTab === 'rsi' ? 100 : Math.max(...nums, 1);
    const sp = Math.max(1e-6, mx - mn);
    const sy = (v: number) => pad.t + ih - ((v - mn) / sp) * ih;
    return (
      <svg viewBox={`0 0 ${W} ${h2}`} className="w-full bg-[#0d1520] border border-[#243549] rounded-md">
        {refLines.map((rl) => (
          <g key={rl.label}>
            <line x1={pad.l} y1={sy(rl.val)} x2={W - pad.r} y2={sy(rl.val)} stroke={rl.color} strokeDasharray="3,3" strokeWidth={0.9} opacity={0.65} />
            <text x={pad.l - 6} y={sy(rl.val) + 3} textAnchor="end" fontSize={10} fill={rl.color}>{rl.label}</text>
          </g>
        ))}
        <text x={pad.l - 6} y={pad.t + 8} textAnchor="end" fontSize={9} fill="#6e88a1">{fmt(mx, 1)}</text>
        <text x={pad.l - 6} y={h2 - pad.b} textAnchor="end" fontSize={9} fill="#6e88a1">{fmt(mn, 1)}</text>
        {lines.map((ln) => {
          const pts = ln.vals
            .map((v, i) => (v !== null && Number.isFinite(v) ? `${toX(i).toFixed(1)},${sy(v).toFixed(1)}` : null))
            .filter(Boolean)
            .join(' ');
          return pts ? (
            <polyline key={ln.label} fill="none" stroke={ln.color} strokeWidth={1.7} strokeDasharray={ln.dash} points={pts} />
          ) : null;
        })}
        <text x={pad.l} y={12} fontSize={10} fill="#98b0c7">
          {activeTk}{activeTk === data.benchmarkTicker ? ' (Benchmark)' : ''} · {lines.map((l) => l.label).join(' / ')}
        </text>
        <text x={pad.l} y={h2 - 6} fontSize={9} fill="#6e88a1">{data.dates[0]}</text>
        <text x={W - pad.r} y={h2 - 6} textAnchor="end" fontSize={9} fill="#6e88a1">{data.dates[n - 1]}</text>
      </svg>
    );
  };

  return (
    <div className="space-y-5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
          <div className="text-[11px] text-[#98b0c7]">
            {data.dates.length} sesiones · Alineación: {data.align} · {data.sourceNote}
            {data.benchmarkTicker ? ` · Benchmark aparte: ${data.benchmarkTicker} (excluido del portafolio)` : ''}
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setNormMode('base100')}
            className={`px-2 py-1 rounded border text-[11px] ${normMode === 'base100' ? 'border-[#6cc9ac] bg-[#1a352c] text-[#6cc9ac]' : 'border-[#243549] text-[#98b0c7]'}`}
          >
            Base 100
          </button>
          <button
            type="button"
            onClick={() => setNormMode('rla')}
            className={`px-2 py-1 rounded border text-[11px] ${normMode === 'rla' ? 'border-[#6cc9ac] bg-[#1a352c] text-[#6cc9ac]' : 'border-[#243549] text-[#98b0c7]'}`}
          >
            RLA Acum. (%)
          </button>
        </div>
      </div>

      {/* Normalized overlaid chart */}
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full bg-[#0d1520] border border-[#243549] rounded-md">
        <line x1={pad.l} y1={toY(normMode === 'base100' ? 100 : 0)} x2={W - pad.r} y2={toY(normMode === 'base100' ? 100 : 0)} stroke="#334155" strokeDasharray="3,3" strokeWidth={1} />
        <text x={pad.l - 6} y={pad.t + 8} textAnchor="end" fontSize={9} fill="#98b0c7">{fmt(yMax, 1)}</text>
        <text x={pad.l - 6} y={pad.t + innerH} textAnchor="end" fontSize={9} fill="#98b0c7">{fmt(yMin, 1)}</text>
        {data.tickers.map((t, idx) => {
          const vals = seriesValues[idx];
          const pts = vals.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');
          return <polyline key={t} fill="none" stroke={SERIES_COLORS[idx % SERIES_COLORS.length]} strokeWidth={1.7} points={pts} />;
        })}
        {benchVals && (
          <polyline
            fill="none"
            stroke="#e2e8f0"
            strokeWidth={1.6}
            strokeDasharray="6,3"
            opacity={0.9}
            points={benchVals.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(' ')}
          />
        )}
        <text x={pad.l} y={H - 6} fontSize={9} fill="#6e88a1">{data.dates[0]}</text>
        <text x={W - pad.r} y={H - 6} textAnchor="end" fontSize={9} fill="#6e88a1">{data.dates[n - 1]}</text>
      </svg>

      <div className="flex flex-wrap gap-3 text-[11px]">
        {data.tickers.map((t, idx) => (
          <span key={t} className="inline-flex items-center gap-1.5 font-mono text-[#cbd5e1]">
            <span className="w-2.5 h-2.5 rounded-sm" style={{ backgroundColor: SERIES_COLORS[idx % SERIES_COLORS.length] }} />
            {t}
          </span>
        ))}
        {data.benchmarkTicker && (
          <span className="inline-flex items-center gap-1.5 font-mono text-[#e2e8f0] border-l border-[#334155] pl-3">
            <span className="w-4 border-t-2 border-dashed border-[#e2e8f0]" />
            {data.benchmarkTicker} (Benchmark)
          </span>
        )}
      </div>

      {/* Comparative side-by-side TA metrics table */}
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] border-collapse font-mono tabular-nums">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1.5 pr-2 text-left font-sans">Ticker</th>
              <th className="py-1.5 px-1.5 text-right">Cierre</th>
              <th className="py-1.5 px-1.5 text-right">Ret. Anual</th>
              <th className="py-1.5 px-1.5 text-right">Vol. Anual</th>
              <th className="py-1.5 px-1.5 text-right">RLA Total</th>
              <th className="py-1.5 px-1.5 text-right">RSI(14)</th>
              <th className="py-1.5 px-1.5 text-left font-sans">MACD</th>
              <th className="py-1.5 px-1.5 text-left font-sans">Bollinger</th>
              <th className="py-1.5 px-1.5 text-left font-sans">EMA/SMA</th>
              <th className="py-1.5 pl-1.5 text-right">MFI</th>
            </tr>
          </thead>
          <tbody>
            {data.summaries.map((s) => (
              <tr key={s.ticker} className="border-b border-[#1c2b3d] hover:bg-[#172334]/60">
                <td className="py-1.5 pr-2 font-semibold text-[#e4edf5]">{s.ticker}</td>
                <td className="py-1.5 px-1.5 text-right text-[#cbd5e1]">{fmt(s.lastClose, 2)}</td>
                <td className={`py-1.5 px-1.5 text-right ${s.annualizedReturn >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{pct(s.annualizedReturn, 1)}</td>
                <td className="py-1.5 px-1.5 text-right text-[#cbd5e1]">{pct(s.annualizedVol, 1)}</td>
                <td className={`py-1.5 px-1.5 text-right ${s.rlaTotal >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{pct(Math.exp(s.rlaTotal) - 1, 1)}</td>
                <td className={`py-1.5 px-1.5 text-right ${s.rsi14 >= 70 ? 'text-[#f87171]' : s.rsi14 <= 30 ? 'text-[#6cc9ac]' : 'text-[#cbd5e1]'}`}>{fmt(s.rsi14, 1)}</td>
                <td className={`py-1.5 px-1.5 font-sans ${s.macdTrend === 'Alcista' ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{s.macdTrend}</td>
                <td className="py-1.5 px-1.5 font-sans text-[#98b0c7] whitespace-nowrap">{s.bbPosition}</td>
                <td className={`py-1.5 px-1.5 font-sans ${s.maRegime === 'Alcista' ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{s.maRegime}</td>
                <td className="py-1.5 pl-1.5 text-right text-[#cbd5e1]">{fmt(s.mfi14, 0)}</td>
              </tr>
            ))}
            {data.benchmarkSummary && (
              <tr className="border-t-2 border-[#3b526b] bg-[#162232]/80">
                <td className="py-1.5 pr-2 font-semibold text-[#e2e8f0] whitespace-nowrap">
                  {data.benchmarkSummary.ticker}{' '}
                  <span className="text-[9px] font-sans uppercase tracking-wide text-[#98b0c7] ml-1">Bench</span>
                </td>
                <td className="py-1.5 px-1.5 text-right text-[#cbd5e1]">{fmt(data.benchmarkSummary.lastClose, 2)}</td>
                <td className={`py-1.5 px-1.5 text-right ${data.benchmarkSummary.annualizedReturn >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{pct(data.benchmarkSummary.annualizedReturn, 1)}</td>
                <td className="py-1.5 px-1.5 text-right text-[#cbd5e1]">{pct(data.benchmarkSummary.annualizedVol, 1)}</td>
                <td className={`py-1.5 px-1.5 text-right ${data.benchmarkSummary.rlaTotal >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{pct(Math.exp(data.benchmarkSummary.rlaTotal) - 1, 1)}</td>
                <td className={`py-1.5 px-1.5 text-right ${data.benchmarkSummary.rsi14 >= 70 ? 'text-[#f87171]' : data.benchmarkSummary.rsi14 <= 30 ? 'text-[#6cc9ac]' : 'text-[#cbd5e1]'}`}>{fmt(data.benchmarkSummary.rsi14, 1)}</td>
                <td className={`py-1.5 px-1.5 font-sans ${data.benchmarkSummary.macdTrend === 'Alcista' ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{data.benchmarkSummary.macdTrend}</td>
                <td className="py-1.5 px-1.5 font-sans text-[#98b0c7] whitespace-nowrap">{data.benchmarkSummary.bbPosition}</td>
                <td className={`py-1.5 px-1.5 font-sans ${data.benchmarkSummary.maRegime === 'Alcista' ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{data.benchmarkSummary.maRegime}</td>
                <td className="py-1.5 pl-1.5 text-right text-[#cbd5e1]">{fmt(data.benchmarkSummary.mfi14, 0)}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {!compact && (
        <div className="space-y-5">
          {/* Synchronized Indicator Panel — FULL WIDTH */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] font-medium text-[#98b0c7] mr-1">Indicador Técnico:</span>
                {(['rsi', 'macd', 'bb', 'vwap'] as const).map((tab) => (
                  <button
                    key={tab}
                    type="button"
                    onClick={() => setIndTab(tab)}
                    className={`px-2.5 py-1 rounded border text-[10px] uppercase font-medium ${indTab === tab ? 'border-[#6cc9ac] bg-[#1a352c] text-[#6cc9ac]' : 'border-[#243549] text-[#98b0c7] hover:text-[#e4edf5]'}`}
                  >
                    {tab}
                  </button>
                ))}
              </div>
              <select
                value={activeTk}
                onChange={(e) => setSelectedTicker(e.target.value)}
                className="bg-[#0d1520] border border-[#243549] rounded px-2.5 py-1 text-[11px] text-[#e4edf5]"
              >
                {allIndicatorTickers.map((t) => (
                  <option key={t} value={t}>
                    {t}{t === data.benchmarkTicker ? ' (Benchmark)' : ''}
                  </option>
                ))}
              </select>
            </div>
            {renderIndicatorSvg()}
          </div>

          {/* Correlation Heatmap — BELOW indicator chart */}
          <div className="space-y-2">
            <div className="text-[11px] font-medium text-[#98b0c7]">
              Matriz de Correlación de Rendimientos (activos invertibles{data.benchmarkTicker ? ` y referencia ${data.benchmarkTicker}` : ''})
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
                <thead>
                  <tr>
                    <th className="p-1.5 text-left text-[#6e88a1]" />
                    {data.tickers.map((t) => (
                      <th key={t} className="p-1.5 text-center text-[#98b0c7]">{t}</th>
                    ))}
                    {data.benchmarkTicker && data.benchmarkCorr && (
                      <th className="p-1.5 text-center text-[#e2e8f0] border-l-2 border-[#3b526b]">
                        {data.benchmarkTicker} (Ref)
                      </th>
                    )}
                  </tr>
                </thead>
                <tbody>
                  {data.tickers.map((rowT, i) => (
                    <tr key={rowT}>
                      <td className="p-1.5 text-[#98b0c7] font-semibold">{rowT}</td>
                      {data.tickers.map((colT, j) => {
                        const val = data.corrMatrix[i]?.[j] ?? 0;
                        const alpha = Math.min(0.85, Math.abs(val) * 0.75);
                        const bg = val >= 0 ? `rgba(108, 201, 172, ${alpha})` : `rgba(248, 113, 113, ${alpha})`;
                        return (
                          <td
                            key={colT}
                            className="p-1.5 text-center border border-[#141f2e] text-[#f8fafc]"
                            style={{ backgroundColor: bg }}
                          >
                            {val.toFixed(2)}
                          </td>
                        );
                      })}
                      {data.benchmarkTicker && data.benchmarkCorr && (
                        (() => {
                          const val = data.benchmarkCorr[i] ?? 0;
                          const alpha = Math.min(0.85, Math.abs(val) * 0.75);
                          const bg = val >= 0 ? `rgba(148, 163, 184, ${alpha * 0.75})` : `rgba(248, 113, 113, ${alpha})`;
                          return (
                            <td
                              className="p-1.5 text-center border border-[#141f2e] border-l-2 border-l-[#3b526b] text-[#f8fafc]"
                              style={{ backgroundColor: bg }}
                            >
                              {val.toFixed(2)}
                            </td>
                          );
                        })()
                      )}
                    </tr>
                  ))}
                  {data.benchmarkTicker && data.benchmarkCorr && (
                    <tr className="border-t-2 border-[#3b526b]">
                      <td className="p-1.5 text-[#e2e8f0] font-semibold whitespace-nowrap">{data.benchmarkTicker} (Ref)</td>
                      {data.tickers.map((colT, j) => {
                        const val = data.benchmarkCorr?.[j] ?? 0;
                        const alpha = Math.min(0.85, Math.abs(val) * 0.75);
                        const bg = val >= 0 ? `rgba(148, 163, 184, ${alpha * 0.75})` : `rgba(248, 113, 113, ${alpha})`;
                        return (
                          <td
                            key={colT}
                            className="p-1.5 text-center border border-[#141f2e] text-[#f8fafc]"
                            style={{ backgroundColor: bg }}
                          >
                            {val.toFixed(2)}
                          </td>
                        );
                      })}
                      <td
                        className="p-1.5 text-center border border-[#141f2e] border-l-2 border-l-[#3b526b] text-[#f8fafc]"
                        style={{ backgroundColor: 'rgba(148, 163, 184, 0.55)' }}
                      >
                        1.00
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/* ==================== 2. PORTFOLIO OPTIMIZATION (MARKOWITZ) VIEW ==================== */

export function PortfolioOptView({ data, compact = false }: { data: PortfolioOptResult; compact?: boolean }) {
  const [selectedPortId, setSelectedPortId] = useState<'gmvp' | 'max_sharpe' | 'risk_parity' | 'equal_weight' | 'black_litterman'>('max_sharpe');
  const activePort = data.portfolios.find((p) => p.id === selectedPortId) ?? data.portfolios[0];

  const W = 780;
  const H = 315;
  const pad = { l: 52, r: 24, t: 22, b: 34 };
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;

  const allVols = [
    ...data.mcCloud.map((p) => p.volatility),
    ...data.frontierCurve.map((p) => p.volatility),
    ...data.assetPoints.map((p) => p.vol),
    ...(data.benchmarkPoint ? [data.benchmarkPoint.vol] : []),
    0,
  ];
  const allRets = [
    ...data.mcCloud.map((p) => p.expectedReturn),
    ...data.frontierCurve.map((p) => p.expectedReturn),
    ...data.assetPoints.map((p) => p.ret),
    ...(data.benchmarkPoint ? [data.benchmarkPoint.ret] : []),
    data.rfAnnual,
  ];
  const vMin = 0;
  const vMax = Math.max(...allVols) * 1.08 || 0.3;
  const rMin = Math.min(...allRets) - 0.02;
  const rMax = Math.max(...allRets) + 0.03;
  const px = (v: number) => pad.l + ((v - vMin) / Math.max(1e-6, vMax - vMin)) * iw;
  const py = (r: number) => pad.t + ih - ((r - rMin) / Math.max(1e-6, rMax - rMin)) * ih;

  const sharpes = data.mcCloud.map((p) => p.sharpe);
  const shMin = Math.min(...sharpes, 0);
  const shMax = Math.max(...sharpes, 1);

  // Backtest curve
  const btW = 560;
  const btH = 190;
  const btVals = data.backtest.flatMap((b) => [b.gmvp, b.maxSharpe, b.riskParity, b.equalWeight, b.benchmark]);
  const btMin = Math.min(...btVals) * 0.96;
  const btMax = Math.max(...btVals) * 1.04;
  const bx = (i: number) => pad.l + (data.backtest.length > 1 ? (i / (data.backtest.length - 1)) * (btW - pad.l - pad.r) : 0);
  const by = (v: number) => pad.t + (btH - pad.t - pad.b) - ((v - btMin) / Math.max(1, btMax - btMin)) * (btH - pad.t - pad.b);
  const teStartIdx = data.backtest.findIndex((b) => b.split === 'TE');

  return (
    <div className="space-y-4 text-xs">
      <div>
        <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
        <div className="text-[11px] text-[#98b0c7]">
          Rf = {pct(data.rfAnnual, 1)} · Benchmark = {data.benchmarkTicker} · Rebalanceo: {data.rebalance} ({data.feeBps}+{data.slippageBps} bps)
        </div>
      </div>

      {/* Allocation comparison table */}
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] border-collapse font-mono tabular-nums">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1.5 pr-2 text-left font-sans">Cartera</th>
              <th className="py-1.5 px-2 text-right">Ret. Esp.</th>
              <th className="py-1.5 px-2 text-right">Vol.</th>
              <th className="py-1.5 px-2 text-right">Sharpe</th>
              <th className="py-1.5 px-2 text-right">OOS (TE)</th>
              <th className="py-1.5 px-2 text-right">$10k Final</th>
              <th className="py-1.5 px-2 text-right">Max DD</th>
              <th className="py-1.5 pl-2 text-right">Costos Tx</th>
            </tr>
          </thead>
          <tbody>
            {data.portfolios.map((p) => (
              <tr
                key={p.id}
                onClick={() => setSelectedPortId(p.id)}
                className={`border-b border-[#1c2b3d] cursor-pointer ${p.id === selectedPortId ? 'bg-[#1a352c]/50' : 'hover:bg-[#172334]/60'}`}
              >
                <td className="py-1.5 pr-2 font-sans font-medium text-[#e4edf5]">{p.label}</td>
                <td className="py-1.5 px-2 text-right text-[#6cc9ac]">{pct(p.expectedReturn, 1)}</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1]">{pct(p.volatility, 1)}</td>
                <td className="py-1.5 px-2 text-right text-[#facc15]">{fmt(p.sharpe, 2)}</td>
                <td className={`py-1.5 px-2 text-right ${p.outOfSampleReturnPct >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{fmt(p.outOfSampleReturnPct, 1)}%</td>
                <td className="py-1.5 px-2 text-right text-[#e4edf5]">${Math.round(p.finalValue10k).toLocaleString()}</td>
                <td className="py-1.5 px-2 text-right text-[#f87171]">-{fmt(p.maxDrawdownPct, 1)}%</td>
                <td className="py-1.5 pl-2 text-right text-[#98b0c7]">${fmt(p.txCostTotal, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {!compact && (
        <div className="space-y-5">
          {/* Efficient Frontier + CAL — FULL WIDTH */}
          <div className="space-y-1.5">
            <div className="text-[11px] font-medium text-[#98b0c7]">Frontera Eficiente, Nube Monte Carlo y Línea CAL</div>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full bg-[#0d1520] border border-[#243549] rounded-md">
              {data.mcCloud.map((pt, i) => {
                const t = (pt.sharpe - shMin) / Math.max(1e-6, shMax - shMin);
                const rCol = Math.round(96 + (1 - t) * 140);
                const gCol = Math.round(165 + t * 40);
                const bCol = Math.round(200 - t * 60);
                return <circle key={i} cx={px(pt.volatility)} cy={py(pt.expectedReturn)} r={2.2} fill={`rgb(${rCol},${gCol},${bCol})`} opacity={0.45} />;
              })}
              {/* Efficient Frontier curve */}
              <polyline
                fill="none"
                stroke="#facc15"
                strokeWidth={2.3}
                points={data.frontierCurve.map((pt) => `${px(pt.volatility).toFixed(1)},${py(pt.expectedReturn).toFixed(1)}`).join(' ')}
              />
              {/* CAL line */}
              <line
                x1={px(data.calLine[0].vol)}
                y1={py(data.calLine[0].ret)}
                x2={px(data.calLine[1].vol)}
                y2={py(data.calLine[1].ret)}
                stroke="#6cc9ac"
                strokeDasharray="4,3"
                strokeWidth={1.5}
              />
              {/* Individual investable assets */}
              {data.assetPoints.map((a) => (
                <g key={a.ticker}>
                  <circle cx={px(a.vol)} cy={py(a.ret)} r={4.5} fill="#38bdf8" stroke="#0d1520" strokeWidth={1.2} />
                  <text x={px(a.vol) + 7} y={py(a.ret) + 3} fontSize={10} fill="#e4edf5">{a.ticker}</text>
                </g>
              ))}
              {/* Benchmark reference point (diamond, excluded from portfolio) */}
              {data.benchmarkPoint && (() => {
                const bx0 = px(data.benchmarkPoint.vol);
                const by0 = py(data.benchmarkPoint.ret);
                const s = 6.5;
                return (
                  <g>
                    <polygon
                      points={`${bx0},${by0 - s} ${bx0 + s},${by0} ${bx0},${by0 + s} ${bx0 - s},${by0}`}
                      fill="#e2e8f0"
                      stroke="#0d1520"
                      strokeWidth={1.4}
                    />
                    <text x={bx0 + 9} y={by0 + 3} fontSize={10} fontWeight="bold" fill="#e2e8f0">
                      {data.benchmarkPoint.ticker} (Bench)
                    </text>
                  </g>
                );
              })()}
              {/* Highlight GMVP, Max Sharpe, Risk Parity */}
              {data.portfolios
                .filter((p) => p.id === 'gmvp' || p.id === 'max_sharpe' || p.id === 'risk_parity')
                .map((p) => (
                  <g key={p.id}>
                    <circle
                      cx={px(p.volatility)}
                      cy={py(p.expectedReturn)}
                      r={6.2}
                      fill={p.id === 'max_sharpe' ? '#facc15' : p.id === 'gmvp' ? '#6cc9ac' : '#a78bfa'}
                      stroke="#0d1520"
                      strokeWidth={1.6}
                    />
                    <text x={px(p.volatility) + 8} y={py(p.expectedReturn) - 6} fontSize={10} fontWeight="bold" fill={p.id === 'max_sharpe' ? '#facc15' : p.id === 'gmvp' ? '#6cc9ac' : '#a78bfa'}>
                      {p.id === 'max_sharpe' ? 'Max Sharpe' : p.id === 'gmvp' ? 'GMVP' : 'ERC'}
                    </text>
                  </g>
                ))}
              <text x={W / 2} y={H - 8} textAnchor="middle" fontSize={10.5} fill="#98b0c7">Volatilidad Anualizada (%)</text>
              <text x={pad.l - 6} y={pad.t + 6} textAnchor="end" fontSize={9.5} fill="#98b0c7">{pct(rMax, 0)}</text>
              <text x={pad.l - 6} y={H - pad.b} textAnchor="end" fontSize={9.5} fill="#98b0c7">{pct(rMin, 0)}</text>
              <text x={W - pad.r} y={H - pad.b + 14} textAnchor="end" fontSize={9} fill="#6e88a1">{pct(vMax, 0)}</text>
            </svg>
            <div className="flex flex-wrap gap-3 text-[10px] font-mono text-[#98b0c7]">
              <span className="text-[#facc15]">━ Frontera Eficiente / Max Sharpe</span>
              <span className="text-[#6cc9ac]">--- Línea CAL / ● GMVP</span>
              <span className="text-[#a78bfa]">● Risk Parity (ERC)</span>
              <span className="text-[#38bdf8]">● Activos invertibles</span>
              {data.benchmarkPoint && <span className="text-[#e2e8f0]">◆ {data.benchmarkPoint.ticker} (Benchmark excluido)</span>}
            </div>
          </div>

          {/* Optimal weights & Risk Contributions — BELOW Efficient Frontier */}
          <div className="space-y-2">
            <div className="text-[11px] font-medium text-[#98b0c7]">
              Pesos Óptimos vs Contribución al Riesgo — <span className="text-[#e4edf5]">{activePort.label}</span>
              <span className="ml-2 text-[10px] text-[#6e88a1]">(haz clic en una fila de la tabla superior para cambiar de cartera)</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 bg-[#0d1520] border border-[#243549] rounded-md p-3.5">
              {data.tickers.map((t, i) => {
                const w = activePort.weights[i] ?? 0;
                const rc = activePort.riskContributions[i] ?? 0;
                return (
                  <div key={t} className="space-y-1">
                    <div className="flex justify-between font-mono text-[11px]">
                      <span className="text-[#e4edf5] font-semibold">{t}</span>
                      <span className="text-[#98b0c7]">
                        Peso: <span className="text-[#6cc9ac]">{pct(w, 1)}</span> · Riesgo: <span className="text-[#facc15]">{pct(rc, 1)}</span>
                      </span>
                    </div>
                    <div className="flex flex-col gap-0.5">
                      <div className="h-2 w-full bg-[#1a2838] rounded overflow-hidden">
                        <div className="h-full bg-[#6cc9ac]" style={{ width: `${Math.min(100, Math.abs(w) * 100)}%` }} />
                      </div>
                      <div className="h-2 w-full bg-[#1a2838] rounded overflow-hidden">
                        <div className="h-full bg-[#facc15]" style={{ width: `${Math.min(100, Math.abs(rc) * 100)}%` }} />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Out-of-Sample $10k Backtest */}
      <div className="space-y-1.5">
        <div className="text-[11px] font-medium text-[#98b0c7]">Backtest $10,000 (In-Sample TR → Out-of-Sample TE con rebalanceo y costos)</div>
        <svg viewBox={`0 0 ${btW} ${btH}`} className="w-full bg-[#0d1520] border border-[#243549] rounded-md">
          {teStartIdx > 0 && (
            <g>
              <rect x={bx(teStartIdx)} y={pad.t} width={btW - pad.r - bx(teStartIdx)} height={btH - pad.t - pad.b} fill="#6cc9ac" opacity={0.06} />
              <line x1={bx(teStartIdx)} y1={pad.t} x2={bx(teStartIdx)} y2={btH - pad.b} stroke="#6cc9ac" strokeDasharray="3,3" strokeWidth={1} />
              <text x={bx(teStartIdx) + 4} y={pad.t + 10} fontSize={9} fill="#6cc9ac">TE (Fuera de muestra)</text>
            </g>
          )}
          {[
            { key: 'maxSharpe' as const, color: '#facc15', label: 'Max Sharpe' },
            { key: 'gmvp' as const, color: '#6cc9ac', label: 'GMVP' },
            { key: 'riskParity' as const, color: '#a78bfa', label: 'Risk Parity' },
            { key: 'equalWeight' as const, color: '#60a5fa', label: '1/N' },
            { key: 'benchmark' as const, color: '#94a3b8', label: data.benchmarkTicker },
          ].map((s) => (
            <polyline
              key={s.key}
              fill="none"
              stroke={s.color}
              strokeWidth={s.key === 'benchmark' ? 1.2 : 1.7}
              strokeDasharray={s.key === 'benchmark' ? '4,2' : undefined}
              points={data.backtest.map((b, i) => `${bx(i).toFixed(1)},${by(b[s.key]).toFixed(1)}`).join(' ')}
            />
          ))}
          <text x={pad.l - 5} y={pad.t + 8} textAnchor="end" fontSize={9} fill="#98b0c7">${Math.round(btMax).toLocaleString()}</text>
          <text x={pad.l - 5} y={btH - pad.b} textAnchor="end" fontSize={9} fill="#98b0c7">${Math.round(btMin).toLocaleString()}</text>
        </svg>
        <div className="flex flex-wrap gap-3 text-[10px] font-mono text-[#cbd5e1]">
          <span className="text-[#facc15]">■ Max Sharpe</span>
          <span className="text-[#6cc9ac]">■ GMVP</span>
          <span className="text-[#a78bfa]">■ Risk Parity (ERC)</span>
          <span className="text-[#60a5fa]">■ 1/N</span>
          <span className="text-[#94a3b8]">--- Benchmark ({data.benchmarkTicker})</span>
        </div>
      </div>

      <ul className="space-y-1 text-[11px] text-[#98b0c7] list-disc pl-4">
        {data.notes.map((n, i) => <li key={i}>{n}</li>)}
      </ul>
    </div>
  );
}

/* ==================== 3. ECONOMETRICS SUITE VIEWS (SARIMAX / GARCH / VAR) ==================== */

export function SarimaxView({ data }: { data: SarimaxResult }) {
  const W = 580;
  const H = 180;
  const pad = { l: 48, r: 16, t: 16, b: 24 };
  const all = [...data.fittedSeries.flatMap((x) => [x.actual, x.fitted]), ...data.forecast.flatMap((f) => [f.low95, f.high95])];
  const mn = Math.min(...all);
  const mx = Math.max(...all);
  const totalN = data.fittedSeries.length + data.forecast.length;
  const tx = (i: number) => pad.l + (totalN > 1 ? (i / (totalN - 1)) * (W - pad.l - pad.r) : 0);
  const ty = (v: number) => pad.t + (H - pad.t - pad.b) - ((v - mn) / Math.max(1e-8, mx - mn)) * (H - pad.t - pad.b);

  return (
    <div className="space-y-3 text-xs">
      <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
      <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 py-2 border-y border-[#243549] font-mono tabular-nums text-[11px]">
        <div><span className="block text-[#98b0c7] font-sans">AIC</span>{fmt(data.aic, 2)}</div>
        <div><span className="block text-[#98b0c7] font-sans">BIC</span>{fmt(data.bic, 2)}</div>
        <div><span className="block text-[#98b0c7] font-sans">HQIC</span>{fmt(data.hqic, 2)}</div>
        <div><span className="block text-[#98b0c7] font-sans">RMSE</span>{fmt(data.rmse, 4)}</div>
        <div><span className="block text-[#98b0c7] font-sans">Ljung–Box p</span>{fmt(data.diagnostics.ljungBoxP, 3)}</div>
        <div><span className="block text-[#98b0c7] font-sans">ARCH-LM p</span>{fmt(data.diagnostics.archLMP, 3)}</div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full bg-[#0d1520] border border-[#243549] rounded-md">
        <polyline fill="none" stroke="#94a3b8" strokeWidth={1.1} points={data.fittedSeries.map((s, i) => `${tx(i).toFixed(1)},${ty(s.actual).toFixed(1)}`).join(' ')} />
        <polyline fill="none" stroke="#6cc9ac" strokeWidth={1.4} points={data.fittedSeries.map((s, i) => `${tx(i).toFixed(1)},${ty(s.fitted).toFixed(1)}`).join(' ')} />
        {data.forecast.length > 0 && (
          <>
            <polygon
              fill="#facc15"
              opacity={0.18}
              points={[
                ...data.forecast.map((f, i) => `${tx(data.fittedSeries.length + i).toFixed(1)},${ty(f.high95).toFixed(1)}`),
                ...[...data.forecast].reverse().map((f, i) => `${tx(data.fittedSeries.length + data.forecast.length - 1 - i).toFixed(1)},${ty(f.low95).toFixed(1)}`),
              ].join(' ')}
            />
            <polyline fill="none" stroke="#facc15" strokeWidth={1.8} points={data.forecast.map((f, i) => `${tx(data.fittedSeries.length + i).toFixed(1)},${ty(f.value).toFixed(1)}`).join(' ')} />
          </>
        )}
        <text x={pad.l} y={11} fontSize={9} fill="#98b0c7">Real (gris) · Ajustado (verde) · Pronóstico IC 95% (amarillo)</text>
      </svg>

      <div className="overflow-x-auto">
        <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1 pr-2 text-left">Parámetro</th>
              <th className="py-1 px-2 text-right">Estim.</th>
              <th className="py-1 px-2 text-right">EE</th>
              <th className="py-1 px-2 text-right">t</th>
              <th className="py-1 pl-2 text-right">p-valor</th>
            </tr>
          </thead>
          <tbody>
            {data.params.map((p) => (
              <tr key={p.name} className="border-b border-[#1c2b3d]">
                <td className="py-1 pr-2 text-[#e4edf5]">{p.name}</td>
                <td className="py-1 px-2 text-right text-[#facc15]">{fmt(p.estimate, 4)}</td>
                <td className="py-1 px-2 text-right text-[#cbd5e1]">{fmt(p.stdError, 4)}</td>
                <td className="py-1 px-2 text-right text-[#cbd5e1]">{fmt(p.tStat, 2)}</td>
                <td className={`py-1 pl-2 text-right ${p.pValue < 0.05 ? 'text-[#6cc9ac]' : 'text-[#98b0c7]'}`}>{fmt(p.pValue, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function GarchView({ data }: { data: GarchResult }) {
  const W = 580;
  const H = 185;
  const pad = { l: 44, r: 16, t: 16, b: 24 };
  const allVol = data.volSeries.flatMap((v) => [v.annCondVolPct, v.annRealizedVolPct]);
  const mx = Math.max(...allVol, 10) * 1.1;
  const n = data.volSeries.length;
  const tx = (i: number) => pad.l + (n > 1 ? (i / (n - 1)) * (W - pad.l - pad.r) : 0);
  const ty = (v: number) => pad.t + (H - pad.t - pad.b) - (v / mx) * (H - pad.t - pad.b);

  return (
    <div className="space-y-3 text-xs">
      <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
      <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 py-2 border-y border-[#243549] font-mono tabular-nums text-[11px]">
        <div><span className="block text-[#98b0c7] font-sans">Persistencia</span>{fmt(data.persistence, 3)}</div>
        <div><span className="block text-[#98b0c7] font-sans">AIC</span>{fmt(data.aic, 1)}</div>
        <div><span className="block text-[#98b0c7] font-sans">BIC</span>{fmt(data.bic, 1)}</div>
        <div><span className="block text-[#98b0c7] font-sans">HQIC</span>{fmt(data.hqic, 1)}</div>
        <div><span className="block text-[#98b0c7] font-sans">JB p (zₜ)</span>{fmt(data.diagnostics.jarqueBeraP, 3)}</div>
        <div><span className="block text-[#98b0c7] font-sans">ARCH-LM p</span>{fmt(data.diagnostics.archLMP, 3)}</div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full bg-[#0d1520] border border-[#243549] rounded-md">
        <polyline fill="none" stroke="#60a5fa" strokeWidth={1.1} opacity={0.75} points={data.volSeries.map((v, i) => `${tx(i).toFixed(1)},${ty(v.annRealizedVolPct).toFixed(1)}`).join(' ')} />
        <polyline fill="none" stroke="#facc15" strokeWidth={1.8} points={data.volSeries.map((v, i) => `${tx(i).toFixed(1)},${ty(v.annCondVolPct).toFixed(1)}`).join(' ')} />
        <text x={pad.l} y={11} fontSize={9} fill="#98b0c7">Volatilidad Condicional σₜ (amarillo) vs Realizada 20d (azul) · % Anualizado</text>
        <text x={pad.l - 4} y={pad.t + 8} textAnchor="end" fontSize={9} fill="#98b0c7">{fmt(mx, 0)}%</text>
        <text x={pad.l - 4} y={H - pad.b} textAnchor="end" fontSize={9} fill="#98b0c7">0%</text>
      </svg>

      {data.comparison && (
        <div className="overflow-x-auto">
          <div className="text-[11px] font-medium text-[#98b0c7] mb-1">Comparativa de Variantes GARCH (ordenada por AIC)</div>
          <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
            <thead>
              <tr className="border-b border-[#243549] text-[#98b0c7]">
                <th className="py-1 pr-2 text-left">Variante</th>
                <th className="py-1 px-2 text-right">AIC</th>
                <th className="py-1 px-2 text-right">BIC</th>
                <th className="py-1 px-2 text-right">LogLik</th>
                <th className="py-1 px-2 text-right">Persist.</th>
                <th className="py-1 pl-2 text-right">Vol. Media</th>
              </tr>
            </thead>
            <tbody>
              {data.comparison.map((c, idx) => (
                <tr key={c.variant} className={`border-b border-[#1c2b3d] ${idx === 0 ? 'bg-[#1a352c]/50' : ''}`}>
                  <td className="py-1 pr-2 text-[#e4edf5] font-semibold">{c.variant} ({c.dist})</td>
                  <td className="py-1 px-2 text-right text-[#6cc9ac]">{fmt(c.aic, 1)}</td>
                  <td className="py-1 px-2 text-right text-[#cbd5e1]">{fmt(c.bic, 1)}</td>
                  <td className="py-1 px-2 text-right text-[#cbd5e1]">{fmt(c.logLik, 1)}</td>
                  <td className="py-1 px-2 text-right text-[#facc15]">{fmt(c.persistence, 3)}</td>
                  <td className="py-1 pl-2 text-right text-[#cbd5e1]">{fmt(c.avgAnnVolPct, 1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <ul className="space-y-1 text-[11px] text-[#98b0c7] list-disc pl-4">
        {data.notes.map((n, i) => <li key={i}>{n}</li>)}
      </ul>
    </div>
  );
}

export function VarCointView({ data }: { data: VarCointResult }) {
  return (
    <div className="space-y-3 text-xs">
      <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
      {data.engleGranger && (
        <div className="p-3 rounded border border-[#243549] bg-[#0d1520] space-y-1">
          <div className="text-[#e4edf5] font-medium">
            Cointegración ({data.engleGranger.pair[0]} ↔ {data.engleGranger.pair[1]}) —{' '}
            <span className={data.engleGranger.cointegrated ? 'text-[#6cc9ac]' : 'text-[#facc15]'}>
              {data.engleGranger.cointegrated ? 'Cointegradas al 5%' : 'No confirmada al 5%'}
            </span>
          </div>
          <div className="font-mono text-[11px] text-[#98b0c7]">
            β hedge = {fmt(data.engleGranger.hedgeRatio, 4)} · ADF(spread) τ = {fmt(data.engleGranger.adfTau, 2)} (crít. {data.engleGranger.critical5pct}) · Traza Johansen ≈ {fmt(data.engleGranger.johansenTraceStat, 2)} (crít. {data.engleGranger.johansenCrit5pct})
          </div>
        </div>
      )}
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1 pr-2 text-left">Relación Causal (Granger)</th>
              <th className="py-1 px-2 text-right">F-stat</th>
              <th className="py-1 pl-2 text-right">p-valor</th>
            </tr>
          </thead>
          <tbody>
            {data.grangerPValues.slice(0, 8).map((g, i) => (
              <tr key={i} className="border-b border-[#1c2b3d]">
                <td className="py-1 pr-2 text-[#e4edf5]">{g.from} → {g.to}</td>
                <td className="py-1 px-2 text-right text-[#cbd5e1]">{fmt(g.fStat, 2)}</td>
                <td className={`py-1 pl-2 text-right ${g.pValue < 0.05 ? 'text-[#6cc9ac]' : 'text-[#98b0c7]'}`}>{fmt(g.pValue, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* ==================== 4. RISK METRICS / STAT TESTS / MONTE CARLO ==================== */

export function RiskMetricsView({ data }: { data: RiskMetricsResult }) {
  return (
    <div className="space-y-3 text-xs">
      <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
      <div className="overflow-x-auto">
        <table className="w-full text-[10px] font-mono tabular-nums border-collapse">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1.5 pr-2 text-left font-sans">Activo / Cartera</th>
              <th className="py-1.5 px-1 text-right">Sharpe</th>
              <th className="py-1.5 px-1 text-right">Sortino</th>
              <th className="py-1.5 px-1 text-right">Treynor</th>
              <th className="py-1.5 px-1 text-right">Calmar</th>
              <th className="py-1.5 px-1 text-right">Omega</th>
              <th className="py-1.5 px-1 text-right">VaR95 (H/CF)</th>
              <th className="py-1.5 px-1 text-right">CVaR95</th>
              <th className="py-1.5 px-1 text-right">rVaR95</th>
              <th className="py-1.5 px-1 text-right">MDD</th>
              <th className="py-1.5 px-1 text-right">Alfa (p)</th>
              <th className="py-1.5 px-1 text-right">Beta</th>
              <th className="py-1.5 pl-1 text-right">Skew/Kurt</th>
            </tr>
          </thead>
          <tbody>
            {data.rows.map((r) => (
              <tr
                key={`${r.kind}-${r.label}`}
                className={`border-b border-[#1c2b3d] ${r.kind === 'Portafolio' ? 'bg-[#1a352c]/30' : r.kind === 'Benchmark' ? 'bg-[#1e2d40]/70 border-t border-[#3b526b]' : ''}`}
              >
                <td className="py-1.5 pr-2 text-[#e4edf5] font-sans font-medium whitespace-nowrap">
                  {r.label}{' '}
                  <span className={`text-[9px] ${r.kind === 'Benchmark' ? 'text-[#e2e8f0]' : r.kind === 'Portafolio' ? 'text-[#6cc9ac]' : 'text-[#6e88a1]'}`}>
                    ({r.kind === 'Portafolio' ? 'P' : r.kind === 'Benchmark' ? 'Bench' : 'T'})
                  </span>
                </td>
                <td className="py-1.5 px-1 text-right text-[#facc15]">{fmt(r.sharpe, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#cbd5e1]">{fmt(r.sortino, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#cbd5e1]">{fmt(r.treynor, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#cbd5e1]">{fmt(r.calmar, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#6cc9ac]">{fmt(r.omega, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#f87171] whitespace-nowrap">{pct(r.var95Hist, 2)} / {pct(r.var95CF, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#f87171]">{pct(r.cvar95, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#fb923c]">{pct(r.rVar95, 2)}</td>
                <td className="py-1.5 px-1 text-right text-[#f87171]">-{pct(r.maxDrawdown, 1)}</td>
                <td className="py-1.5 px-1 text-right text-[#cbd5e1] whitespace-nowrap">{pct(r.alphaJensen, 1)} ({fmt(r.alphaPValue, 2)})</td>
                <td className="py-1.5 px-1 text-right text-[#cbd5e1]">{fmt(r.beta, 2)}</td>
                <td className="py-1.5 pl-1 text-right text-[#98b0c7] whitespace-nowrap">{fmt(r.skewness, 2)}/{fmt(r.excessKurtosis, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul className="space-y-0.5 text-[11px] text-[#98b0c7] list-disc pl-4">
        {data.notes.map((n, i) => <li key={i}>{n}</li>)}
      </ul>
    </div>
  );
}

export function StatTestsView({ data }: { data: StatTestsResult }) {
  return (
    <div className="space-y-3 text-xs">
      <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1.5 pr-2 text-left font-sans">Variable</th>
              <th className="py-1.5 px-1.5 text-right">ADF τ</th>
              <th className="py-1.5 px-1.5 text-right">KPSS</th>
              <th className="py-1.5 px-1.5 text-right">PP τ</th>
              <th className="py-1.5 px-1.5 text-right">JB (p)</th>
              <th className="py-1.5 px-1.5 text-right">Ljung-Box (p)</th>
              <th className="py-1.5 px-1.5 text-right">ARCH-LM (p)</th>
              <th className="py-1.5 pl-2 text-left font-sans">Recomendación</th>
            </tr>
          </thead>
          <tbody>
            {data.items.map((it) => (
              <tr key={it.column} className="border-b border-[#1c2b3d]">
                <td className="py-1.5 pr-2 text-[#e4edf5] font-semibold">{it.column}</td>
                <td className={`py-1.5 px-1.5 text-right ${it.adfStationary ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{fmt(it.adfTau, 2)}</td>
                <td className={`py-1.5 px-1.5 text-right ${it.kpssStationary ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{fmt(it.kpssStat, 3)}</td>
                <td className={`py-1.5 px-1.5 text-right ${it.ppStationary ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{fmt(it.ppTau, 2)}</td>
                <td className={`py-1.5 px-1.5 text-right ${it.jbPValue >= 0.05 ? 'text-[#6cc9ac]' : 'text-[#facc15]'}`}>{fmt(it.jbPValue, 3)}</td>
                <td className={`py-1.5 px-1.5 text-right ${it.lbPValue >= 0.05 ? 'text-[#6cc9ac]' : 'text-[#facc15]'}`}>{fmt(it.lbPValue, 3)}</td>
                <td className={`py-1.5 px-1.5 text-right ${it.archPValue >= 0.05 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{fmt(it.archPValue, 3)}</td>
                <td className="py-1.5 pl-2 font-sans text-[#98b0c7]">{it.recommendation}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function MonteCarloView({ data }: { data: MonteCarloResult }) {
  const assets = data.availableAssets && data.availableAssets.length > 0 ? data.availableAssets : [data.column];
  const initialAsset = data.defaultAsset && assets.includes(data.defaultAsset) ? data.defaultAsset : assets[0];
  const [selectedAsset, setSelectedAsset] = useState<string>(initialAsset);
  const [showBenchRef, setShowBenchRef] = useState<boolean>(true);

  const activeKey = data.simulationsByAsset && data.simulationsByAsset[selectedAsset] ? selectedAsset : initialAsset;
  const activeSim = data.simulationsByAsset?.[activeKey];

  const bands = activeSim ? activeSim.bands : data.bands;
  const samplePaths = activeSim ? activeSim.samplePaths : data.samplePaths;
  const startPrice = activeSim ? activeSim.startPrice : data.startPrice;
  const expectedFinal = activeSim ? activeSim.expectedFinal : data.expectedFinal;
  const probGainPct = activeSim ? activeSim.probGainPct : data.probGainPct;
  const var95Price = activeSim ? activeSim.var95Price : data.var95Price;
  const cvar95Price = activeSim ? activeSim.cvar95Price : data.cvar95Price;
  const expectedRetPct = startPrice > 0 ? ((expectedFinal / startPrice) - 1) * 100 : 0;

  const benchSim = data.benchmarkSim;
  const benchSymbol = benchSim?.symbol ?? data.benchmarkTicker;
  const showBenchOverlay =
    Boolean(showBenchRef && benchSim && benchSim.startPrice > 0 && benchSymbol && benchSymbol !== activeKey);
  const scaledBenchP50 = showBenchOverlay && benchSim
    ? benchSim.bands.map((b) => ({
        day: b.day,
        val: startPrice * (b.p50 / benchSim.startPrice),
      }))
    : [];

  const W = 780;
  const H = 265;
  const pad = { l: 52, r: 68, t: 20, b: 28 };
  const all = [
    ...bands.flatMap((b) => [b.p5, b.p95]),
    ...scaledBenchP50.map((p) => p.val),
  ];
  const mn = Math.min(...all);
  const mx = Math.max(...all);
  const tx = (d: number) => pad.l + (d / Math.max(1, data.horizonDays)) * (W - pad.l - pad.r);
  const ty = (v: number) => pad.t + (H - pad.t - pad.b) - ((v - mn) / Math.max(1e-6, mx - mn)) * (H - pad.t - pad.b);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-sm font-semibold text-[#e4edf5]">{data.title}</div>
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex items-center gap-1.5 text-[11px] text-[#98b0c7]">
            Activo:
            <select
              value={activeKey}
              onChange={(e) => setSelectedAsset(e.target.value)}
              className="bg-[#0d1520] border border-[#243549] rounded px-2.5 py-1 text-[11px] font-mono text-[#e4edf5]"
            >
              {assets.map((a) => (
                <option key={a} value={a}>
                  {a}{a === benchSymbol ? ' (Benchmark)' : ''}
                </option>
              ))}
            </select>
          </label>
          {benchSim && benchSymbol !== activeKey && (
            <label className="inline-flex items-center gap-1.5 text-[11px] text-[#cbd5e1] cursor-pointer">
              <input
                type="checkbox"
                checked={showBenchRef}
                onChange={(e) => setShowBenchRef(e.target.checked)}
                className="accent-[#6cc9ac]"
              />
              Referencia {benchSymbol}
            </label>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 py-2 border-y border-[#243549] font-mono tabular-nums text-[11px]">
        <div><span className="block text-[#98b0c7] font-sans">Inicial (P₀)</span>{fmt(startPrice, 2)}</div>
        <div><span className="block text-[#98b0c7] font-sans">Esperado Final</span>{fmt(expectedFinal, 2)}</div>
        <div>
          <span className="block text-[#98b0c7] font-sans">Ret. Esp.</span>
          <span className={expectedRetPct >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}>
            {expectedRetPct >= 0 ? '+' : ''}{fmt(expectedRetPct, 1)}%
          </span>
        </div>
        <div><span className="block text-[#98b0c7] font-sans">Prob. Ganancia</span><span className="text-[#6cc9ac]">{fmt(probGainPct, 1)}%</span></div>
        <div><span className="block text-[#98b0c7] font-sans">VaR 95% (P5)</span><span className="text-[#f87171]">{fmt(var95Price, 2)}</span></div>
        <div><span className="block text-[#98b0c7] font-sans">CVaR 95%</span><span className="text-[#f87171]">{fmt(cvar95Price, 2)}</span></div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full bg-[#0d1520] border border-[#243549] rounded-md">
        <polygon
          fill="#60a5fa"
          opacity={0.14}
          points={[
            ...bands.map((b) => `${tx(b.day).toFixed(1)},${ty(b.p95).toFixed(1)}`),
            ...[...bands].reverse().map((b) => `${tx(b.day).toFixed(1)},${ty(b.p5).toFixed(1)}`),
          ].join(' ')}
        />
        <polygon
          fill="#6cc9ac"
          opacity={0.22}
          points={[
            ...bands.map((b) => `${tx(b.day).toFixed(1)},${ty(b.p75).toFixed(1)}`),
            ...[...bands].reverse().map((b) => `${tx(b.day).toFixed(1)},${ty(b.p25).toFixed(1)}`),
          ].join(' ')}
        />
        {samplePaths.slice(0, 10).map((path, idx) => (
          <polyline
            key={idx}
            fill="none"
            stroke="#94a3b8"
            strokeWidth={0.75}
            opacity={0.35}
            points={path.map((v, d) => `${tx(d).toFixed(1)},${ty(v).toFixed(1)}`).join(' ')}
          />
        ))}
        {/* Benchmark reference P50 rescaled to selected asset's P0 */}
        {showBenchOverlay && scaledBenchP50.length > 0 && (
          <g>
            <polyline
              fill="none"
              stroke="#e2e8f0"
              strokeWidth={1.9}
              strokeDasharray="6,4"
              points={scaledBenchP50.map((p) => `${tx(p.day).toFixed(1)},${ty(p.val).toFixed(1)}`).join(' ')}
            />
            <text
              x={tx(data.horizonDays) + 5}
              y={ty(scaledBenchP50[scaledBenchP50.length - 1].val) + 3}
              fontSize={9.5}
              fontWeight="bold"
              fill="#e2e8f0"
            >
              {benchSymbol}
            </text>
          </g>
        )}
        <polyline
          fill="none"
          stroke="#facc15"
          strokeWidth={2.2}
          points={bands.map((b) => `${tx(b.day).toFixed(1)},${ty(b.p50).toFixed(1)}`).join(' ')}
        />
        <text
          x={tx(data.horizonDays) + 5}
          y={ty(bands[bands.length - 1].p50) + 3}
          fontSize={9.5}
          fontWeight="bold"
          fill="#facc15"
        >
          {activeKey}
        </text>
        <text x={pad.l - 6} y={pad.t + 8} textAnchor="end" fontSize={9} fill="#98b0c7">{fmt(mx, 1)}</text>
        <text x={pad.l - 6} y={H - pad.b} textAnchor="end" fontSize={9} fill="#98b0c7">{fmt(mn, 1)}</text>
        <text x={pad.l} y={12} fontSize={9.5} fill="#98b0c7">
          {activeKey} · P5–P95 (azul) · P25–P75 (verde) · P50 (amarillo){showBenchOverlay ? ` · Ref. ${benchSymbol} reescalada a P₀ (punteada)` : ''}
        </text>
        <text x={pad.l} y={H - 7} fontSize={9} fill="#6e88a1">t=0</text>
        <text x={W - pad.r} y={H - 7} textAnchor="end" fontSize={9} fill="#6e88a1">t={data.horizonDays} sesiones</text>
      </svg>

      {/* Side-by-side Asset vs Benchmark comparison table */}
      {benchSim && activeSim && benchSymbol !== activeKey && (
        <div className="overflow-x-auto">
          <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
            <thead>
              <tr className="border-b border-[#243549] text-[#98b0c7]">
                <th className="py-1.5 pr-2 text-left font-sans">Comparativa ({data.horizonDays} sesiones)</th>
                <th className="py-1.5 px-2 text-right">Ret. Esp.</th>
                <th className="py-1.5 px-2 text-right">Vol. Anual</th>
                <th className="py-1.5 px-2 text-right">Prob. Ganancia</th>
                <th className="py-1.5 px-2 text-right">VaR 95%</th>
                <th className="py-1.5 pl-2 text-right">CVaR 95%</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-b border-[#1c2b3d]">
                <td className="py-1.5 pr-2 font-sans font-semibold text-[#facc15]">{activeSim.symbol}</td>
                <td className={`py-1.5 px-2 text-right ${activeSim.expectedReturnPct >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{fmt(activeSim.expectedReturnPct, 1)}%</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1]">{fmt(activeSim.annVolPct, 1)}%</td>
                <td className="py-1.5 px-2 text-right text-[#6cc9ac]">{fmt(activeSim.probGainPct, 1)}%</td>
                <td className="py-1.5 px-2 text-right text-[#f87171]">-{fmt(activeSim.var95LossPct, 1)}%</td>
                <td className="py-1.5 pl-2 text-right text-[#f87171]">-{fmt(activeSim.cvar95LossPct, 1)}%</td>
              </tr>
              <tr className="bg-[#162232]/70">
                <td className="py-1.5 pr-2 font-sans font-semibold text-[#e2e8f0]">{benchSim.symbol} (Benchmark)</td>
                <td className={`py-1.5 px-2 text-right ${benchSim.expectedReturnPct >= 0 ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>{fmt(benchSim.expectedReturnPct, 1)}%</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1]">{fmt(benchSim.annVolPct, 1)}%</td>
                <td className="py-1.5 px-2 text-right text-[#6cc9ac]">{fmt(benchSim.probGainPct, 1)}%</td>
                <td className="py-1.5 px-2 text-right text-[#f87171]">-{fmt(benchSim.var95LossPct, 1)}%</td>
                <td className="py-1.5 pl-2 text-right text-[#f87171]">-{fmt(benchSim.cvar95LossPct, 1)}%</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}

      <ul className="space-y-0.5 text-[11px] text-[#98b0c7] list-disc pl-4">
        {data.notes.map((n, i) => <li key={i}>{n}</li>)}
      </ul>
    </div>
  );
}
