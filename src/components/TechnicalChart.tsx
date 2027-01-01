import { useMemo, useState } from 'react';
import { ShieldCheck, AlertTriangle } from 'lucide-react';
import { TechnicalAnalysisResult } from '../engine/taIndicators';
import { DataRow } from '../engine/types';

function num(row: DataRow, key: string | undefined): number | null {
  if (!key) return null;
  const v = row[key];
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  return null;
}

function fmtVal(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 1_000_000_000) return `${(v / 1_000_000_000).toFixed(2)}B`;
  if (Math.abs(v) >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (Math.abs(v) >= 10_000) return `${(v / 1_000).toFixed(1)}K`;
  if (Math.abs(v) > 0 && Math.abs(v) < 0.001) return v.toExponential(2);
  return v.toFixed(digits);
}

function buildPolyline(
  rows: DataRow[],
  col: string,
  xOf: (i: number) => number,
  yOf: (v: number) => number
): string {
  const parts: string[] = [];
  for (let i = 0; i < rows.length; i++) {
    const v = num(rows[i], col);
    if (v === null) continue;
    parts.push(`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`);
  }
  return parts.join(' ');
}

function buildAreaPath(
  rows: DataRow[],
  upperCol: string,
  lowerCol: string,
  xOf: (i: number) => number,
  yOf: (v: number) => number
): string {
  const upper: string[] = [];
  const lower: string[] = [];
  for (let i = 0; i < rows.length; i++) {
    const u = num(rows[i], upperCol);
    const l = num(rows[i], lowerCol);
    if (u === null || l === null) continue;
    upper.push(`${xOf(i).toFixed(1)},${yOf(u).toFixed(1)}`);
    lower.unshift(`${xOf(i).toFixed(1)},${yOf(l).toFixed(1)}`);
  }
  if (upper.length < 2) return '';
  return `M ${upper.join(' L ')} L ${lower.join(' L ')} Z`;
}

function getDateLabel(row: DataRow, idx: number): string {
  if (row.fecha) return String(row.fecha);
  if (row.periodo !== undefined && row.periodo !== null) return `#${String(row.periodo)}`;
  return `#${idx + 1}`;
}

export function TechnicalChart({ data, compact = false }: { data: TechnicalAnalysisResult; compact?: boolean }) {
  const allRows = data.dataset.rows;
  const maxBars = compact ? 100 : 180;
  const rows = useMemo(
    () => (allRows.length > maxBars ? allRows.slice(allRows.length - maxBars) : allRows),
    [allRows, maxBars]
  );

  const oc = data.overlayConfig;
  const hasCandles = oc.showCandles && data.dataset.columns.includes('Open') && data.dataset.columns.includes('High') && data.dataset.columns.includes('Low');
  const hasSMA = oc.smaCols.some((c) => data.dataset.columns.includes(c));
  const hasEMA = oc.emaCols.some((c) => data.dataset.columns.includes(c));
  const hasBB = Boolean(oc.bbCols && data.dataset.columns.includes(oc.bbCols.upper));
  const hasVWAP = Boolean(oc.vwapCol && data.dataset.columns.includes(oc.vwapCol));
  const hasSignals = Boolean(oc.signalCol && data.dataset.columns.includes(oc.signalCol));

  const [showCandles, setShowCandles] = useState(hasCandles);
  const [showSMA, setShowSMA] = useState(true);
  const [showEMA, setShowEMA] = useState(true);
  const [showBB, setShowBB] = useState(true);
  const [showVWAP, setShowVWAP] = useState(true);
  const [showSignals, setShowSignals] = useState(true);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 780;
  const padL = 56;
  const padR = 16;
  const padT = 16;
  const padB = 24;
  const mainH = compact ? 190 : 250;
  const plotW = W - padL - padR;

  const { minY, maxY } = useMemo(() => {
    let mn = Infinity;
    let mx = -Infinity;
    const consider = (v: number | null) => {
      if (v === null || !Number.isFinite(v)) return;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    };
    for (const r of rows) {
      if (hasCandles && showCandles) {
        consider(num(r, 'High'));
        consider(num(r, 'Low'));
      }
      consider(num(r, data.priceCol));
      if (showSMA) oc.smaCols.forEach((c) => consider(num(r, c)));
      if (showEMA) oc.emaCols.forEach((c) => consider(num(r, c)));
      if (showBB && oc.bbCols) {
        consider(num(r, oc.bbCols.upper));
        consider(num(r, oc.bbCols.lower));
      }
      if (showVWAP && oc.vwapCol) consider(num(r, oc.vwapCol));
    }
    if (!Number.isFinite(mn) || !Number.isFinite(mx)) return { minY: 0, maxY: 1 };
    if (mn === mx) return { minY: mn - 1, maxY: mx + 1 };
    const margin = (mx - mn) * 0.06;
    return { minY: mn - margin, maxY: mx + margin };
  }, [rows, hasCandles, showCandles, showSMA, showEMA, showBB, showVWAP, oc, data.priceCol]);

  const xOf = (i: number) =>
    rows.length <= 1 ? padL + plotW / 2 : padL + (i / (rows.length - 1)) * plotW;
  const yOf = (v: number) => padT + ((maxY - v) / (maxY - minY)) * (mainH - padT - padB);
  const candleW = Math.max(2, Math.min(8, (plotW / Math.max(1, rows.length)) * 0.65));

  const yTicks = useMemo(() => {
    const t: number[] = [];
    for (let k = 0; k <= 4; k++) {
      t.push(minY + ((maxY - minY) * k) / 4);
    }
    return t;
  }, [minY, maxY]);

  const hovered = hoverIdx !== null && rows[hoverIdx] ? rows[hoverIdx] : null;
  const previewRows = allRows.slice(Math.max(0, allRows.length - 10));
  const previewCols = useMemo(() => {
    const base = ['fecha', 'periodo', data.priceCol].filter((c) => data.dataset.columns.includes(c));
    const merged = [...base];
    for (const c of data.generatedColumns) {
      if (!merged.includes(c) && data.dataset.columns.includes(c)) merged.push(c);
    }
    return merged.slice(0, 9);
  }, [data]);

  const showReturnSub = Boolean(oc.returnCols?.some((c) => data.dataset.columns.includes(c)));
  const showRsiSub = Boolean(oc.rsiCols && data.dataset.columns.includes(oc.rsiCols.value));
  const showMacdSub = Boolean(oc.macdCols && data.dataset.columns.includes(oc.macdCols.line));
  const showVolSub = Boolean(oc.volumeCols && data.dataset.columns.includes(oc.volumeCols.volume));

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rows.length === 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * W;
    const rel = (svgX - padL) / plotW;
    const idx = Math.max(0, Math.min(rows.length - 1, Math.round(rel * (rows.length - 1))));
    setHoverIdx(idx);
  };

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="text-sm font-semibold text-[#e4edf5] print:text-[#0f172a]">{data.title}</div>
          <div className="text-xs text-[#98b0c7] print:text-[#475569]">{data.subtitle}</div>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
          {data.antiLeakageApplied ? (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#14332a] border border-[#2d6a58] text-[#6cc9ac]">
              <ShieldCheck className="w-3 h-3" /> shift(1) anti-leakage
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#1c2635] border border-[#2d4057] text-[#98b0c7]">
              Sin shift(1)
            </span>
          )}
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#1c2635] border border-[#2d4057] text-[#cbd5e1]">
            Warmup: {data.warmupPeriod} · NaN ({data.nanPolicy}): {data.droppedWarmupRows}
          </span>
        </div>
      </div>

      {/* Summary metric cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        {data.summaryMetrics.map((m) => (
          <div
            key={m.label}
            className="rounded-md border border-[#243549] bg-[#0d1520] px-3 py-2 print:bg-[#f8fafc] print:border-[#cbd5e1]"
          >
            <div className="text-[10px] uppercase tracking-wider text-[#8fa8c1]">{m.label}</div>
            <div
              className={`text-sm font-mono font-semibold tabular-nums mt-0.5 ${
                m.tone === 'positive'
                  ? 'text-[#6cc9ac]'
                  : m.tone === 'negative'
                    ? 'text-[#f87171]'
                    : m.tone === 'accent'
                      ? 'text-[#facc15]'
                      : 'text-[#e4edf5] print:text-[#0f172a]'
              }`}
            >
              {m.value}
            </div>
          </div>
        ))}
      </div>

      {/* Toggle overlays */}
      <div className="flex flex-wrap items-center gap-1.5 text-[11px] print:hidden">
        {hasCandles && (
          <button
            type="button"
            onClick={() => setShowCandles((v) => !v)}
            className={`px-2 py-0.5 rounded border transition-colors ${
              showCandles ? 'border-[#6cc9ac] bg-[#17332a] text-[#6cc9ac]' : 'border-[#243549] text-[#6e88a1]'
            }`}
          >
            Velas OHLC
          </button>
        )}
        {hasSMA && (
          <button
            type="button"
            onClick={() => setShowSMA((v) => !v)}
            className={`px-2 py-0.5 rounded border transition-colors ${
              showSMA ? 'border-[#60a5fa] bg-[#142942] text-[#60a5fa]' : 'border-[#243549] text-[#6e88a1]'
            }`}
          >
            SMA ({oc.smaCols.join(', ')})
          </button>
        )}
        {hasEMA && (
          <button
            type="button"
            onClick={() => setShowEMA((v) => !v)}
            className={`px-2 py-0.5 rounded border transition-colors ${
              showEMA ? 'border-[#facc15] bg-[#302b13] text-[#facc15]' : 'border-[#243549] text-[#6e88a1]'
            }`}
          >
            EMA ({oc.emaCols.join(', ')})
          </button>
        )}
        {hasBB && (
          <button
            type="button"
            onClick={() => setShowBB((v) => !v)}
            className={`px-2 py-0.5 rounded border transition-colors ${
              showBB ? 'border-[#a78bfa] bg-[#251d3d] text-[#a78bfa]' : 'border-[#243549] text-[#6e88a1]'
            }`}
          >
            Bollinger
          </button>
        )}
        {hasVWAP && (
          <button
            type="button"
            onClick={() => setShowVWAP((v) => !v)}
            className={`px-2 py-0.5 rounded border transition-colors ${
              showVWAP ? 'border-[#fb923c] bg-[#362214] text-[#fb923c]' : 'border-[#243549] text-[#6e88a1]'
            }`}
          >
            VWAP
          </button>
        )}
        {hasSignals && (
          <button
            type="button"
            onClick={() => setShowSignals((v) => !v)}
            className={`px-2 py-0.5 rounded border transition-colors ${
              showSignals ? 'border-[#6cc9ac] bg-[#17332a] text-[#6cc9ac]' : 'border-[#243549] text-[#6e88a1]'
            }`}
          >
            Señales
          </button>
        )}
        {allRows.length > maxBars && (
          <span className="ml-auto text-[#6e88a1]">Mostrando últimas {rows.length} de {allRows.length} velas</span>
        )}
      </div>

      {/* Main SVG Price + Candlestick Chart */}
      <div className="relative rounded-md border border-[#243549] bg-[#0d1520] p-2 overflow-hidden print:bg-white print:border-[#cbd5e1]">
        {hovered && (
          <div className="flex flex-wrap gap-x-3 gap-y-0.5 px-2 pb-1.5 text-[11px] font-mono tabular-nums text-[#cbd5e1] border-b border-[#1c2b3d] mb-1">
            <span className="text-[#facc15] font-semibold">{getDateLabel(hovered, hoverIdx!)}</span>
            {hasCandles ? (
              <>
                <span>O:{fmtVal(num(hovered, 'Open'))}</span>
                <span>H:{fmtVal(num(hovered, 'High'))}</span>
                <span>L:{fmtVal(num(hovered, 'Low'))}</span>
                <span className="text-[#e4edf5]">C:{fmtVal(num(hovered, 'Close'))}</span>
              </>
            ) : (
              <span className="text-[#e4edf5]">{data.priceCol}:{fmtVal(num(hovered, data.priceCol))}</span>
            )}
            {num(hovered, 'Volume') !== null && <span>Vol:{fmtVal(num(hovered, 'Volume'), 0)}</span>}
            {data.generatedColumns.slice(0, 3).map((gc) => {
              const v = hovered[gc];
              if (v === null || v === undefined) return null;
              return (
                <span key={gc} className="text-[#6cc9ac]">
                  {gc}:{typeof v === 'number' ? fmtVal(v, 3) : String(v)}
                </span>
              );
            })}
          </div>
        )}

        <svg
          viewBox={`0 0 ${W} ${mainH}`}
          className="w-full h-auto block select-none"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {/* Horizontal grid & Y axis labels */}
          {yTicks.map((tv, i) => {
            const yy = yOf(tv);
            return (
              <g key={i}>
                <line x1={padL} y1={yy} x2={W - padR} y2={yy} stroke="#1c2b3d" strokeDasharray="3,3" />
                <text x={padL - 6} y={yy + 3.5} textAnchor="end" fontSize="10" fill="#7c96b0" fontFamily="monospace">
                  {fmtVal(tv, maxY - minY < 10 ? 2 : 0)}
                </text>
              </g>
            );
          })}

          {/* Bollinger Bands shaded region */}
          {showBB && oc.bbCols && (
            <g>
              <path
                d={buildAreaPath(rows, oc.bbCols.upper, oc.bbCols.lower, xOf, yOf)}
                fill="#a78bfa"
                fillOpacity="0.10"
              />
              <polyline
                fill="none"
                stroke="#a78bfa"
                strokeWidth="1.2"
                strokeDasharray="4,2"
                points={buildPolyline(rows, oc.bbCols.upper, xOf, yOf)}
              />
              <polyline
                fill="none"
                stroke="#a78bfa"
                strokeWidth="1"
                strokeOpacity="0.7"
                points={buildPolyline(rows, oc.bbCols.middle, xOf, yOf)}
              />
              <polyline
                fill="none"
                stroke="#a78bfa"
                strokeWidth="1.2"
                strokeDasharray="4,2"
                points={buildPolyline(rows, oc.bbCols.lower, xOf, yOf)}
              />
            </g>
          )}

          {/* Candlesticks or Close line */}
          {hasCandles && showCandles ? (
            rows.map((r, i) => {
              const o = num(r, 'Open');
              const h = num(r, 'High');
              const l = num(r, 'Low');
              const c = num(r, 'Close');
              if (o === null || h === null || l === null || c === null) return null;
              const up = c >= o;
              const color = up ? '#6cc9ac' : '#f87171';
              const cx = xOf(i);
              const bodyTop = yOf(Math.max(o, c));
              const bodyBot = yOf(Math.min(o, c));
              const bh = Math.max(1.2, bodyBot - bodyTop);
              return (
                <g key={i}>
                  <line x1={cx} y1={yOf(h)} x2={cx} y2={yOf(l)} stroke={color} strokeWidth="1" />
                  <rect
                    x={cx - candleW / 2}
                    y={bodyTop}
                    width={candleW}
                    height={bh}
                    fill={up ? '#6cc9ac' : '#f87171'}
                    fillOpacity={up ? 0.85 : 0.9}
                  />
                </g>
              );
            })
          ) : (
            <polyline
              fill="none"
              stroke="#e4edf5"
              strokeWidth="1.6"
              points={buildPolyline(rows, data.priceCol, xOf, yOf)}
            />
          )}

          {/* SMA overlays */}
          {showSMA &&
            oc.smaCols.map((col, idx) => (
              <polyline
                key={col}
                fill="none"
                stroke={idx === 0 ? '#60a5fa' : '#38bdf8'}
                strokeWidth="1.6"
                points={buildPolyline(rows, col, xOf, yOf)}
              />
            ))}

          {/* EMA overlays */}
          {showEMA &&
            oc.emaCols.map((col, idx) => (
              <polyline
                key={col}
                fill="none"
                stroke={idx === 0 ? '#facc15' : '#f59e0b'}
                strokeWidth="1.6"
                points={buildPolyline(rows, col, xOf, yOf)}
              />
            ))}

          {/* VWAP overlay */}
          {showVWAP && oc.vwapCol && (
            <polyline
              fill="none"
              stroke="#fb923c"
              strokeWidth="1.6"
              strokeDasharray="5,2"
              points={buildPolyline(rows, oc.vwapCol, xOf, yOf)}
            />
          )}

          {/* Buy/Sell signal markers */}
          {showSignals &&
            oc.signalCol &&
            rows.map((r, i) => {
              const sig = num(r, oc.signalCol);
              if (sig !== 1 && sig !== -1) return null;
              const cx = xOf(i);
              const baseVal = sig === 1 ? (num(r, 'Low') ?? num(r, data.priceCol)) : (num(r, 'High') ?? num(r, data.priceCol));
              if (baseVal === null) return null;
              const yy = yOf(baseVal);
              if (sig === 1) {
                return <polygon key={`sig-${i}`} points={`${cx},${yy + 4} ${cx - 4},${yy + 11} ${cx + 4},${yy + 11}`} fill="#6cc9ac" />;
              }
              return <polygon key={`sig-${i}`} points={`${cx},${yy - 4} ${cx - 4},${yy - 11} ${cx + 4},${yy - 11}`} fill="#f87171" />;
            })}

          {/* Crosshair */}
          {hoverIdx !== null && (
            <line
              x1={xOf(hoverIdx)}
              y1={padT}
              x2={xOf(hoverIdx)}
              y2={mainH - padB}
              stroke="#facc15"
              strokeWidth="1"
              strokeDasharray="3,3"
              strokeOpacity="0.65"
            />
          )}

          {/* X-axis edge labels */}
          {rows.length > 0 && (
            <>
              <text x={padL} y={mainH - 6} fontSize="10" fill="#7c96b0" fontFamily="monospace">
                {getDateLabel(rows[0], 0)}
              </text>
              <text x={padL + plotW / 2} y={mainH - 6} textAnchor="middle" fontSize="10" fill="#7c96b0" fontFamily="monospace">
                {getDateLabel(rows[Math.floor(rows.length / 2)], Math.floor(rows.length / 2))}
              </text>
              <text x={W - padR} y={mainH - 6} textAnchor="end" fontSize="10" fill="#7c96b0" fontFamily="monospace">
                {getDateLabel(rows[rows.length - 1], rows.length - 1)}
              </text>
            </>
          )}
        </svg>
      </div>

      {/* Subpanel: Returns / RLA vs Cumulative Return */}
      {showReturnSub && oc.returnCols && (
        <ReturnSubpanel rows={rows} cols={oc.returnCols.filter((c) => data.dataset.columns.includes(c))} W={W} padL={padL} padR={padR} xOf={xOf} />
      )}

      {/* Subpanel: RSI */}
      {showRsiSub && oc.rsiCols && (
        <RsiSubpanel rows={rows} cfg={oc.rsiCols} W={W} padL={padL} padR={padR} xOf={xOf} />
      )}

      {/* Subpanel: MACD */}
      {showMacdSub && oc.macdCols && (
        <MacdSubpanel rows={rows} cfg={oc.macdCols} W={W} padL={padL} padR={padR} xOf={xOf} />
      )}

      {/* Subpanel: Volume & OBV */}
      {showVolSub && oc.volumeCols && (
        <VolumeSubpanel rows={rows} cfg={oc.volumeCols} W={W} padL={padL} padR={padR} xOf={xOf} />
      )}

      {/* Formulas & notes */}
      {(data.formulas.length > 0 || data.notes.length > 0) && (
        <div className="rounded-md border border-[#243549] bg-[#0d1520] px-3 py-2.5 space-y-1.5 text-xs print:bg-[#f8fafc] print:border-[#cbd5e1]">
          {data.formulas.length > 0 && (
            <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[#9bdcc6] print:text-[#0f766e]">
              {data.formulas.map((f, i) => (
                <span key={i}>{f}</span>
              ))}
            </div>
          )}
          {data.notes.map((note, i) => (
            <p key={i} className="text-[#98b0c7] flex items-start gap-1.5 leading-relaxed print:text-[#475569]">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#facc15]" />
              <span>{note}</span>
            </p>
          ))}
        </div>
      )}

      {/* Last 10 rows table */}
      {!compact && (
        <div className="overflow-x-auto rounded-md border border-[#243549]">
          <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
            <thead>
              <tr className="bg-[#121c2a] text-[#8fa8c1] border-b border-[#243549]">
                {previewCols.map((c) => (
                  <th key={c} className="px-2 py-1.5 text-right first:text-left font-medium whitespace-nowrap">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {previewRows.map((row, rIdx) => (
                <tr key={rIdx} className="border-b border-[#1c2b3d] last:border-b-0 hover:bg-[#172334]/50">
                  {previewCols.map((c) => {
                    const v = row[c];
                    const isPos = c.includes('signal') || c.includes('regime') || c.includes('cross');
                    const colorClass =
                      isPos && typeof v === 'number'
                        ? v > 0
                          ? 'text-[#6cc9ac] font-semibold'
                          : v < 0
                            ? 'text-[#f87171] font-semibold'
                            : 'text-[#6e88a1]'
                        : 'text-[#cbd5e1]';
                    return (
                      <td key={c} className={`px-2 py-1 text-right first:text-left whitespace-nowrap ${colorClass}`}>
                        {v === null || v === undefined
                          ? 'NaN'
                          : typeof v === 'number'
                            ? Number.isInteger(v)
                              ? String(v)
                              : fmtVal(v, 4)
                            : String(v)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="px-2 py-1 text-[10px] text-[#6e88a1] bg-[#0f1722] border-t border-[#1c2b3d]">
            Últimas {previewRows.length} filas de {allRows.length} · Columnas generadas: {data.generatedColumns.join(', ')}
          </div>
        </div>
      )}
    </div>
  );
}

function ReturnSubpanel({
  rows,
  cols,
  W,
  padL,
  padR,
  xOf,
}: {
  rows: DataRow[];
  cols: string[];
  W: number;
  padL: number;
  padR: number;
  xOf: (i: number) => number;
}) {
  const H = 105;
  const padT = 16;
  const padB = 10;
  let mn = 0;
  let mx = 0;
  for (const r of rows) {
    for (const c of cols) {
      const v = num(r, c);
      if (v !== null) {
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
  }
  if (mn === mx) { mn -= 0.01; mx += 0.01; }
  const yOf = (v: number) => padT + ((mx - v) / (mx - mn)) * (H - padT - padB);
  const y0 = yOf(0);
  const isBarMode = cols.length === 1 && (cols[0] === 'simple_return' || cols[0] === 'log_return');
  const barW = Math.max(1.5, ((W - padL - padR) / Math.max(1, rows.length)) * 0.72);
  const palette = ['#6cc9ac', '#facc15', '#60a5fa'];

  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] px-2 pt-1.5 pb-1 print:bg-white print:border-[#cbd5e1]">
      <div className="flex items-center justify-between text-[10px] font-mono text-[#8fa8c1] px-1">
        <span>Subpanel: {cols.join(' vs ')}</span>
        <span className="flex gap-2">
          {cols.map((c, i) => (
            <span key={c} style={{ color: palette[i % palette.length] }}>● {c}</span>
          ))}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        <line x1={padL} y1={y0} x2={W - padR} y2={y0} stroke="#334861" strokeDasharray="3,3" />
        <text x={padL - 6} y={yOf(mx) + 3} textAnchor="end" fontSize="9" fill="#7c96b0" fontFamily="monospace">{(mx * 100).toFixed(1)}%</text>
        <text x={padL - 6} y={yOf(mn) + 3} textAnchor="end" fontSize="9" fill="#7c96b0" fontFamily="monospace">{(mn * 100).toFixed(1)}%</text>
        {isBarMode
          ? rows.map((r, i) => {
              const v = num(r, cols[0]);
              if (v === null) return null;
              const y = yOf(v);
              return (
                <rect
                  key={i}
                  x={xOf(i) - barW / 2}
                  y={Math.min(y, y0)}
                  width={barW}
                  height={Math.max(1, Math.abs(y - y0))}
                  fill={v >= 0 ? '#6cc9ac' : '#f87171'}
                  fillOpacity="0.8"
                />
              );
            })
          : cols.map((c, ci) => (
              <polyline
                key={c}
                fill="none"
                stroke={palette[ci % palette.length]}
                strokeWidth="1.5"
                strokeDasharray={ci === 1 ? '4,2' : undefined}
                points={buildPolyline(rows, c, xOf, yOf)}
              />
            ))}
      </svg>
    </div>
  );
}

function RsiSubpanel({
  rows,
  cfg,
  W,
  padL,
  padR,
  xOf,
}: {
  rows: DataRow[];
  cfg: { value: string; overbought: number; oversold: number };
  W: number;
  padL: number;
  padR: number;
  xOf: (i: number) => number;
}) {
  const H = 100;
  const padT = 10;
  const padB = 10;
  const yOf = (v: number) => padT + ((100 - Math.max(0, Math.min(100, v))) / 100) * (H - padT - padB);
  const obY = yOf(cfg.overbought);
  const osY = yOf(cfg.oversold);

  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] px-2 pt-1.5 pb-1 print:bg-white print:border-[#cbd5e1]">
      <div className="flex items-center justify-between text-[10px] font-mono text-[#8fa8c1] px-1">
        <span>RSI (Wilder)</span>
        <span>Sobrecompra {cfg.overbought} / Sobreventa {cfg.oversold}</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        <rect x={padL} y={obY} width={W - padL - padR} height={Math.max(1, osY - obY)} fill="#60a5fa" fillOpacity="0.06" />
        <line x1={padL} y1={obY} x2={W - padR} y2={obY} stroke="#f87171" strokeDasharray="3,3" strokeOpacity="0.8" />
        <line x1={padL} y1={osY} x2={W - padR} y2={osY} stroke="#6cc9ac" strokeDasharray="3,3" strokeOpacity="0.8" />
        <text x={padL - 6} y={obY + 3} textAnchor="end" fontSize="9" fill="#f87171" fontFamily="monospace">{cfg.overbought}</text>
        <text x={padL - 6} y={yOf(50) + 3} textAnchor="end" fontSize="9" fill="#7c96b0" fontFamily="monospace">50</text>
        <text x={padL - 6} y={osY + 3} textAnchor="end" fontSize="9" fill="#6cc9ac" fontFamily="monospace">{cfg.oversold}</text>
        <polyline fill="none" stroke="#a78bfa" strokeWidth="1.5" points={buildPolyline(rows, cfg.value, xOf, yOf)} />
      </svg>
    </div>
  );
}

function MacdSubpanel({
  rows,
  cfg,
  W,
  padL,
  padR,
  xOf,
}: {
  rows: DataRow[];
  cfg: { line: string; signal: string; hist: string };
  W: number;
  padL: number;
  padR: number;
  xOf: (i: number) => number;
}) {
  const H = 105;
  const padT = 10;
  const padB = 10;
  let mn = 0;
  let mx = 0;
  for (const r of rows) {
    for (const k of [cfg.line, cfg.signal, cfg.hist]) {
      const v = num(r, k);
      if (v !== null) {
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
  }
  if (mn === mx) { mn -= 1; mx += 1; }
  const yOf = (v: number) => padT + ((mx - v) / (mx - mn)) * (H - padT - padB);
  const y0 = yOf(0);
  const barW = Math.max(1.5, ((W - padL - padR) / Math.max(1, rows.length)) * 0.65);

  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] px-2 pt-1.5 pb-1 print:bg-white print:border-[#cbd5e1]">
      <div className="flex items-center justify-between text-[10px] font-mono text-[#8fa8c1] px-1">
        <span>MACD</span>
        <span className="flex gap-2">
          <span className="text-[#60a5fa]">● MACD</span>
          <span className="text-[#facc15]">● Señal</span>
          <span className="text-[#6cc9ac]">▮ Histograma</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        <line x1={padL} y1={y0} x2={W - padR} y2={y0} stroke="#334861" strokeDasharray="3,3" />
        <text x={padL - 6} y={yOf(mx) + 3} textAnchor="end" fontSize="9" fill="#7c96b0" fontFamily="monospace">{fmtVal(mx, 2)}</text>
        <text x={padL - 6} y={yOf(mn) + 3} textAnchor="end" fontSize="9" fill="#7c96b0" fontFamily="monospace">{fmtVal(mn, 2)}</text>
        {rows.map((r, i) => {
          const h = num(r, cfg.hist);
          if (h === null) return null;
          const y = yOf(h);
          return (
            <rect
              key={i}
              x={xOf(i) - barW / 2}
              y={Math.min(y, y0)}
              width={barW}
              height={Math.max(1, Math.abs(y - y0))}
              fill={h >= 0 ? '#6cc9ac' : '#f87171'}
              fillOpacity="0.65"
            />
          );
        })}
        <polyline fill="none" stroke="#60a5fa" strokeWidth="1.4" points={buildPolyline(rows, cfg.line, xOf, yOf)} />
        <polyline fill="none" stroke="#facc15" strokeWidth="1.2" points={buildPolyline(rows, cfg.signal, xOf, yOf)} />
      </svg>
    </div>
  );
}

function VolumeSubpanel({
  rows,
  cfg,
  W,
  padL,
  padR,
  xOf,
}: {
  rows: DataRow[];
  cfg: { volume: string; sma: string };
  W: number;
  padL: number;
  padR: number;
  xOf: (i: number) => number;
}) {
  const H = 95;
  const padT = 10;
  const padB = 10;
  let mx = 0;
  for (const r of rows) {
    const v = num(r, cfg.volume);
    if (v !== null && v > mx) mx = v;
  }
  if (mx <= 0) mx = 1;
  const yOf = (v: number) => padT + ((mx - v) / mx) * (H - padT - padB);
  const y0 = yOf(0);
  const barW = Math.max(1.5, ((W - padL - padR) / Math.max(1, rows.length)) * 0.72);

  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] px-2 pt-1.5 pb-1 print:bg-white print:border-[#cbd5e1]">
      <div className="flex items-center justify-between text-[10px] font-mono text-[#8fa8c1] px-1">
        <span>Volumen y SMA</span>
        <span className="flex gap-2">
          <span className="text-[#60a5fa]">▮ Volumen</span>
          <span className="text-[#facc15]">— {cfg.sma}</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        <text x={padL - 6} y={padT + 4} textAnchor="end" fontSize="9" fill="#7c96b0" fontFamily="monospace">{fmtVal(mx, 0)}</text>
        <text x={padL - 6} y={y0} textAnchor="end" fontSize="9" fill="#7c96b0" fontFamily="monospace">0</text>
        {rows.map((r, i) => {
          const v = num(r, cfg.volume);
          if (v === null) return null;
          const o = num(r, 'Open');
          const c = num(r, 'Close');
          const up = o !== null && c !== null ? c >= o : true;
          const y = yOf(v);
          return (
            <rect
              key={i}
              x={xOf(i) - barW / 2}
              y={y}
              width={barW}
              height={Math.max(1, y0 - y)}
              fill={up ? '#6cc9ac' : '#f87171'}
              fillOpacity="0.48"
            />
          );
        })}
        <polyline fill="none" stroke="#facc15" strokeWidth="1.4" points={buildPolyline(rows, cfg.sma, xOf, yOf)} />
      </svg>
    </div>
  );
}
