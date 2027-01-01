import { useState } from 'react';
import {
  ACFResult,
  ARIMAResult,
  BoxplotResult,
  HistogramResult,
  KMeansResult,
  MatrixResult,
  NormalityColumnResult,
  RegressionResult,
  ScatterResult,
  TimePlotResult,
} from '../engine/types';
import {
  computeFitBand,
  computeResidualBand,
  computeResidualDistribution,
} from '../engine/regressionChart';

function niceFmt(n: number): string {
  if (!Number.isFinite(n)) return '—';
  const clean = Math.abs(n) < 1e-9 ? 0 : n;
  const abs = Math.abs(clean);
  if (abs >= 1000) return clean.toFixed(0);
  if (abs >= 100) return clean.toFixed(1);
  if (abs >= 1) return clean.toFixed(2);
  return clean.toFixed(3);
}

function ticks(min: number, max: number, count = 5): number[] {
  if (min === max) return [min];
  const step = (max - min) / (count - 1);
  return Array.from({ length: count }, (_, i) => min + i * step);
}

export function ScatterChart({ data }: { data: ScatterResult }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 640;
  const h = 300;
  const pad = { top: 20, right: 24, bottom: 42, left: 60 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const xs = data.points.map((p) => p.x);
  const ys = data.points.map((p) => p.y);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yLineMin = data.intercept + data.slope * xMin;
  const yLineMax = data.intercept + data.slope * xMax;
  const yMin = Math.min(...ys, yLineMin, yLineMax);
  const yMax = Math.max(...ys, yLineMin, yLineMax);
  const xPad = (xMax - xMin || 1) * 0.06;
  const yPad = (yMax - yMin || 1) * 0.08;
  const domX0 = xMin - xPad;
  const domX1 = xMax + xPad;
  const domY0 = yMin - yPad;
  const domY1 = yMax + yPad;

  const sx = (x: number) => pad.left + ((x - domX0) / (domX1 - domX0)) * pw;
  const sy = (y: number) => pad.top + ph - ((y - domY0) / (domY1 - domY0)) * ph;

  const hovered = hoverIdx !== null ? data.points[hoverIdx] : null;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">{data.title || `${data.yCol} vs ${data.xCol}`}</span>
        <span className="font-mono tabular-nums">
          n={data.n} · r={data.corr.toFixed(3)} · R²={data.r2.toFixed(4)}
        </span>
      </div>
      <div className="relative w-full overflow-hidden rounded-lg bg-[#0d1520] border border-[#243549]">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label={`Gráfico de dispersión ${data.yCol} frente a ${data.xCol}`}>
          {ticks(domY0, domY1, 5).map((t, i) => (
            <g key={`y-${i}`}>
              <line x1={pad.left} x2={w - pad.right} y1={sy(t)} y2={sy(t)} stroke="#1e2d42" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={sy(t) + 4} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                {niceFmt(t)}
              </text>
            </g>
          ))}
          {ticks(domX0, domX1, 5).map((t, i) => (
            <g key={`x-${i}`}>
              <line x1={sx(t)} x2={sx(t)} y1={pad.top} y2={h - pad.bottom} stroke="#1a2738" />
              <text x={sx(t)} y={h - pad.bottom + 16} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                {niceFmt(t)}
              </text>
            </g>
          ))}
          {/* Bright yellow OLS regression line (Quantlabs-Blueprints signature) */}
          <line
            x1={sx(xMin)}
            y1={sy(yLineMin)}
            x2={sx(xMax)}
            y2={sy(yLineMax)}
            stroke="#facc15"
            strokeWidth="2.5"
            strokeLinecap="round"
          />
          {data.points.map((p, i) => (
            <circle
              key={i}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={hoverIdx === i ? 5.5 : 3.2}
              fill={hoverIdx === i ? '#facc15' : '#6cc9ac'}
              fillOpacity={hoverIdx === i ? 1 : 0.78}
              stroke="#0d141e"
              strokeWidth="0.8"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
              className="cursor-crosshair"
            />
          ))}
          <text x={pad.left + pw / 2} y={h - 6} textAnchor="middle" fill="#98b0c7" fontSize="11">
            {data.xCol}
          </text>
          <text
            x={16}
            y={pad.top + ph / 2}
            textAnchor="middle"
            fill="#98b0c7"
            fontSize="11"
            transform={`rotate(-90 16 ${pad.top + ph / 2})`}
          >
            {data.yCol}
          </text>
        </svg>
        {hovered && (
          <div className="pointer-events-none absolute top-2 right-2 rounded-md bg-[#121c2a]/95 border border-[#354c66] px-2.5 py-1.5 text-xs font-mono tabular-nums text-[#e4edf5]">
            {data.xCol}: {niceFmt(hovered.x)} · {data.yCol}: {niceFmt(hovered.y)}
          </div>
        )}
      </div>
      <div className="text-xs font-mono text-[#facc15] tabular-nums">
        Recta OLS: {data.yCol}̂ = {data.intercept.toFixed(3)} {data.slope >= 0 ? '+' : '−'} {Math.abs(data.slope).toFixed(3)}·{data.xCol}
      </div>
    </div>
  );
}

export function HistogramChart({ data }: { data: HistogramResult }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 640;
  const h = 250;
  const pad = { top: 20, right: 20, bottom: 38, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const maxCount = Math.max(...data.bins.map((b) => b.count), 1);
  const x0 = data.bins[0].x0;
  const x1 = data.bins[data.bins.length - 1].x1;
  const barW = pw / data.bins.length;
  const meanX = pad.left + ((data.mean - x0) / (x1 - x0 || 1)) * pw;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">Histograma: {data.column}</span>
        <span className="font-mono tabular-nums">
          n={data.n} · faltantes={data.missing} · μ={niceFmt(data.mean)} · σ={niceFmt(data.std)}
        </span>
      </div>
      <div className="relative rounded-lg bg-[#0d1520] border border-[#243549] overflow-hidden">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label={`Histograma de ${data.column}`}>
          {ticks(0, maxCount, 4).map((t, i) => {
            const y = pad.top + ph - (t / maxCount) * ph;
            return (
              <g key={i}>
                <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#1e2d42" strokeDasharray="3 3" />
                <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                  {Math.round(t)}
                </text>
              </g>
            );
          })}
          {data.bins.map((b, i) => {
            const bh = (b.count / maxCount) * ph;
            const bx = pad.left + i * barW + 1;
            const by = pad.top + ph - bh;
            return (
              <rect
                key={i}
                x={bx}
                y={by}
                width={Math.max(2, barW - 2)}
                height={bh}
                rx="2"
                fill={hoverIdx === i ? '#facc15' : '#60a5fa'}
                fillOpacity={hoverIdx === i ? 0.95 : 0.78}
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
              />
            );
          })}
          <line x1={meanX} x2={meanX} y1={pad.top} y2={pad.top + ph} stroke="#facc15" strokeWidth="1.5" strokeDasharray="4 3" />
          <text x={pad.left} y={h - 14} textAnchor="start" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
            {niceFmt(x0)}
          </text>
          <text x={pad.left + pw / 2} y={h - 14} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
            {niceFmt((x0 + x1) / 2)}
          </text>
          <text x={w - pad.right} y={h - 14} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
            {niceFmt(x1)}
          </text>
        </svg>
        {hoverIdx !== null && (
          <div className="pointer-events-none absolute top-2 right-2 rounded-md bg-[#121c2a]/95 border border-[#354c66] px-2.5 py-1.5 text-xs font-mono tabular-nums text-[#e4edf5]">
            [{niceFmt(data.bins[hoverIdx].x0)}, {niceFmt(data.bins[hoverIdx].x1)}]: {data.bins[hoverIdx].count} obs.
          </div>
        )}
      </div>
    </div>
  );
}

export function BoxPlotChart({ data }: { data: BoxplotResult }) {
  const w = 640;
  const h = 230;
  const pad = { top: 28, right: 32, bottom: 38, left: 40 };
  const pw = w - pad.left - pad.right;
  const cy = 112;
  const boxH = 62;
  const span = data.max - data.min || 1;
  const dom0 = data.min - span * 0.08;
  const dom1 = data.max + span * 0.08;
  const sx = (v: number) => pad.left + ((v - dom0) / (dom1 - dom0)) * pw;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">{data.title}</span>
        <span className="font-mono tabular-nums">
          n={data.n} · Q1={niceFmt(data.q1)} · Med={niceFmt(data.median)} · Q3={niceFmt(data.q3)} · Atípicos={data.outliers.length}
        </span>
      </div>
      <div className="rounded-lg bg-[#0d1520] border border-[#243549] overflow-hidden">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label={`Boxplot de ${data.column}`}>
          {ticks(dom0, dom1, 6).map((t, i) => (
            <g key={i}>
              <line x1={sx(t)} x2={sx(t)} y1={24} y2={h - 32} stroke="#1a2738" />
              <text x={sx(t)} y={h - 14} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                {niceFmt(t)}
              </text>
            </g>
          ))}
          {/* Whiskers */}
          <line x1={sx(data.lowerWhisker)} x2={sx(data.upperWhisker)} y1={cy} y2={cy} stroke="#98b0c7" strokeWidth="2" />
          <line x1={sx(data.lowerWhisker)} x2={sx(data.lowerWhisker)} y1={cy - 18} y2={cy + 18} stroke="#98b0c7" strokeWidth="2" />
          <line x1={sx(data.upperWhisker)} x2={sx(data.upperWhisker)} y1={cy - 18} y2={cy + 18} stroke="#98b0c7" strokeWidth="2" />
          {/* Box */}
          <rect
            x={sx(data.q1)}
            y={cy - boxH / 2}
            width={Math.max(4, sx(data.q3) - sx(data.q1))}
            height={boxH}
            rx="4"
            fill={data.color}
            fillOpacity="0.28"
            stroke={data.color}
            strokeWidth="2"
          />
          {/* Median line */}
          <line x1={sx(data.median)} x2={sx(data.median)} y1={cy - boxH / 2} y2={cy + boxH / 2} stroke="#facc15" strokeWidth="2.5" />
          {/* Mean diamond */}
          <polygon
            points={`${sx(data.mean)},${cy - 6} ${sx(data.mean) + 6},${cy} ${sx(data.mean)},${cy + 6} ${sx(data.mean) - 6},${cy}`}
            fill="#e4edf5"
          />
          {/* Outliers */}
          {data.outliers.map((o, i) => (
            <circle key={i} cx={sx(o)} cy={cy} r="4" fill="#f87171" stroke="#0d141e" strokeWidth="1" />
          ))}
          <text x={sx(data.q1)} y={cy - boxH / 2 - 8} textAnchor="middle" fill="#98b0c7" fontSize="9.5" className="font-mono">Q1</text>
          <text x={sx(data.median)} y={cy - boxH / 2 - 8} textAnchor="middle" fill="#facc15" fontSize="9.5" className="font-mono">Med</text>
          <text x={sx(data.q3)} y={cy - boxH / 2 - 8} textAnchor="middle" fill="#98b0c7" fontSize="9.5" className="font-mono">Q3</text>
        </svg>
      </div>
      {data.replacement && (
        <p className="text-xs text-[#facc15]">
          Reemplazo condicional aplicado ({data.column} {data.replacement.operator} {data.replacement.threshold}):{' '}
          <span className="font-mono tabular-nums">{data.replacement.replacedCount}</span> observaciones sustituidas por la media original ({niceFmt(data.replacement.originalMean)}). La tabla resultante está disponible en la salida <span className="font-mono">data</span>.
        </p>
      )}
    </div>
  );
}

export function TimeSeriesChart({ data }: { data: TimePlotResult }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 640;
  const h = 260;
  const pad = { top: 20, right: 24, bottom: 42, left: 60 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const xs = data.series.map((p) => p.x);
  const ys = data.series.map((p) => p.y);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const y0Raw = Math.min(...ys);
  const y1Raw = Math.max(...ys);
  const yPad = (y1Raw - y0Raw || 1) * 0.1;
  const y0 = y0Raw - yPad;
  const y1 = y1Raw + yPad;

  const sx = (x: number) => pad.left + ((x - x0) / (x1 - x0 || 1)) * pw;
  const sy = (y: number) => pad.top + ph - ((y - y0) / (y1 - y0 || 1)) * ph;
  const d = data.series.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(' ');

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">{data.title}</span>
        <span className="font-mono tabular-nums">n={data.n} · faltantes={data.missing}</span>
      </div>
      <div className="relative rounded-lg bg-[#0d1520] border border-[#243549] overflow-hidden">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label={data.title}>
          {ticks(y0, y1, 5).map((t, i) => (
            <g key={i}>
              <line x1={pad.left} x2={w - pad.right} y1={sy(t)} y2={sy(t)} stroke="#1e2d42" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={sy(t) + 4} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                {niceFmt(t)}
              </text>
            </g>
          ))}
          {ticks(x0, x1, Math.min(6, data.series.length)).map((t, i) => (
            <text key={i} x={sx(t)} y={h - pad.bottom + 16} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
              {Math.round(t)}
            </text>
          ))}
          <path d={d} fill="none" stroke={data.color} strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
          {data.series.map((p, i) => (
            <circle
              key={i}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={hoverIdx === i ? 5 : 2.3}
              fill={data.color}
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          ))}
          {data.showLegend && (
            <g transform={`translate(${w - pad.right - 130}, 12)`}>
              <line x1="0" x2="18" y1="6" y2="6" stroke={data.color} strokeWidth="2.5" />
              <text x="24" y="10" fill="#cbd5e1" fontSize="10">{data.valueCol}</text>
            </g>
          )}
          <text x={pad.left + pw / 2} y={h - 6} textAnchor="middle" fill="#98b0c7" fontSize="11">{data.xLabel}</text>
          <text x={16} y={pad.top + ph / 2} textAnchor="middle" fill="#98b0c7" fontSize="11" transform={`rotate(-90 16 ${pad.top + ph / 2})`}>{data.yLabel}</text>
        </svg>
        {hoverIdx !== null && (
          <div className="pointer-events-none absolute top-2 left-16 rounded-md bg-[#121c2a]/95 border border-[#354c66] px-2.5 py-1 text-xs font-mono tabular-nums text-[#e4edf5]">
            {data.series[hoverIdx].label}: {niceFmt(data.series[hoverIdx].y)}
          </div>
        )}
      </div>
    </div>
  );
}

export function QQPlotChart({ col }: { col: NormalityColumnResult }) {
  const w = 340;
  const h = 220;
  const pad = { top: 18, right: 16, bottom: 32, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const ths = col.qq.map((p) => p.theoretical);
  const sps = col.qq.map((p) => p.sample);
  const x0 = Math.min(...ths);
  const x1 = Math.max(...ths);
  const y0 = Math.min(...sps);
  const y1 = Math.max(...sps);
  const sx = (x: number) => pad.left + ((x - x0) / (x1 - x0 || 1)) * pw;
  const sy = (y: number) => pad.top + ph - ((y - y0) / (y1 - y0 || 1)) * ph;

  // Reference line passing through (mean - std, mean + std)
  const rx0 = x0;
  const rx1 = x1;
  const ry0 = col.mean + col.std * rx0;
  const ry1 = col.mean + col.std * rx1;

  return (
    <div className="rounded-lg bg-[#0d1520] border border-[#243549] p-2">
      <div className="text-[11px] font-medium text-[#e4edf5] mb-1 px-1">Q–Q Normal: {col.column}</div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label={`Gráfico Q-Q de ${col.column}`}>
        <line x1={sx(rx0)} y1={sy(ry0)} x2={sx(rx1)} y2={sy(ry1)} stroke="#facc15" strokeWidth="1.5" strokeDasharray="4 3" />
        {col.qq.map((p, i) => (
          <circle key={i} cx={sx(p.theoretical)} cy={sy(p.sample)} r="2.8" fill="#60a5fa" fillOpacity="0.82" />
        ))}
        <text x={pad.left + pw / 2} y={h - 6} textAnchor="middle" fill="#89a3bc" fontSize="9.5">Cuantiles teóricos N(0,1)</text>
        <text x={12} y={pad.top + ph / 2} textAnchor="middle" fill="#89a3bc" fontSize="9.5" transform={`rotate(-90 12 ${pad.top + ph / 2})`}>Muestra</text>
      </svg>
    </div>
  );
}

export function MatrixHeatmap({ data }: { data: MatrixResult }) {
  const isCorr = data.kind === 'correlation';
  const maxAbs = isCorr
    ? 1
    : Math.max(1e-6, ...data.values.flat().map((v) => Math.abs(v)));

  const cellBg = (val: number) => {
    const norm = Math.max(-1, Math.min(1, val / maxAbs));
    if (norm >= 0) return `rgba(108, 201, 172, ${(0.08 + norm * 0.48).toFixed(2)})`;
    return `rgba(248, 113, 113, ${(0.08 + Math.abs(norm) * 0.45).toFixed(2)})`;
  };

  return (
    <div className="space-y-2 overflow-x-auto">
      <div className="text-xs text-[#98b0c7]">
        {isCorr ? 'Matriz de correlación de Pearson' : 'Matriz de varianzas y covarianzas'} · n={data.n}
      </div>
      <table className="w-full text-xs border-collapse font-mono tabular-nums">
        <thead>
          <tr>
            <th className="p-2 text-left text-[#98b0c7] border-b border-[#243549]" />
            {data.columns.map((c) => (
              <th key={c} className="p-2 text-right text-[#cbd5e1] border-b border-[#243549] font-medium whitespace-nowrap">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.columns.map((rowCol, i) => (
            <tr key={rowCol}>
              <td className="p-2 text-left text-[#cbd5e1] border-b border-[#1c2b3d] font-medium whitespace-nowrap">
                {rowCol}
              </td>
              {data.columns.map((col, j) => {
                const v = data.values[i][j];
                return (
                  <td
                    key={col}
                    className="p-2 text-right border-b border-[#1c2b3d] text-[#e4edf5]"
                    style={{ backgroundColor: cellBg(v) }}
                  >
                    {niceFmt(v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const CLUSTER_COLORS = ['#6cc9ac', '#60a5fa', '#facc15', '#a78bfa', '#f59e0b', '#f87171'];

export function KMeansChart({ data }: { data: KMeansResult }) {
  const w = 640;
  const h = 280;
  const pad = { top: 20, right: 20, bottom: 38, left: 52 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const xs = data.points.map((p) => p.x);
  const ys = data.points.map((p) => p.y);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const y0 = Math.min(...ys);
  const y1 = Math.max(...ys);
  const sx = (x: number) => pad.left + ((x - x0) / (x1 - x0 || 1)) * pw;
  const sy = (y: number) => pad.top + ph - ((y - y0) / (y1 - y0 || 1)) * ph;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">Agrupación K-means (k={data.k})</span>
        <span className="font-mono tabular-nums">n={data.n} · Silueta={data.silhouette.toFixed(3)} · Inercia={niceFmt(data.inertia)}</span>
      </div>
      <div className="rounded-lg bg-[#0d1520] border border-[#243549] overflow-hidden">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label="Gráfico de grupos K-means">
          {data.points.map((p, i) => (
            <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r="3.8" fill={CLUSTER_COLORS[p.cluster % CLUSTER_COLORS.length]} fillOpacity="0.82" />
          ))}
          {data.centers.map((c, idx) => (
            <g key={idx}>
              <circle cx={sx(c[0])} cy={sy(c[1])} r="7" fill="none" stroke="#ffffff" strokeWidth="2" />
              <circle cx={sx(c[0])} cy={sy(c[1])} r="3" fill={CLUSTER_COLORS[idx % CLUSTER_COLORS.length]} />
            </g>
          ))}
          <text x={pad.left + pw / 2} y={h - 10} textAnchor="middle" fill="#98b0c7" fontSize="11">{data.xCol}</text>
          <text x={16} y={pad.top + ph / 2} textAnchor="middle" fill="#98b0c7" fontSize="11" transform={`rotate(-90 16 ${pad.top + ph / 2})`}>{data.yCol}</text>
        </svg>
      </div>
    </div>
  );
}

export function ACFChart({ data }: { data: ACFResult }) {
  const w = 640;
  const h = 220;
  const pad = { top: 20, right: 20, bottom: 36, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const zeroY = pad.top + ph / 2;
  const sy = (v: number) => zeroY - v * (ph / 2) * 0.9;
  const stepX = pw / Math.max(1, data.lags.length);

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap justify-between gap-2 text-xs text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">Correlograma ACF: {data.column}</span>
        <span className="font-mono tabular-nums">n={data.n} · Banda 95%: ±{data.lags[0]?.ci.toFixed(3)}</span>
      </div>
      <div className="rounded-lg bg-[#0d1520] border border-[#243549] overflow-hidden">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label={`ACF de ${data.column}`}>
          <line x1={pad.left} x2={w - pad.right} y1={zeroY} y2={zeroY} stroke="#354c66" />
          <line x1={pad.left} x2={w - pad.right} y1={sy(data.lags[0]?.ci ?? 0)} y2={sy(data.lags[0]?.ci ?? 0)} stroke="#60a5fa" strokeDasharray="4 3" strokeOpacity="0.65" />
          <line x1={pad.left} x2={w - pad.right} y1={sy(-(data.lags[0]?.ci ?? 0))} y2={sy(-(data.lags[0]?.ci ?? 0))} stroke="#60a5fa" strokeDasharray="4 3" strokeOpacity="0.65" />
          {data.lags.map((l, i) => {
            const cx = pad.left + (i + 0.5) * stepX;
            const y = sy(l.value);
            return (
              <g key={l.lag}>
                <line x1={cx} x2={cx} y1={zeroY} y2={y} stroke="#6cc9ac" strokeWidth="6" strokeLinecap="round" />
                <text x={cx} y={h - 12} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono">{l.lag}</text>
              </g>
            );
          })}
          <text x={pad.left - 8} y={pad.top + 8} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono">+1</text>
          <text x={pad.left - 8} y={zeroY + 4} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono">0</text>
          <text x={pad.left - 8} y={h - pad.bottom} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono">-1</text>
        </svg>
      </div>
    </div>
  );
}

export function ARForecastChart({ data }: { data: ARIMAResult }) {
  const w = 640;
  const h = 250;
  const pad = { top: 20, right: 24, bottom: 36, left: 54 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const tail = data.actual.slice(-36);
  const allVals = [
    ...tail,
    ...data.forecast.map((f) => f.low95),
    ...data.forecast.map((f) => f.high95),
  ];
  const y0 = Math.min(...allVals);
  const y1 = Math.max(...allVals);
  const totalPts = tail.length + data.forecast.length;
  const sx = (i: number) => pad.left + (i / Math.max(1, totalPts - 1)) * pw;
  const sy = (y: number) => pad.top + ph - ((y - y0) / (y1 - y0 || 1)) * ph;

  const histPath = tail.map((v, i) => `${i === 0 ? 'M' : 'L'} ${sx(i).toFixed(1)} ${sy(v).toFixed(1)}`).join(' ');
  const fStart = tail.length - 1;
  const fcPath = [
    `M ${sx(fStart).toFixed(1)} ${sy(tail[tail.length - 1]).toFixed(1)}`,
    ...data.forecast.map((f, i) => `L ${sx(tail.length + i).toFixed(1)} ${sy(f.value).toFixed(1)}`),
  ].join(' ');
  const bandPath = [
    `M ${sx(fStart).toFixed(1)} ${sy(tail[tail.length - 1]).toFixed(1)}`,
    ...data.forecast.map((f, i) => `L ${sx(tail.length + i).toFixed(1)} ${sy(f.high95).toFixed(1)}`),
    ...[...data.forecast].reverse().map((f, i) => `L ${sx(tail.length + data.forecast.length - 1 - i).toFixed(1)} ${sy(f.low95).toFixed(1)}`),
    'Z',
  ].join(' ');

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap justify-between gap-2 text-xs text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">Pronóstico AR({data.p}): {data.column}</span>
        <span className="font-mono tabular-nums">
          {data.isStationary ? 'Estacionario' : 'No estacionario'} · σ={niceFmt(data.sigma)} · AIC={data.aic.toFixed(1)}
        </span>
      </div>
      <div className="rounded-lg bg-[#0d1520] border border-[#243549] overflow-hidden">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block" role="img" aria-label={`Pronóstico AR(${data.p})`}>
          {ticks(y0, y1, 5).map((t, i) => (
            <g key={i}>
              <line x1={pad.left} x2={w - pad.right} y1={sy(t)} y2={sy(t)} stroke="#1e2d42" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={sy(t) + 4} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                {niceFmt(t)}
              </text>
            </g>
          ))}
          <path d={bandPath} fill="#facc15" fillOpacity="0.16" />
          <path d={histPath} fill="none" stroke="#6cc9ac" strokeWidth="2" />
          <path d={fcPath} fill="none" stroke="#facc15" strokeWidth="2.2" strokeDasharray="5 3" />
          <line x1={sx(fStart)} x2={sx(fStart)} y1={pad.top} y2={pad.top + ph} stroke="#354c66" strokeDasharray="3 3" />
          <text x={pad.left} y={h - 10} fill="#89a3bc" fontSize="10">Últimas {tail.length} obs.</text>
          <text x={w - pad.right} y={h - 10} textAnchor="end" fill="#facc15" fontSize="10">Pronóstico +{data.horizon} (IC 95%)</text>
        </svg>
      </div>
    </div>
  );
}

export function RegressionChart({ data }: { data: RegressionResult }) {
  const [view, setView] = useState<'all' | 'fit' | 'resid' | 'dist'>('all');
  const [hoverFitIdx, setHoverFitIdx] = useState<number | null>(null);
  const [hoverResIdx, setHoverResIdx] = useState<number | null>(null);
  const [hoverBinIdx, setHoverBinIdx] = useState<number | null>(null);

  if (!data.actual.length || !data.fitted.length) return null;

  const fitBand = computeFitBand(data);
  const residBand = computeResidualBand(data);
  const dist = computeResidualDistribution(data.residuals);
  const isSimple = fitBand.isSimple;

  const fitPoints = data.actual.map((yVal, i) => ({
    x: isSimple ? data.xMatrix![i][1] : data.fitted[i],
    y: yVal,
    actual: yVal,
    fitted: data.fitted[i],
    resid: data.residuals[i],
    ciLow: fitBand.obsLow[i],
    ciHigh: fitBand.obsHigh[i],
  }));

  const residPoints = data.residuals.map((e, i) => ({
    x: data.fitted[i],
    y: e,
    actual: data.actual[i],
    fitted: data.fitted[i],
    outside: residBand.outside[i],
  }));

  const showFit = view === 'all' || view === 'fit';
  const showResid = view === 'all' || view === 'resid';
  const showDist = view === 'all' || view === 'dist';

  const w = 640;
  const pad = { top: 18, right: 24, bottom: 38, left: 78 };
  const pw = w - pad.left - pad.right;

  // Panel 1: Fit + 95% IC band
  const fitH = view === 'fit' ? 275 : 225;
  const fitPh = fitH - pad.top - pad.bottom;
  const fitXs = fitPoints.map((p) => p.x);
  const fitYs = fitPoints.map((p) => p.y);
  let fXMin = Math.min(...fitXs, ...fitBand.curve.map((c) => c.x));
  let fXMax = Math.max(...fitXs, ...fitBand.curve.map((c) => c.x));
  let fYMin = Math.min(...fitYs, ...fitBand.curve.map((c) => c.low));
  let fYMax = Math.max(...fitYs, ...fitBand.curve.map((c) => c.high));
  if (!isSimple) {
    const sharedMin = Math.min(fXMin, fYMin);
    const sharedMax = Math.max(fXMax, fYMax);
    fXMin = sharedMin;
    fXMax = sharedMax;
    fYMin = sharedMin;
    fYMax = sharedMax;
  }
  const fXPad = (fXMax - fXMin || 1) * 0.05;
  const fYPad = (fYMax - fYMin || 1) * 0.08;
  const fDomX0 = fXMin - fXPad;
  const fDomX1 = fXMax + fXPad;
  const fDomY0 = fYMin - fYPad;
  const fDomY1 = fYMax + fYPad;
  const fsx = (x: number) => pad.left + ((x - fDomX0) / (fDomX1 - fDomX0 || 1)) * pw;
  const fsy = (y: number) => pad.top + fitPh - ((y - fDomY0) / (fDomY1 - fDomY0 || 1)) * fitPh;

  const bandPolygonPoints =
    fitBand.curve.length >= 2
      ? [
          ...fitBand.curve.map((c) => `${fsx(c.x).toFixed(1)},${fsy(c.high).toFixed(1)}`),
          ...[...fitBand.curve].reverse().map((c) => `${fsx(c.x).toFixed(1)},${fsy(c.low).toFixed(1)}`),
        ].join(' ')
      : '';
  const bandUpperPath =
    fitBand.curve.length >= 2
      ? fitBand.curve.map((c, i) => `${i === 0 ? 'M' : 'L'}${fsx(c.x).toFixed(1)},${fsy(c.high).toFixed(1)}`).join(' ')
      : '';
  const bandLowerPath =
    fitBand.curve.length >= 2
      ? fitBand.curve.map((c, i) => `${i === 0 ? 'M' : 'L'}${fsx(c.x).toFixed(1)},${fsy(c.low).toFixed(1)}`).join(' ')
      : '';
  const fitLinePath =
    fitBand.curve.length >= 2
      ? fitBand.curve.map((c, i) => `${i === 0 ? 'M' : 'L'}${fsx(c.x).toFixed(1)},${fsy(c.yHat).toFixed(1)}`).join(' ')
      : '';

  // Panel 2: Residuals vs fitted + +/-t*s (95%) band
  const resH = view === 'resid' ? 275 : 205;
  const resPh = resH - pad.top - pad.bottom;
  const rXMin = Math.min(...residPoints.map((p) => p.x));
  const rXMax = Math.max(...residPoints.map((p) => p.x));
  const rYMin = Math.min(...residPoints.map((p) => p.y), -residBand.halfWidth, 0);
  const rYMax = Math.max(...residPoints.map((p) => p.y), residBand.halfWidth, 0);
  const rXPad = (rXMax - rXMin || 1) * 0.06;
  const rYPad = (rYMax - rYMin || 1) * 0.1;
  const rDomX0 = rXMin - rXPad;
  const rDomX1 = rXMax + rXPad;
  const rDomY0 = rYMin - rYPad;
  const rDomY1 = rYMax + rYPad;
  const rsx = (x: number) => pad.left + ((x - rDomX0) / (rDomX1 - rDomX0 || 1)) * pw;
  const rsy = (y: number) => pad.top + resPh - ((y - rDomY0) / (rDomY1 - rDomY0 || 1)) * resPh;

  // Panel 3: Residual distribution histogram + Normal(0, sd^2) curve
  const distH = view === 'dist' ? 275 : 195;
  const distPh = distH - pad.top - pad.bottom;
  const dSpan = dist.maxX - dist.minX || 1;
  const dsx = (x: number) => pad.left + ((x - dist.minX) / dSpan) * pw;
  const dYMax = dist.maxCount * 1.12;
  const dsy = (y: number) => pad.top + distPh - (y / (dYMax || 1)) * distPh;
  const normalPath = dist.curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${dsx(p.x).toFixed(1)},${dsy(p.y).toFixed(1)}`)
    .join(' ');

  const hoveredFit = hoverFitIdx !== null ? fitPoints[hoverFitIdx] : null;
  const hoveredRes = hoverResIdx !== null ? residPoints[hoverResIdx] : null;
  const hoveredBin = hoverBinIdx !== null ? dist.bins[hoverBinIdx] : null;

  const tabs: { id: 'all' | 'fit' | 'resid' | 'dist'; label: string }[] = [
    { id: 'all', label: 'Todo' },
    { id: 'fit', label: isSimple ? 'Recta IC 95%' : 'Ajuste IC 95%' },
    { id: 'resid', label: 'Residuos vs ŷ' },
    { id: 'dist', label: 'Distribución' },
  ];

  return (
    <div className="space-y-3 pt-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium text-[#e4edf5]">Gráficos OLS y residuos</span>
        <div className="inline-flex rounded-md border border-[#2b3f57] bg-[#0d1520] overflow-hidden text-[11px]">
          {tabs.map((t, i) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setView(t.id)}
              className={`px-2 py-1 transition-colors ${i > 0 ? 'border-l border-[#2b3f57]' : ''} ${
                view === t.id ? 'bg-[#1c3a32] text-[#6cc9ac] font-medium' : 'text-[#8fa8c1] hover:text-[#e4edf5]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {showFit && (
        <div className="space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#98b0c7]">
            <span className="text-[#e4edf5] font-medium">
              {isSimple ? `Recta OLS y banda IC 95% (${data.yCol} vs ${data.xCols[0]})` : `Observados vs. ajustados con IC 95% (${data.yCol})`}
            </span>
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#6cc9ac]/25 border border-[#6cc9ac]/60 inline-block" />
                IC 95% (E[y|x])
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-3 h-0.5 bg-[#facc15] inline-block" />
                {isSimple ? 'Ajuste ŷ' : 'Línea y = ŷ'}
              </span>
            </div>
          </div>
          <div className="relative w-full overflow-hidden rounded-lg bg-[#0d1520] border border-[#243549]">
            <svg viewBox={`0 0 ${w} ${fitH}`} className="w-full h-auto block" role="img" aria-label="Recta OLS con banda IC 95%">
              {ticks(fDomY0, fDomY1, 5).map((t, i) => (
                <g key={`fy-${i}`}>
                  <line x1={pad.left} x2={w - pad.right} y1={fsy(t)} y2={fsy(t)} stroke="#1e2d42" strokeDasharray="3 3" />
                  <text x={pad.left - 8} y={fsy(t) + 3.5} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                    {niceFmt(t)}
                  </text>
                </g>
              ))}
              {ticks(fDomX0, fDomX1, 5).map((t, i) => (
                <g key={`fx-${i}`}>
                  <line x1={fsx(t)} x2={fsx(t)} y1={pad.top} y2={fitH - pad.bottom} stroke="#1a2738" />
                  <text x={fsx(t)} y={fitH - pad.bottom + 15} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                    {niceFmt(t)}
                  </text>
                </g>
              ))}

              {bandPolygonPoints && (
                <>
                  <polygon points={bandPolygonPoints} fill="#6cc9ac" fillOpacity="0.16" />
                  <path d={bandUpperPath} fill="none" stroke="#6cc9ac" strokeOpacity="0.55" strokeWidth="1.1" strokeDasharray="4 3" />
                  <path d={bandLowerPath} fill="none" stroke="#6cc9ac" strokeOpacity="0.55" strokeWidth="1.1" strokeDasharray="4 3" />
                </>
              )}

              {fitLinePath && (
                <path
                  d={fitLinePath}
                  fill="none"
                  stroke="#facc15"
                  strokeWidth={isSimple ? '2.2' : '1.9'}
                  strokeDasharray={isSimple ? undefined : '6 4'}
                  strokeLinecap="round"
                />
              )}

              {fitPoints.map((p, i) => (
                <circle
                  key={i}
                  cx={fsx(p.x)}
                  cy={fsy(p.y)}
                  r={hoverFitIdx === i ? 5.2 : 3.2}
                  fill={hoverFitIdx === i ? '#facc15' : '#6cc9ac'}
                  fillOpacity={hoverFitIdx === i ? 1 : 0.85}
                  stroke="#0d141e"
                  strokeWidth="0.7"
                  onMouseEnter={() => setHoverFitIdx(i)}
                  onMouseLeave={() => setHoverFitIdx(null)}
                  className="cursor-crosshair"
                />
              ))}

              <text x={pad.left + pw / 2} y={fitH - 7} textAnchor="middle" fill="#98b0c7" fontSize="10.5">
                {isSimple ? data.xCols[0] : `${data.yCol} ajustado (ŷ)`}
              </text>
              <text
                x={15}
                y={pad.top + fitPh / 2}
                textAnchor="middle"
                fill="#98b0c7"
                fontSize="10.5"
                transform={`rotate(-90 15 ${pad.top + fitPh / 2})`}
              >
                {`${data.yCol} observado`}
              </text>
            </svg>
            {hoveredFit && (
              <div className="absolute top-2 right-2.5 rounded-md border border-[#2b3f57] bg-[#101824]/95 px-2.5 py-1.5 text-[11px] font-mono text-[#e4edf5] pointer-events-none tabular-nums">
                <div>y = {niceFmt(hoveredFit.actual)} · ŷ = {niceFmt(hoveredFit.fitted)}</div>
                <div className="text-[#6cc9ac]">IC 95%: [{niceFmt(hoveredFit.ciLow)}, {niceFmt(hoveredFit.ciHigh)}]</div>
                <div className="text-[#98b0c7]">e = {niceFmt(hoveredFit.resid)}</div>
              </div>
            )}
          </div>
        </div>
      )}

      {showResid && (
        <div className="space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#98b0c7]">
            <span className="text-[#e4edf5] font-medium">Residuos vs. ajustados (ŷ)</span>
            <span className="font-mono tabular-nums">
              Banda ±t·s: ±{niceFmt(residBand.halfWidth)} · {residBand.insidePct.toFixed(1)}% dentro
            </span>
          </div>
          <div className="relative w-full overflow-hidden rounded-lg bg-[#0d1520] border border-[#243549]">
            <svg viewBox={`0 0 ${w} ${resH}`} className="w-full h-auto block" role="img" aria-label="Residuos vs valores ajustados con banda 95%">
              {ticks(rDomY0, rDomY1, 5).map((t, i) => (
                <g key={`ry-${i}`}>
                  <line x1={pad.left} x2={w - pad.right} y1={rsy(t)} y2={rsy(t)} stroke="#1e2d42" strokeDasharray="3 3" />
                  <text x={pad.left - 8} y={rsy(t) + 3.5} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                    {niceFmt(t)}
                  </text>
                </g>
              ))}
              {ticks(rDomX0, rDomX1, 5).map((t, i) => (
                <g key={`rx-${i}`}>
                  <line x1={rsx(t)} x2={rsx(t)} y1={pad.top} y2={resH - pad.bottom} stroke="#1a2738" />
                  <text x={rsx(t)} y={resH - pad.bottom + 15} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                    {niceFmt(t)}
                  </text>
                </g>
              ))}

              {/* Shaded +/- t*s 95% band around e = 0 */}
              {residBand.halfWidth > 0 && (
                <>
                  <rect
                    x={pad.left}
                    y={rsy(residBand.halfWidth)}
                    width={pw}
                    height={Math.max(0, rsy(-residBand.halfWidth) - rsy(residBand.halfWidth))}
                    fill="#facc15"
                    fillOpacity="0.08"
                  />
                  <line
                    x1={pad.left}
                    x2={w - pad.right}
                    y1={rsy(residBand.halfWidth)}
                    y2={rsy(residBand.halfWidth)}
                    stroke="#facc15"
                    strokeOpacity="0.45"
                    strokeWidth="1"
                    strokeDasharray="4 4"
                  />
                  <line
                    x1={pad.left}
                    x2={w - pad.right}
                    y1={rsy(-residBand.halfWidth)}
                    y2={rsy(-residBand.halfWidth)}
                    stroke="#facc15"
                    strokeOpacity="0.45"
                    strokeWidth="1"
                    strokeDasharray="4 4"
                  />
                </>
              )}

              {/* Zero reference line */}
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={rsy(0)}
                y2={rsy(0)}
                stroke="#facc15"
                strokeWidth="1.6"
                strokeDasharray="5 4"
              />

              {residPoints.map((p, i) => (
                <circle
                  key={i}
                  cx={rsx(p.x)}
                  cy={rsy(p.y)}
                  r={hoverResIdx === i ? 5.2 : p.outside ? 3.9 : 3.1}
                  fill={hoverResIdx === i ? '#facc15' : p.outside ? '#f87171' : '#6cc9ac'}
                  fillOpacity={hoverResIdx === i ? 1 : 0.88}
                  stroke="#0d141e"
                  strokeWidth="0.7"
                  onMouseEnter={() => setHoverResIdx(i)}
                  onMouseLeave={() => setHoverResIdx(null)}
                  className="cursor-crosshair"
                />
              ))}

              <text x={pad.left + pw / 2} y={resH - 7} textAnchor="middle" fill="#98b0c7" fontSize="10.5">
                {`${data.yCol} ajustado (ŷ)`}
              </text>
              <text
                x={15}
                y={pad.top + resPh / 2}
                textAnchor="middle"
                fill="#98b0c7"
                fontSize="10.5"
                transform={`rotate(-90 15 ${pad.top + resPh / 2})`}
              >
                Residuo (e = y − ŷ)
              </text>
            </svg>
            {hoveredRes && (
              <div className="absolute top-2 right-2.5 rounded-md border border-[#2b3f57] bg-[#101824]/95 px-2.5 py-1.5 text-[11px] font-mono text-[#e4edf5] pointer-events-none tabular-nums">
                <div>ŷ = {niceFmt(hoveredRes.fitted)} · y = {niceFmt(hoveredRes.actual)}</div>
                <div className={hoveredRes.outside ? 'text-[#f87171]' : 'text-[#6cc9ac]'}>
                  e = {niceFmt(hoveredRes.y)}{hoveredRes.outside ? ' (fuera ±95%)' : ''}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {showDist && (
        <div className="space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#98b0c7]">
            <span className="text-[#e4edf5] font-medium">Distribución de residuos</span>
            <span className="font-mono tabular-nums">
              Media {niceFmt(dist.mean)} · s {niceFmt(dist.sd)}
              {dist.skewness !== null ? ` · Asim. ${dist.skewness.toFixed(2)}` : ''}
              {dist.excessKurtosis !== null ? ` · Curt. ${dist.excessKurtosis.toFixed(2)}` : ''}
            </span>
          </div>
          <div className="relative w-full overflow-hidden rounded-lg bg-[#0d1520] border border-[#243549]">
            <svg viewBox={`0 0 ${w} ${distH}`} className="w-full h-auto block" role="img" aria-label="Histograma de residuos con curva normal">
              {ticks(0, dYMax, 5).map((t, i) => (
                <g key={`dy-${i}`}>
                  <line x1={pad.left} x2={w - pad.right} y1={dsy(t)} y2={dsy(t)} stroke="#1e2d42" strokeDasharray="3 3" />
                  <text x={pad.left - 8} y={dsy(t) + 3.5} textAnchor="end" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                    {t.toFixed(t >= 10 ? 0 : 1)}
                  </text>
                </g>
              ))}
              {ticks(dist.minX, dist.maxX, 5).map((t, i) => (
                <g key={`dx-${i}`}>
                  <text x={dsx(t)} y={distH - pad.bottom + 15} textAnchor="middle" fill="#89a3bc" fontSize="10" className="font-mono tabular-nums">
                    {niceFmt(t)}
                  </text>
                </g>
              ))}

              {/* Histogram bars */}
              {dist.bins.map((b, i) => {
                const bx = dsx(b.x0) + 1;
                const bw = Math.max(2, dsx(b.x1) - dsx(b.x0) - 2);
                const by = dsy(b.count);
                const bh = Math.max(0, pad.top + distPh - by);
                const isHover = hoverBinIdx === i;
                return (
                  <rect
                    key={i}
                    x={bx}
                    y={by}
                    width={bw}
                    height={bh}
                    fill={isHover ? '#6cc9ac' : '#6cc9ac'}
                    fillOpacity={isHover ? 0.78 : 0.45}
                    stroke="#6cc9ac"
                    strokeOpacity={isHover ? 1 : 0.7}
                    strokeWidth="0.8"
                    onMouseEnter={() => setHoverBinIdx(i)}
                    onMouseLeave={() => setHoverBinIdx(null)}
                    className="cursor-crosshair"
                  />
                );
              })}

              {/* Zero vertical reference */}
              <line
                x1={dsx(0)}
                x2={dsx(0)}
                y1={pad.top}
                y2={pad.top + distPh}
                stroke="#98b0c7"
                strokeOpacity="0.45"
                strokeDasharray="3 3"
              />

              {/* Normal density curve overlay N(0, sd^2) */}
              {normalPath && (
                <path d={normalPath} fill="none" stroke="#facc15" strokeWidth="2" strokeLinecap="round" />
              )}

              <text x={pad.left + pw / 2} y={distH - 7} textAnchor="middle" fill="#98b0c7" fontSize="10.5">
                Residuos (e) · línea amarilla: N(0, s²)
              </text>
              <text
                x={15}
                y={pad.top + distPh / 2}
                textAnchor="middle"
                fill="#98b0c7"
                fontSize="10.5"
                transform={`rotate(-90 15 ${pad.top + distPh / 2})`}
              >
                Frecuencia
              </text>
            </svg>
            {hoveredBin && (
              <div className="absolute top-2 right-2.5 rounded-md border border-[#2b3f57] bg-[#101824]/95 px-2.5 py-1.5 text-[11px] font-mono text-[#e4edf5] pointer-events-none tabular-nums">
                <div>[{niceFmt(hoveredBin.x0)}, {niceFmt(hoveredBin.x1)}]</div>
                <div className="text-[#6cc9ac]">Frecuencia: {hoveredBin.count}</div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

