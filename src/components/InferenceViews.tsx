import { useState } from 'react';
import { AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import { PredictResult, WaldTestResult } from '../engine/types';

function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a > 0 && a < 0.0005) return v.toExponential(2);
  if (a >= 1e6) return v.toExponential(3);
  if (a >= 10000) return v.toLocaleString('en-US', { maximumFractionDigits: 1 });
  return Number(v.toFixed(digits)).toString();
}

function fmtP(p: number): string {
  if (!Number.isFinite(p)) return '—';
  return p < 0.0001 ? '< 0.0001' : p.toFixed(4);
}

export function WaldTestView({
  data,
  compact = false,
}: {
  data: WaldTestResult;
  compact?: boolean;
}) {
  const pct = Math.round(data.alpha * 100);
  const reject = data.rejectF;

  return (
    <div className="space-y-4">
      {/* Encabezado y veredicto */}
      <div className="rounded-lg border border-[#243549] bg-[#0e1622] p-3.5 space-y-2 print:bg-[#f8fafc] print:border-[#cbd5e1]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="font-mono text-xs text-[#7db8ff] print:text-[#1d4ed8]">
            Wald Test · H₀: R·β = q &nbsp;({data.m} {data.m === 1 ? 'restricción' : 'restricciones'})
          </div>
          <span
            className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${
              reject
                ? 'bg-[#362c14] text-[#facc15] border-[#78611e] print:bg-[#fef9c3] print:text-[#854d0e]'
                : 'bg-[#12332c] text-[#6cc9ac] border-[#266152] print:bg-[#e6f5f0] print:text-[#0f766e]'
            }`}
          >
            {reject ? <AlertTriangle className="w-3 h-3" /> : <CheckCircle2 className="w-3 h-3" />}
            {reject ? `Se rechaza H₀ (${pct}%)` : `No se rechaza H₀ (${pct}%)`}
          </span>
        </div>
        <div className="text-xs text-[#e4edf5] font-mono break-words print:text-[#0f172a]">
          {data.restrictionsRaw.join('   ;   ')}
        </div>
        {data.isJointDefault && (
          <div className="text-[11px] text-[#8fa8c1]">
            Sin restricciones manuales: se evalúa automáticamente la significancia global conjunta de todas las pendientes.
          </div>
        )}
      </div>

      {/* Tarjetas de estadísticos W (χ²) y F */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div className="rounded-lg border border-[#243549] bg-[#101a28] p-3.5 space-y-1.5 font-mono tabular-nums print:bg-white print:border-[#cbd5e1]">
          <div className="text-[11px] font-sans text-[#8fa8c1]">
            Estadístico de Wald asintótico (χ² con gl = {data.m})
          </div>
          <div className="text-lg font-semibold text-[#facc15] print:text-[#854d0e]">
            W = {fmt(data.waldChi2, 4)}
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-[11px] text-[#cbd5e1] print:text-[#334155]">
            <span>χ² crítico ({pct}%): {fmt(data.chi2Crit, 4)}</span>
            <span className={data.rejectChi2 ? 'text-[#facc15]' : 'text-[#6cc9ac]'}>
              p-valor = {fmtP(data.chi2PValue)}
            </span>
          </div>
          <div className="text-[10px] font-sans text-[#7fa0be]">
            W = (Rβ̂ − q)′ [R·Var(β̂)·R′]⁻¹ (Rβ̂ − q)
          </div>
        </div>

        <div className="rounded-lg border border-[#243549] bg-[#101a28] p-3.5 space-y-1.5 font-mono tabular-nums print:bg-white print:border-[#cbd5e1]">
          <div className="text-[11px] font-sans text-[#8fa8c1]">
            Versión F en muestra finita F({data.m}, {data.dfResid})
          </div>
          <div className="text-lg font-semibold text-[#6cc9ac] print:text-[#0f766e]">
            F = {fmt(data.fStat, 4)}
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-[11px] text-[#cbd5e1] print:text-[#334155]">
            <span>F crítico ({pct}%): {fmt(data.fCrit, 4)}</span>
            <span className={data.rejectF ? 'text-[#facc15]' : 'text-[#6cc9ac]'}>
              p-valor = {fmtP(data.fPValue)}
            </span>
          </div>
          <div className="text-[10px] font-sans text-[#7fa0be]">
            F = W / m · Covarianza: {data.covariance}
          </div>
        </div>
      </div>

      {/* Interpretación en lenguaje claro */}
      <div className="rounded-md border border-[#243549] bg-[#111c2b] px-3.5 py-2.5 text-xs text-[#d5e4f3] leading-relaxed print:bg-[#f8fafc] print:text-[#1e293b] print:border-[#cbd5e1]">
        <strong className="text-[#e4edf5] print:text-[#0f172a]">Interpretación:</strong> {data.interpretation}
      </div>

      {/* Matrices R, q y discrepancia Rβ̂ − q */}
      {!compact && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-3">
          <div className="xl:col-span-2 rounded-lg border border-[#243549] bg-[#0e1622] p-3 space-y-2 overflow-x-auto print:bg-white print:border-[#cbd5e1]">
            <div className="flex items-baseline justify-between gap-2">
              <span className="font-mono text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">Matriz R</span>
              <span className="font-mono text-[10px] text-[#7fa0be]">{data.m}×{data.k}</span>
            </div>
            <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
              <thead>
                <tr className="border-b border-[#1f3145] text-[#8fa8c1]">
                  <th className="py-1 pr-2 text-left font-normal">#</th>
                  {data.termNames.map((t) => (
                    <th key={t} className="py-1 px-1.5 text-right font-medium whitespace-nowrap">
                      {t === 'Intercepto' ? '1' : t}
                    </th>
                  ))}
                  <th className="py-1 pl-2 text-right font-semibold text-[#facc15] border-l border-[#1f3145]">q</th>
                </tr>
              </thead>
              <tbody>
                {data.R.map((row, i) => (
                  <tr key={i} className="border-b border-[#182536] last:border-b-0">
                    <td className="py-1 pr-2 text-[#6e88a1]">r{i + 1}</td>
                    {row.map((val, j) => (
                      <td key={j} className="py-1 px-1.5 text-right text-[#d5e4f3] print:text-[#0f172a]">
                        {fmt(val, 3)}
                      </td>
                    ))}
                    <td className="py-1 pl-2 text-right text-[#facc15] border-l border-[#1f3145] print:text-[#854d0e]">
                      {fmt(data.q[i], 3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-lg border border-[#243549] bg-[#0e1622] p-3 space-y-2 overflow-x-auto print:bg-white print:border-[#cbd5e1]">
            <div className="flex items-baseline justify-between gap-2">
              <span className="font-mono text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">Rβ̂ − q</span>
              <span className="font-mono text-[10px] text-[#7fa0be]">{data.m}×1</span>
            </div>
            <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
              <tbody>
                {data.rbMinusQ.map((val, i) => (
                  <tr key={i} className="border-b border-[#182536] last:border-b-0">
                    <td className="py-1 pr-2 text-[#8fa8c1] truncate max-w-[140px]" title={data.restrictionsRaw[i]}>
                      {data.restrictionsRaw[i]}
                    </td>
                    <td className="py-1 pl-2 text-right text-[#6cc9ac] font-semibold whitespace-nowrap print:text-[#0f766e]">
                      {fmt(val, 4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

function chartTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return [min || 0];
  const step = (max - min) / (count - 1);
  return Array.from({ length: count }, (_, i) => min + i * step);
}

function niceTick(n: number): string {
  if (!Number.isFinite(n)) return '—';
  const clean = Math.abs(n) < 1e-9 ? 0 : n;
  const a = Math.abs(clean);
  if (a >= 1000) return clean.toFixed(0);
  if (a >= 100) return clean.toFixed(1);
  if (a >= 1) return clean.toFixed(2);
  return clean.toFixed(3);
}

function tPdf(t: number, df: number): number {
  const safeDf = Math.max(1, df);
  return Math.pow(1 + (t * t) / safeDf, -(safeDf + 1) / 2);
}

export function PredictionChart({ data }: { data: PredictResult }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const pct = Math.round(data.level * 100);
  const pts = data.samplePoints ?? [];

  // ---- Panel 1: Observados Y vs Ajustados Ŷ con bandas IC/IP y escenario ŷ₀ ----
  const w1 = 640;
  const h1 = 270;
  const pad1 = { top: 24, right: 24, bottom: 40, left: 58 };
  const pw1 = w1 - pad1.left - pad1.right;
  const ph1 = h1 - pad1.top - pad1.bottom;

  const xAll = [...pts.map((p) => p.fitted), data.yHat];
  const yAll = [
    ...pts.flatMap((p) => [p.actual, p.piLow, p.piHigh]),
    data.piLow,
    data.piHigh,
  ];
  const rawX0 = Math.min(...xAll);
  const rawX1 = Math.max(...xAll);
  const rawY0 = Math.min(...yAll);
  const rawY1 = Math.max(...yAll);
  const xPad = (rawX1 - rawX0 || 1) * 0.08;
  const yPad = (rawY1 - rawY0 || 1) * 0.09;
  const domX0 = rawX0 - xPad;
  const domX1 = rawX1 + xPad;
  const domY0 = rawY0 - yPad;
  const domY1 = rawY1 + yPad;

  const sx1 = (x: number) => pad1.left + ((x - domX0) / (domX1 - domX0)) * pw1;
  const sy1 = (y: number) => pad1.top + ph1 - ((y - domY0) / (domY1 - domY0)) * ph1;

  // Downsample band polygon smoothly if sample > 160 points
  const bandPts =
    pts.length > 160
      ? pts.filter((_, i) => i === 0 || i === pts.length - 1 || i % Math.ceil(pts.length / 120) === 0)
      : pts;

  const makeAreaPath = (upper: (p: (typeof pts)[number]) => number, lower: (p: (typeof pts)[number]) => number) => {
    if (bandPts.length < 2) return '';
    const top = bandPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx1(p.fitted).toFixed(1)},${sy1(upper(p)).toFixed(1)}`).join(' ');
    const bot = [...bandPts]
      .reverse()
      .map((p) => `L${sx1(p.fitted).toFixed(1)},${sy1(lower(p)).toFixed(1)}`)
      .join(' ');
    return `${top} ${bot} Z`;
  };

  const piArea = makeAreaPath((p) => p.piHigh, (p) => p.piLow);
  const ciArea = makeAreaPath((p) => p.ciHigh, (p) => p.ciLow);
  const lineStart = Math.max(domX0, domY0);
  const lineEnd = Math.min(domX1, domY1);
  const hovered = hoverIdx !== null && pts[hoverIdx] ? pts[hoverIdx] : null;

  // ---- Panel 2: Distribución predictiva centrada en ŷ₀ (Media E[Y|x₀] vs Individual Y₀) ----
  const w2 = 640;
  const h2 = 175;
  const pad2 = { top: 20, right: 24, bottom: 36, left: 48 };
  const pw2 = w2 - pad2.left - pad2.right;
  const ph2 = h2 - pad2.top - pad2.bottom;

  const scalePred = Math.max(1e-6, data.sePred);
  const scaleMean = Math.max(scalePred * 0.14, data.seMean); // floor keeps narrow bell visible
  const xHalf = Math.max(scalePred * 3.4, (data.piHigh - data.piLow) * 0.65, 1e-3);
  const dX0 = data.yHat - xHalf;
  const dX1 = data.yHat + xHalf;
  const sx2 = (x: number) => pad2.left + ((x - dX0) / (dX1 - dX0)) * pw2;

  const steps = 120;
  const grid = Array.from({ length: steps + 1 }, (_, i) => dX0 + (i / steps) * (dX1 - dX0));
  const predVals = grid.map((x) => tPdf((x - data.yHat) / scalePred, data.dfResid));
  const meanVals = grid.map((x) => tPdf((x - data.yHat) / scaleMean, data.dfResid));
  const sy2 = (val: number) => pad2.top + ph2 - val * (ph2 * 0.9);

  const curvePath = (vals: number[]) =>
    vals.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx2(grid[i]).toFixed(1)},${sy2(v).toFixed(1)}`).join(' ');

  const shadedPath = (vals: number[], lo: number, hi: number) => {
    const inside: { x: number; v: number }[] = [];
    for (let i = 0; i <= steps; i++) {
      if (grid[i] >= lo && grid[i] <= hi) inside.push({ x: grid[i], v: vals[i] });
    }
    if (inside.length < 2) return '';
    const base = sy2(0).toFixed(1);
    const body = inside.map((p) => `L${sx2(p.x).toFixed(1)},${sy2(p.v).toFixed(1)}`).join(' ');
    return `M${sx2(inside[0].x).toFixed(1)},${base} ${body} L${sx2(inside[inside.length - 1].x).toFixed(1)},${base} Z`;
  };

  const piShade = shadedPath(predVals, data.piLow, data.piHigh);
  const ciShade = shadedPath(meanVals, data.ciLow, data.ciHigh);

  return (
    <div className="space-y-3">
      {/* Panel 1 */}
      <div className="rounded-lg border border-[#243549] bg-[#0d1520] overflow-hidden print:bg-white print:border-[#cbd5e1]">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-[#1c2b3d] text-xs print:border-[#cbd5e1]">
          <span className="font-semibold text-[#e4edf5] print:text-[#0f172a]">
            Pronóstico ŷ₀ sobre la muestra ajustada ({data.yCol} vs Ŷ)
          </span>
          <div className="flex flex-wrap items-center gap-3 text-[10px] text-[#98b0c7] print:text-[#475569]">
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full bg-[#6cc9ac] inline-block" />
              Muestra
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-3 h-0.5 bg-[#facc15] inline-block" />
              Y = Ŷ
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-3 h-2 rounded-sm bg-[#6cc9ac]/35 border border-[#6cc9ac]/60 inline-block" />
              IC {pct}%
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-3 h-2 rounded-sm bg-[#facc15]/20 border border-[#facc15]/50 inline-block" />
              IP {pct}%
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rotate-45 bg-[#ffffff] border border-[#facc15] inline-block" />
              ŷ₀
            </span>
          </div>
        </div>
        <div className="relative">
          <svg
            viewBox={`0 0 ${w1} ${h1}`}
            className="w-full h-auto block"
            role="img"
            aria-label={`Gráfico de predicción ${data.yCol} frente a valores ajustados`}
          >
            {chartTicks(domY0, domY1, 5).map((t, i) => (
              <g key={`gy-${i}`}>
                <line x1={pad1.left} x2={w1 - pad1.right} y1={sy1(t)} y2={sy1(t)} stroke="#1e2d42" strokeDasharray="3 3" />
                <text x={pad1.left - 8} y={sy1(t) + 3.5} textAnchor="end" fill="#89a3bc" fontSize="9.5" className="font-mono tabular-nums">
                  {niceTick(t)}
                </text>
              </g>
            ))}
            {chartTicks(domX0, domX1, 5).map((t, i) => (
              <g key={`gx-${i}`}>
                <line x1={sx1(t)} x2={sx1(t)} y1={pad1.top} y2={h1 - pad1.bottom} stroke="#1a2738" />
                <text x={sx1(t)} y={h1 - pad1.bottom + 15} textAnchor="middle" fill="#89a3bc" fontSize="9.5" className="font-mono tabular-nums">
                  {niceTick(t)}
                </text>
              </g>
            ))}

            {/* Bandas IP (exterior) e IC (interior) */}
            {piArea && <path d={piArea} fill="#facc15" fillOpacity="0.12" stroke="#facc15" strokeOpacity="0.3" strokeWidth="0.7" strokeDasharray="3 3" />}
            {ciArea && <path d={ciArea} fill="#6cc9ac" fillOpacity="0.22" stroke="#6cc9ac" strokeOpacity="0.45" strokeWidth="0.8" />}

            {/* Línea identidad Y = Ŷ */}
            {lineEnd > lineStart && (
              <line
                x1={sx1(lineStart)}
                y1={sy1(lineStart)}
                x2={sx1(lineEnd)}
                y2={sy1(lineEnd)}
                stroke="#facc15"
                strokeWidth="2"
                strokeLinecap="round"
              />
            )}

            {/* Observaciones de la muestra */}
            {pts.map((p, i) => (
              <circle
                key={i}
                cx={sx1(p.fitted)}
                cy={sy1(p.actual)}
                r={hoverIdx === i ? 5 : 3.2}
                fill={hoverIdx === i ? '#facc15' : '#6cc9ac'}
                fillOpacity={hoverIdx === i ? 1 : 0.78}
                stroke="#0d141e"
                strokeWidth="0.8"
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
                className="cursor-crosshair"
              />
            ))}

            {/* Escenario predicho x₀: bigote IP (ámbar), bigote IC (verde) y diamante ŷ₀ */}
            <g>
              <line
                x1={sx1(data.yHat)}
                x2={sx1(data.yHat)}
                y1={sy1(data.piLow)}
                y2={sy1(data.piHigh)}
                stroke="#facc15"
                strokeWidth="2.5"
                strokeLinecap="round"
              />
              <line x1={sx1(data.yHat) - 7} x2={sx1(data.yHat) + 7} y1={sy1(data.piLow)} y2={sy1(data.piLow)} stroke="#facc15" strokeWidth="2" />
              <line x1={sx1(data.yHat) - 7} x2={sx1(data.yHat) + 7} y1={sy1(data.piHigh)} y2={sy1(data.piHigh)} stroke="#facc15" strokeWidth="2" />

              <line
                x1={sx1(data.yHat)}
                x2={sx1(data.yHat)}
                y1={sy1(data.ciLow)}
                y2={sy1(data.ciHigh)}
                stroke="#34d399"
                strokeWidth="5"
                strokeLinecap="round"
              />

              <polygon
                points={`${sx1(data.yHat)},${sy1(data.yHat) - 7} ${sx1(data.yHat) + 7},${sy1(data.yHat)} ${sx1(data.yHat)},${sy1(data.yHat) + 7} ${sx1(data.yHat) - 7},${sy1(data.yHat)}`}
                fill="#ffffff"
                stroke="#0d141e"
                strokeWidth="1.5"
              />
              <text
                x={Math.min(w1 - pad1.right - 4, Math.max(pad1.left + 4, sx1(data.yHat) + 10))}
                y={Math.max(pad1.top + 11, sy1(data.yHat) - 8)}
                textAnchor={sx1(data.yHat) > w1 - 120 ? 'end' : 'start'}
                fill="#f8fafc"
                fontSize="10"
                fontWeight="700"
                className="font-mono tabular-nums print:fill-[#0f172a]"
              >
                ŷ₀={niceTick(data.yHat)}
              </text>
            </g>

            <text x={pad1.left + pw1 / 2} y={h1 - 8} textAnchor="middle" fill="#98b0c7" fontSize="10.5">
              Valor ajustado / predicho (Ŷ)
            </text>
            <text
              x={15}
              y={pad1.top + ph1 / 2}
              textAnchor="middle"
              fill="#98b0c7"
              fontSize="10.5"
              transform={`rotate(-90 15 ${pad1.top + ph1 / 2})`}
            >
              {data.yCol} (observado / IP)
            </text>
          </svg>
          {hovered && (
            <div className="pointer-events-none absolute top-2 right-3 rounded border border-[#354c66] bg-[#121c2a]/95 px-2.5 py-1.5 text-[10px] font-mono tabular-nums text-[#e4edf5] shadow-lg">
              Ŷ = {niceTick(hovered.fitted)} · Y = {niceTick(hovered.actual)} · e = {niceTick(hovered.actual - hovered.fitted)}
            </div>
          )}
        </div>
      </div>

      {/* Panel 2: Distribución predictiva t-Student en x₀ */}
      <div className="rounded-lg border border-[#243549] bg-[#0d1520] overflow-hidden print:bg-white print:border-[#cbd5e1]">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-[#1c2b3d] text-xs print:border-[#cbd5e1]">
          <span className="font-semibold text-[#e4edf5] print:text-[#0f172a]">
            Distribución predictiva t({data.dfResid}) en x₀
          </span>
          <span className="text-[10px] text-[#98b0c7] font-mono tabular-nums print:text-[#475569]">
            Media E[Y|x₀] (verde) vs Individual Y₀ (ámbar)
          </span>
        </div>
        <svg
          viewBox={`0 0 ${w2} ${h2}`}
          className="w-full h-auto block"
          role="img"
          aria-label="Distribución predictiva t-Student comparando intervalo de confianza e intervalo de predicción"
        >
          <line x1={pad2.left} x2={w2 - pad2.right} y1={sy2(0)} y2={sy2(0)} stroke="#334b66" strokeWidth="1" />

          {piShade && <path d={piShade} fill="#facc15" fillOpacity="0.18" />}
          {ciShade && <path d={ciShade} fill="#6cc9ac" fillOpacity="0.30" />}

          <path d={curvePath(predVals)} fill="none" stroke="#facc15" strokeWidth="2" />
          <path d={curvePath(meanVals)} fill="none" stroke="#6cc9ac" strokeWidth="2" />

          {/* Línea central ŷ₀ */}
          <line
            x1={sx2(data.yHat)}
            x2={sx2(data.yHat)}
            y1={pad2.top}
            y2={sy2(0)}
            stroke="#f8fafc"
            strokeDasharray="3 3"
            strokeWidth="1.2"
            className="print:stroke-[#0f172a]"
          />

          {/* Marcas clave en el eje X */}
          {[
            { x: data.piLow, label: `IP↓ ${niceTick(data.piLow)}`, color: '#facc15', printClass: 'print:fill-[#854d0e]', yOff: 15, anchor: 'middle' as const, dx: 0 },
            { x: data.ciLow, label: `IC↓ ${niceTick(data.ciLow)}`, color: '#6cc9ac', printClass: 'print:fill-[#0f766e]', yOff: 29, anchor: 'end' as const, dx: -3 },
            { x: data.yHat, label: `ŷ₀ ${niceTick(data.yHat)}`, color: '#f8fafc', printClass: 'print:fill-[#0f172a]', yOff: 15, anchor: 'middle' as const, dx: 0 },
            { x: data.ciHigh, label: `IC↑ ${niceTick(data.ciHigh)}`, color: '#6cc9ac', printClass: 'print:fill-[#0f766e]', yOff: 29, anchor: 'start' as const, dx: 3 },
            { x: data.piHigh, label: `IP↑ ${niceTick(data.piHigh)}`, color: '#facc15', printClass: 'print:fill-[#854d0e]', yOff: 15, anchor: 'middle' as const, dx: 0 },
          ].map((m, i) => (
            <g key={i}>
              <line x1={sx2(m.x)} x2={sx2(m.x)} y1={sy2(0)} y2={sy2(0) + 5} stroke={m.color} strokeWidth="1.2" />
              <text
                x={sx2(m.x) + m.dx}
                y={sy2(0) + m.yOff}
                textAnchor={m.anchor}
                fill={m.color}
                fontSize="9"
                className={`font-mono tabular-nums ${m.printClass}`}
              >
                {m.label}
              </text>
            </g>
          ))}
          <text
            x={14}
            y={pad2.top + ph2 / 2}
            textAnchor="middle"
            fill="#98b0c7"
            fontSize="9.5"
            transform={`rotate(-90 14 ${pad2.top + ph2 / 2})`}
          >
            Densidad rel.
          </text>
        </svg>
      </div>
    </div>
  );
}

export function PredictView({
  data,
  compact = false,
}: {
  data: PredictResult;
  compact?: boolean;
}) {
  const pct = Math.round(data.level * 100);

  return (
    <div className="space-y-4">
      {/* Resultado puntual principal */}
      <div className="rounded-lg border border-[#245a4c] bg-[#0f2421] p-3.5 space-y-2 print:bg-[#eef7f4] print:border-[#94d3bf]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="font-mono text-xs text-[#6cc9ac] print:text-[#0f766e]">
            Predicción puntual · ŷ₀ = x₀′ · β̂ &nbsp;({data.yCol})
          </div>
          <span
            className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${
              data.hasExtrapolation
                ? 'bg-[#362c14] text-[#facc15] border-[#78611e] print:bg-[#fef9c3] print:text-[#854d0e]'
                : 'bg-[#12332c] text-[#6cc9ac] border-[#266152] print:bg-[#e6f5f0] print:text-[#0f766e]'
            }`}
          >
            {data.hasExtrapolation ? <AlertTriangle className="w-3 h-3" /> : <Info className="w-3 h-3" />}
            {data.hasExtrapolation ? 'Posible extrapolación' : 'Dentro del rango (interpolación)'}
          </span>
        </div>
        <div className="text-2xl font-bold font-mono tabular-nums text-[#f1f5f9] print:text-[#0f172a]">
          ŷ₀ = {fmt(data.yHat, 4)}
        </div>
        <div className="font-mono text-[11px] text-[#b8e6d8] break-words print:text-[#334155]">
          {data.formulaEvaluated}
        </div>
      </div>

      {/* Intervalos IC (media esperada) vs IP (observación individual) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 font-mono tabular-nums">
        <div className="rounded-lg border border-[#243549] bg-[#101a28] p-3 space-y-1 print:bg-white print:border-[#cbd5e1]">
          <div className="text-[11px] font-sans text-[#8fa8c1]">
            IC {pct}% del valor medio esperado E[Y | x₀]
          </div>
          <div className="text-sm font-semibold text-[#6cc9ac] print:text-[#0f766e]">
            [{fmt(data.ciLow, 4)}, {fmt(data.ciHigh, 4)}]
          </div>
          <div className="text-[11px] text-[#98b0c7]">
            EE(ŷ₀) = √(x₀′Var(β̂)x₀) = {fmt(data.seMean, 4)}
          </div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#101a28] p-3 space-y-1 print:bg-white print:border-[#cbd5e1]">
          <div className="text-[11px] font-sans text-[#8fa8c1]">
            IP {pct}% de predicción individual (Y₀)
          </div>
          <div className="text-sm font-semibold text-[#facc15] print:text-[#854d0e]">
            [{fmt(data.piLow, 4)}, {fmt(data.piHigh, 4)}]
          </div>
          <div className="text-[11px] text-[#98b0c7]">
            EE(pred) = √(s² + x₀′Var(β̂)x₀) = {fmt(data.sePred, 4)}
          </div>
        </div>
      </div>

      {/* Gráfico de predicción: Y vs Ŷ con IC/IP y distribución predictiva t */}
      <PredictionChart data={data} />

      {/* Barra compacta resumen de métricas de incertidumbre */}
      <div className="flex flex-wrap gap-x-4 gap-y-1 rounded-md border border-[#1f3145] bg-[#0e1622] px-3 py-2 text-[10px] font-mono text-[#7fa0be] print:bg-[#f8fafc] print:border-[#cbd5e1] print:text-[#475569]">
        <span>t crítico ({pct}%, gl={data.dfResid}) = {fmt(data.tCrit, 4)}</span>
        <span>s² = {fmt(data.s2, 4)}</span>
        {data.leverage0 !== null && (
          <span>
            Apalancamiento h₀ = {fmt(data.leverage0, 4)}
            {data.maxSampleLeverage !== null ? ` (máx. muestra: ${fmt(data.maxSampleLeverage, 4)})` : ''}
          </span>
        )}
      </div>

      {/* Desglose del vector x₀ y contribución β̂ⱼ·x₀ⱼ */}
      <div className="overflow-x-auto rounded-lg border border-[#243549] bg-[#0e1622] print:bg-white print:border-[#cbd5e1]">
        <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
          <thead className="bg-[#121e2e] text-[#8fa8c1] border-b border-[#1f3145] print:bg-[#f1f5f9] print:text-[#334155]">
            <tr>
              <th className="py-1.5 px-2.5 text-left font-sans font-medium">Término</th>
              <th className="py-1.5 px-2 text-right font-sans font-medium">Valor x₀</th>
              <th className="py-1.5 px-2 text-right font-sans font-medium">Coef. β̂</th>
              <th className="py-1.5 px-2 text-right font-sans font-medium">Aporte β̂·x₀</th>
              {!compact && (
                <th className="py-1.5 px-2.5 text-right font-sans font-medium">Rango muestral [mín, máx]</th>
              )}
            </tr>
          </thead>
          <tbody className="divide-y divide-[#182536] print:divide-[#e2e8f0]">
            {data.breakdown.map((b) => (
              <tr key={b.term}>
                <td className="py-1.5 px-2.5 text-left text-[#e4edf5] font-medium print:text-[#0f172a]">
                  {b.term}
                  {b.isDefaultMean && (
                    <span className="ml-1.5 text-[9px] font-sans text-[#7fa0be]">(media)</span>
                  )}
                  {b.extrapolated && (
                    <span className="ml-1.5 text-[9px] font-sans text-[#facc15]">(fuera de rango)</span>
                  )}
                </td>
                <td className="py-1.5 px-2 text-right text-[#7db8ff] print:text-[#1d4ed8]">
                  {fmt(b.value, 4)}
                </td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">
                  {fmt(b.coef, 4)}
                </td>
                <td className="py-1.5 px-2 text-right text-[#6cc9ac] font-semibold print:text-[#0f766e]">
                  {fmt(b.contribution, 4)}
                </td>
                {!compact && (
                  <td className="py-1.5 px-2.5 text-right text-[#8fa8c1]">
                    {b.term === 'Intercepto'
                      ? 'constante = 1'
                      : b.sampleMin !== null && b.sampleMax !== null
                        ? `[${fmt(b.sampleMin, 2)}, ${fmt(b.sampleMax, 2)}]`
                        : '—'}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Interpretación */}
      <div className="rounded-md border border-[#243549] bg-[#111c2b] px-3.5 py-2.5 text-xs text-[#d5e4f3] leading-relaxed print:bg-[#f8fafc] print:text-[#1e293b] print:border-[#cbd5e1]">
        <strong className="text-[#e4edf5] print:text-[#0f172a]">Interpretación:</strong> {data.interpretation}
      </div>
    </div>
  );
}
