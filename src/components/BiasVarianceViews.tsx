import { useMemo, useState } from 'react';
import {
  BVArrayArtifact,
  BVEvalResult,
  BVHistoryPoint,
  BVModelArtifact,
  BVSeriesArtifact,
  BVSplitArtifact,
  BVVizResult,
  BVWindowSweepPoint,
  DiagnosisBadge,
} from '../engine/biasVariance';

function fmt(v: number | null | undefined, digits = 5): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (Math.abs(v) > 0 && Math.abs(v) < 0.0001) return v.toExponential(2);
  if (Math.abs(v) >= 1000) return v.toExponential(2);
  return v.toFixed(digits);
}

function Badge({ label }: { label: DiagnosisBadge }) {
  const cls =
    label === 'Subajuste (Alto Sesgo)'
      ? 'border-[#f59e0b]/60 bg-[#3a2a12] text-[#fbbf24]'
      : label === 'Sobreajuste (Alta Varianza)'
        ? 'border-[#f87171]/60 bg-[#3b1b1d] text-[#fca5a5]'
        : label === 'Solo muestra (sin VA/TE)'
          ? 'border-[#38bdf8]/50 bg-[#102536] text-[#7dd3fc]'
          : 'border-[#3b6f5e] bg-[#1a352c] text-[#6cc9ac]';
  return (
    <span className={`inline-block rounded border px-1.5 py-0.5 text-[10px] font-medium whitespace-nowrap ${cls}`}>
      {label}
    </span>
  );
}

function LossCurveChart({ models }: { models: BVModelArtifact[] }) {
  const withHist = models.filter((m) => m.history && m.history.length > 1);
  if (!withHist.length) return null;

  const W = 560;
  const H = 200;
  const pad = { top: 18, right: 16, bottom: 28, left: 52 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;

  let maxEp = 1;
  let maxLoss = 0;
  for (const m of withHist) {
    for (const h of m.history!) {
      if (h.epoch > maxEp) maxEp = h.epoch;
      if (Number.isFinite(h.loss) && h.loss > maxLoss) maxLoss = h.loss;
      if (h.valLoss !== null && Number.isFinite(h.valLoss) && h.valLoss > maxLoss) maxLoss = h.valLoss;
    }
  }
  maxLoss = maxLoss || 1;
  const sx = (e: number) => pad.left + (e / maxEp) * iw;
  const sy = (l: number) => pad.top + ih - (Math.min(l, maxLoss) / maxLoss) * ih;

  const buildPath = (pts: BVHistoryPoint[], pick: (p: BVHistoryPoint) => number | null) =>
    pts
      .map((pt, i) => {
        const val = pick(pt);
        if (val === null || !Number.isFinite(val)) return null;
        return `${i === 0 ? 'M' : 'L'}${sx(pt.epoch).toFixed(1)},${sy(val).toFixed(1)}`;
      })
      .filter(Boolean)
      .join(' ');

  return (
    <div className="space-y-2 rounded-lg border border-[#243549] bg-[#0f1722] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium text-[#e4edf5]">Curvas de aprendizaje · loss (sólida) vs val_loss (punteada)</span>
        <div className="flex flex-wrap gap-3 text-[11px] text-[#98b0c7]">
          {withHist.map((m) => (
            <span key={m.id} className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: m.color }} />
              {m.label} (mejor ép. {m.bestEpoch}/{m.epochsRun})
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        <line x1={pad.left} y1={pad.top + ih} x2={pad.left + iw} y2={pad.top + ih} stroke="#2b3f57" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + ih} stroke="#2b3f57" />
        {[0, 0.5, 1].map((t) => {
          const y = pad.top + ih - t * ih;
          const v = t * maxLoss;
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={pad.left + iw} y2={y} stroke="#1c2b3d" strokeDasharray="2 3" />
              <text x={pad.left - 6} y={y + 3} textAnchor="end" fill="#8fa8c1" fontSize="9" fontFamily="monospace">
                {fmt(v, 4)}
              </text>
            </g>
          );
        })}
        {[0, 0.5, 1].map((t) => (
          <text
            key={t}
            x={pad.left + t * iw}
            y={H - 8}
            textAnchor="middle"
            fill="#8fa8c1"
            fontSize="9"
            fontFamily="monospace"
          >
            {Math.round(t * maxEp)}
          </text>
        ))}
        {withHist.map((m) => (
          <g key={m.id}>
            <path d={buildPath(m.history!, (p) => p.loss)} fill="none" stroke={m.color} strokeWidth="1.75" />
            <path
              d={buildPath(m.history!, (p) => p.valLoss)}
              fill="none"
              stroke={m.color}
              strokeWidth="1.5"
              strokeDasharray="4 3"
              opacity={0.85}
            />
          </g>
        ))}
      </svg>
    </div>
  );
}

function WindowSweepChart({ sweep }: { sweep: BVWindowSweepPoint[] }) {
  if (!sweep.length) return null;
  const W = 560;
  const H = 200;
  const pad = { top: 18, right: 16, bottom: 28, left: 60 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;

  const minLog = Math.min(...sweep.map((p) => Math.log10(Math.max(1e-8, p.extrapMse))), -5);
  const maxLog = Math.max(...sweep.map((p) => Math.log10(Math.max(1e-8, p.extrapMse))), 0);
  const minW = sweep[0].windowN;
  const maxW = sweep[sweep.length - 1].windowN;
  const sx = (w: number) => pad.left + ((w - minW) / Math.max(1, maxW - minW)) * iw;
  const sy = (mse: number) => {
    const lv = Math.log10(Math.max(1e-8, mse));
    return pad.top + ih - ((lv - minLog) / Math.max(0.5, maxLog - minLog)) * ih;
  };

  const path = sweep
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.windowN).toFixed(1)},${sy(p.extrapMse).toFixed(1)}`)
    .join(' ');

  return (
    <div className="space-y-2 rounded-lg border border-[#243549] bg-[#0f1722] p-3">
      <div className="text-xs font-medium text-[#e4edf5]">
        Error de extrapolación MSE (escala log₁₀) según ventana inicial i → 181
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        <line x1={pad.left} y1={pad.top + ih} x2={pad.left + iw} y2={pad.top + ih} stroke="#2b3f57" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + ih} stroke="#2b3f57" />
        {[0, 0.5, 1].map((t) => {
          const lv = minLog + t * (maxLog - minLog);
          const y = pad.top + ih - t * ih;
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={pad.left + iw} y2={y} stroke="#1c2b3d" strokeDasharray="2 3" />
              <text x={pad.left - 6} y={y + 3} textAnchor="end" fill="#8fa8c1" fontSize="9" fontFamily="monospace">
                1e{lv.toFixed(1)}
              </text>
            </g>
          );
        })}
        <path d={path} fill="none" stroke="#f87171" strokeWidth="2" />
        {sweep.map((p) => (
          <g key={p.windowN}>
            <circle cx={sx(p.windowN)} cy={sy(p.extrapMse)} r={3.5} fill="#facc15" />
            <text
              x={sx(p.windowN)}
              y={H - 8}
              textAnchor="middle"
              fill="#8fa8c1"
              fontSize="9"
              fontFamily="monospace"
            >
              {p.windowN}
            </text>
          </g>
        ))}
      </svg>
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1 pr-2 text-left">Ventana i</th>
              <th className="py-1 px-2 text-right">MSE TR</th>
              <th className="py-1 px-2 text-right">MSE Extrap.</th>
              <th className="py-1 px-2 text-right">MSE Total (181)</th>
              <th className="py-1 pl-2 text-right">R² Total</th>
            </tr>
          </thead>
          <tbody>
            {sweep.map((p) => (
              <tr key={p.windowN} className="border-b border-[#1c2b3d]">
                <td className="py-1 pr-2 text-[#e4edf5]">{p.windowN}</td>
                <td className="py-1 px-2 text-right text-[#6cc9ac]">{fmt(p.trainMse, 5)}</td>
                <td className="py-1 px-2 text-right text-[#f87171]">{fmt(p.extrapMse, 5)}</td>
                <td className="py-1 px-2 text-right text-[#facc15]">{fmt(p.fullMse, 5)}</td>
                <td className="py-1 pl-2 text-right text-[#cbd5e1]">{fmt(p.r2All, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function BVSeriesView({ data, compact = false }: { data: BVSeriesArtifact; compact?: boolean }) {
  const preview = data.values.slice(0, compact ? 6 : 12);
  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center gap-2 text-[#98b0c7]">
        <span className="font-medium text-[#e4edf5]">{data.ticker}</span>
        <span>· {data.period} ({data.interval} → {data.resampleRule}/{data.agg})</span>
        <span className="font-mono text-[#6cc9ac]">shape {data.shape}</span>
        <span className={data.live ? 'text-[#6cc9ac]' : 'text-[#fbbf24]'}>
          {data.live ? 'Yahoo en vivo' : 'Respaldo determinista'}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs border-collapse font-mono tabular-nums">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-1.5 pr-3 text-left">Índice</th>
              <th className="py-1.5 px-2 text-left">Fecha</th>
              <th className="py-1.5 pl-2 text-right">Cierre (1D)</th>
            </tr>
          </thead>
          <tbody>
            {preview.map((val, idx) => (
              <tr key={idx} className="border-b border-[#1c2b3d]">
                <td className="py-1 pr-3 text-[#6e88a1]">{idx}</td>
                <td className="py-1 px-2 text-[#cbd5e1]">{data.dates[idx]}</td>
                <td className="py-1 pl-2 text-right text-[#e4edf5]">{fmt(val, 5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function BVArrayView({ data }: { data: BVArrayArtifact }) {
  return (
    <div className="space-y-3 text-xs">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 py-2.5 border-y border-[#243549] font-mono tabular-nums">
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">Dimensión</span>
          <span className="text-[#6cc9ac]">{data.shape}</span>
        </div>
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">Rejilla X</span>
          <span className="text-[#e4edf5]">[{data.rangeMin}, {data.rangeMax}]</span>
        </div>
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">Offset (mean)</span>
          <span className="text-[#facc15]">{fmt(data.meanOffset, 5)}</span>
        </div>
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">Centrado</span>
          <span className={data.centered ? 'text-[#6cc9ac]' : 'text-[#cbd5e1]'}>
            {data.centered ? (data.centeredOnTrOnly ? 'Solo TR (sin fuga)' : 'Global') : 'Delegado a Split'}
          </span>
        </div>
      </div>
    </div>
  );
}

export function BVSplitView({ data }: { data: BVSplitArtifact }) {
  const W = 520;
  const H = 160;
  const pad = { top: 14, right: 14, bottom: 24, left: 46 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;
  const minX = Math.min(...data.xAll);
  const maxX = Math.max(...data.xAll);
  const minY = Math.min(...data.yAll);
  const maxY = Math.max(...data.yAll);
  const sx = (x: number) => pad.left + ((x - minX) / Math.max(1e-9, maxX - minX)) * iw;
  const sy = (y: number) => pad.top + ih - ((y - minY) / Math.max(1e-9, maxY - minY)) * ih;

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center gap-3 text-[#98b0c7] font-mono tabular-nums">
        <span className="font-sans text-[#e4edf5] font-medium">Modo: {data.mode}</span>
        <span className="text-[#38bdf8]">TR={data.xTr.length}</span>
        <span className="text-[#facc15]">VA={data.xVa.length}</span>
        <span className="text-[#f472b6]">TE={data.xTe.length}</span>
        <span className="text-[#6cc9ac]">
          {data.zeroLeakageApplied ? `Cero fuga (mean_tr=${fmt(data.meanOffset, 4)})` : 'Sin centrado'}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto rounded border border-[#243549] bg-[#0f1722]">
        <line x1={pad.left} y1={sy(0)} x2={pad.left + iw} y2={sy(0)} stroke="#243549" strokeDasharray="3 3" />
        {data.xTr.map((x, i) => (
          <circle key={`tr-${i}`} cx={sx(x)} cy={sy(data.yTr[i])} r={2.8} fill="#38bdf8" opacity={0.9} />
        ))}
        {data.xVa.map((x, i) => (
          <circle key={`va-${i}`} cx={sx(x)} cy={sy(data.yVa[i])} r={2.8} fill="#facc15" opacity={0.9} />
        ))}
        {data.xTe.map((x, i) => (
          <circle key={`te-${i}`} cx={sx(x)} cy={sy(data.yTe[i])} r={2.8} fill="#f472b6" opacity={0.9} />
        ))}
      </svg>
    </div>
  );
}

export function BVModelView({ data, compact = false }: { data: BVModelArtifact; compact?: boolean }) {
  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: data.color }} />
          <span className="font-semibold text-[#e4edf5]">{data.label}</span>
          <span className="font-mono text-[#8fa8c1]">
            {data.effectiveParams && data.effectiveParams !== data.totalParams
              ? `${data.effectiveParams.toLocaleString('es-ES')} ejec. (${data.totalParams.toLocaleString('es-ES')} esp.)`
              : `${data.totalParams.toLocaleString('es-ES')} parám.`}
          </span>
          <span className="font-mono text-[#6cc9ac]">
            ||w||₂={fmt(data.coefNormL2, 3)}{data.basisLabel ? ` (${data.basisLabel})` : ''}
          </span>
        </div>
        <Badge label={data.diagnosis} />
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 py-2 border-y border-[#243549] font-mono tabular-nums">
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">MSE TR</span>
          <span className="text-[#38bdf8]">{fmt(data.metricsTr.mse, 5)}</span>
        </div>
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">
            {data.metricsTr.s2 != null ? 's² = SSE/(n−p)' : 'RMSE TR'}
          </span>
          <span className="text-[#e4edf5]">
            {data.metricsTr.s2 != null ? fmt(data.metricsTr.s2, 5) : fmt(data.metricsTr.rmse, 5)}
          </span>
        </div>
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">MSE VA</span>
          <span className="text-[#facc15]">{data.metricsVa ? fmt(data.metricsVa.mse, 5) : '—'}</span>
        </div>
        <div>
          <span className="block text-[10px] font-sans text-[#98b0c7]">MSE TE</span>
          <span className="text-[#f472b6]">{data.metricsTe ? fmt(data.metricsTe.mse, 5) : '—'}</span>
        </div>
      </div>

      {data.notes.map((n, i) => (
        <p key={i} className="text-[11px] text-[#98b0c7] leading-relaxed">{n}</p>
      ))}

      {!compact && data.summaryTable && data.summaryTable.length > 0 && (
        <div className="overflow-x-auto max-h-48">
          <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
            <thead>
              <tr className="border-b border-[#243549] text-[#98b0c7]">
                <th className="py-1 pr-2 text-left">Término</th>
                <th className="py-1 pl-2 text-right">Coeficiente</th>
              </tr>
            </thead>
            <tbody>
              {data.summaryTable.map((r) => (
                <tr key={r.degree} className="border-b border-[#1c2b3d]">
                  <td className="py-1 pr-2 text-[#cbd5e1]">{r.term}</td>
                  <td className="py-1 pl-2 text-right text-[#facc15]">{fmt(r.coef, 5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {!compact && data.history && data.history.length > 1 && <LossCurveChart models={[data]} />}
      {!compact && data.windowSweep && data.windowSweep.length > 0 && <WindowSweepChart sweep={data.windowSweep} />}
    </div>
  );
}

export function BVEvalView({ data }: { data: BVEvalResult }) {
  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-semibold text-[#e4edf5]">{data.title}</div>
        <div className="flex items-center gap-2 text-[10px]">
          <span className="rounded border border-[#3b6f5e] bg-[#1a352c] px-1.5 py-0.5 text-[#6cc9ac]">
            Guardia 1D OK
          </span>
          <span
            className={`rounded border px-1.5 py-0.5 ${
              data.zeroLeakageVerified
                ? 'border-[#3b6f5e] bg-[#1a352c] text-[#6cc9ac]'
                : 'border-[#2b3f57] bg-[#142030] text-[#98b0c7]'
            }`}
          >
            {data.zeroLeakageVerified ? 'Cero Fuga (TR)' : 'Sin Split TR/VA/TE'}
          </span>
        </div>
      </div>

      <p className="text-[#cbd5e1] leading-relaxed">{data.summary}</p>
      <div className="text-[11px] font-mono text-[#6cc9ac]">{data.decompositionFormula}</div>

      <div className="overflow-x-auto">
        <table className="w-full text-[11px] border-collapse font-mono tabular-nums">
          <thead>
            <tr className="border-b border-[#243549] text-[#98b0c7]">
              <th className="py-2 pr-2 text-left font-sans">Modelo</th>
              <th className="py-2 px-1.5 text-right">Parám.</th>
              <th className="py-2 px-1.5 text-right">MSE TR</th>
              <th className="py-2 px-1.5 text-right">RMSE TR</th>
              <th className="py-2 px-1.5 text-right">R² TR</th>
              <th className="py-2 px-1.5 text-right" title="Error absoluto medio L1 (combina sesgo, varianza y ruido; no es sesgo puro)">MAE TR</th>
              <th className="py-2 px-1.5 text-right" title="Dispersión de la curva ajustada sobre x; NO equivale a la varianza del estimador entre muestras repetidas Var_D[f̂]">Varₓ(ŷ)</th>
              <th className="py-2 px-1.5 text-right">MSE VA</th>
              <th className="py-2 px-1.5 text-right">MSE TE</th>
              <th className="py-2 pl-2 text-left font-sans">Diagnóstico</th>
            </tr>
          </thead>
          <tbody>
            {data.rows.map((r) => {
              const isBest = r.id === data.bestByValId;
              return (
                <tr key={r.id} className={`border-b border-[#1c2b3d] ${isBest ? 'bg-[#172834]/70' : ''}`}>
                  <td className="py-2 pr-2 text-left font-sans whitespace-nowrap">
                    <span className="inline-block h-2 w-2 rounded-full mr-1.5" style={{ backgroundColor: r.color }} />
                    <span className="font-medium text-[#e4edf5]">{r.label}</span>
                  </td>
                  <td className="py-2 px-1.5 text-right text-[#98b0c7] whitespace-nowrap">
                    {r.effectiveParams && r.effectiveParams !== r.totalParams
                      ? `${r.effectiveParams.toLocaleString('es-ES')} (${r.totalParams.toLocaleString('es-ES')})`
                      : r.totalParams.toLocaleString('es-ES')}
                  </td>
                  <td className="py-2 px-1.5 text-right text-[#38bdf8]">{fmt(r.mseTr, 5)}</td>
                  <td className="py-2 px-1.5 text-right text-[#cbd5e1]">{fmt(r.rmseTr, 4)}</td>
                  <td className="py-2 px-1.5 text-right text-[#cbd5e1]">{fmt(r.r2Tr, 3)}</td>
                  <td className="py-2 px-1.5 text-right text-[#cbd5e1]">{fmt(r.maeTr, 4)}</td>
                  <td className="py-2 px-1.5 text-right text-[#98b0c7]">{fmt(r.varPredTr, 5)}</td>
                  <td className="py-2 px-1.5 text-right text-[#facc15]">{r.mseVa !== null ? fmt(r.mseVa, 5) : '—'}</td>
                  <td className="py-2 px-1.5 text-right text-[#f472b6]">{r.mseTe !== null ? fmt(r.mseTe, 5) : '—'}</td>
                  <td className="py-2 pl-2 text-left">
                    <Badge label={r.diagnosis} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="text-[10px] text-[#8fa8c1] leading-relaxed">
        Nota teórica: <span className="font-mono text-[#cbd5e1]">MAE</span> mide error absoluto L1 (no sesgo puro; en MCO con intercepto el sesgo residual medio en TR es 0). <span className="font-mono text-[#cbd5e1]">Varₓ(ŷ)</span> mide la dispersión de la curva ajustada sobre x, distinta de la varianza estadística del estimador entre muestras repetidas <span className="font-mono text-[#cbd5e1]">Var_D(f̂)</span>. En redes con Early Stopping en <span className="font-mono text-[#cbd5e1]">val_loss</span>, solo <span className="font-mono text-[#cbd5e1]">TE</span> es insesgado.
      </p>
    </div>
  );
}

export function BVVizView({ data, compact = false }: { data: BVVizResult; compact?: boolean }) {
  const [hiddenIds, setHiddenIds] = useState<Set<string>>(new Set());
  const [showLoss, setShowLoss] = useState(true);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const visibleModels = useMemo(
    () => data.models.filter((m) => !hiddenIds.has(m.id)),
    [data.models, hiddenIds]
  );

  const toggleModel = (id: string) => {
    setHiddenIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const W = 640;
  const H = compact ? 230 : 280;
  const pad = { top: 18, right: 20, bottom: 32, left: 54 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;

  const { minX, maxX, minY, maxY } = useMemo(() => {
    const xs = data.xAll;
    const ys = [...data.yAll];
    const dataSpan = ys.length ? Math.max(...ys) - Math.min(...ys) : 0.2;
    const yLoData = ys.length ? Math.min(...ys) : -0.2;
    const yHiData = ys.length ? Math.max(...ys) : 0.2;
    const capPad = Math.max(0.05, dataSpan * 0.45);
    const clipLo = yLoData - capPad * 1.4;
    const clipHi = yHiData + capPad * 1.4;

    let lo = yLoData;
    let hi = yHiData;
    for (const m of visibleModels) {
      for (const y of m.yEvalPred) {
        if (Number.isFinite(y)) {
          lo = Math.min(lo, Math.max(clipLo, y));
          hi = Math.max(hi, Math.min(clipHi, y));
        }
      }
    }
    const margin = Math.max(0.01, (hi - lo) * 0.08);
    return {
      minX: xs.length ? Math.min(...xs) : -2,
      maxX: xs.length ? Math.max(...xs) : 2,
      minY: lo - margin,
      maxY: hi + margin,
    };
  }, [data.xAll, data.yAll, visibleModels]);

  const sx = (x: number) => pad.left + ((x - minX) / Math.max(1e-9, maxX - minX)) * iw;
  const sy = (y: number) => {
    const clamped = Math.max(minY, Math.min(maxY, y));
    return pad.top + ih - ((clamped - minY) / Math.max(1e-9, maxY - minY)) * ih;
  };

  const sweepModel = data.models.find((m) => m.windowSweep && m.windowSweep.length > 0);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-semibold text-[#e4edf5]">{data.title}</div>
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="inline-flex items-center gap-1 text-[#38bdf8]">
            <span className="h-2 w-2 rounded-full bg-[#38bdf8]" /> TR ({data.xTr.length})
          </span>
          {data.xVa.length > 0 && (
            <span className="inline-flex items-center gap-1 text-[#facc15]">
              <span className="h-2 w-2 rounded-full bg-[#facc15]" /> VA ({data.xVa.length})
            </span>
          )}
          {data.xTe.length > 0 && (
            <span className="inline-flex items-center gap-1 text-[#f472b6]">
              <span className="h-2 w-2 rounded-full bg-[#f472b6]" /> TE ({data.xTe.length})
            </span>
          )}
          {data.hasLossCurves && !compact && (
            <button
              type="button"
              onClick={() => setShowLoss((v) => !v)}
              className="rounded border border-[#2b3f57] bg-[#142030] px-2 py-0.5 text-[#cbd5e1] hover:border-[#6cc9ac]"
            >
              {showLoss ? 'Ocultar loss' : 'Ver loss/val_loss'}
            </button>
          )}
        </div>
      </div>

      {/* Curve legend toggles */}
      {data.models.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {data.models.map((m) => {
            const hidden = hiddenIds.has(m.id);
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => toggleModel(m.id)}
                className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-mono transition-opacity ${
                  hidden
                    ? 'border-[#243549] bg-[#0d1520] text-[#6e88a1] opacity-50'
                    : 'border-[#2b3f57] bg-[#142030] text-[#e4edf5]'
                }`}
              >
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: m.color }} />
                {m.label}
                <span className="text-[#8fa8c1]">MSE={fmt(m.metricsVa?.mse ?? m.metricsTr.mse, 4)}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Main SVG multi-curve plot */}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto rounded-lg border border-[#243549] bg-[#0f1722]"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          if (!data.xAll.length) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * W;
          const targetX = minX + ((relX - pad.left) / iw) * (maxX - minX);
          let best = 0;
          let bestD = Infinity;
          for (let i = 0; i < data.xAll.length; i++) {
            const d = Math.abs(data.xAll[i] - targetX);
            if (d < bestD) {
              bestD = d;
              best = i;
            }
          }
          setHoverIdx(best);
        }}
      >
        {/* Grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const yVal = minY + t * (maxY - minY);
          const y = pad.top + ih - t * ih;
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={pad.left + iw} y2={y} stroke="#1c2b3d" strokeDasharray="2 3" />
              <text x={pad.left - 6} y={y + 3} textAnchor="end" fill="#8fa8c1" fontSize="9" fontFamily="monospace">
                {fmt(yVal, 2)}
              </text>
            </g>
          );
        })}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const xVal = minX + t * (maxX - minX);
          const x = pad.left + t * iw;
          return (
            <text key={t} x={x} y={H - 10} textAnchor="middle" fill="#8fa8c1" fontSize="9" fontFamily="monospace">
              {xVal.toFixed(1)}
            </text>
          );
        })}
        <line x1={pad.left} y1={pad.top + ih} x2={pad.left + iw} y2={pad.top + ih} stroke="#2b3f57" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + ih} stroke="#2b3f57" />

        {/* Data points */}
        {data.xTr.map((x, i) => (
          <circle key={`tr-${i}`} cx={sx(x)} cy={sy(data.yTr[i])} r={2.4} fill="#38bdf8" opacity={0.8} />
        ))}
        {data.xVa.map((x, i) => (
          <circle key={`va-${i}`} cx={sx(x)} cy={sy(data.yVa[i])} r={2.6} fill="#facc15" opacity={0.9} />
        ))}
        {data.xTe.map((x, i) => (
          <circle key={`te-${i}`} cx={sx(x)} cy={sy(data.yTe[i])} r={2.6} fill="#f472b6" opacity={0.9} />
        ))}

        {/* Model curves */}
        {visibleModels.map((m) => {
          const d = m.xEval
            .map((x, i) => `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)},${sy(m.yEvalPred[i]).toFixed(1)}`)
            .join(' ');
          return <path key={m.id} d={d} fill="none" stroke={m.color} strokeWidth={2.0} opacity={0.95} />;
        })}

        {/* Hover crosshair */}
        {hoverIdx !== null && data.xAll[hoverIdx] !== undefined && (
          <line
            x1={sx(data.xAll[hoverIdx])}
            y1={pad.top}
            x2={sx(data.xAll[hoverIdx])}
            y2={pad.top + ih}
            stroke="#6cc9ac"
            strokeWidth={1}
            strokeDasharray="3 3"
          />
        )}
      </svg>

      {hoverIdx !== null && data.xAll[hoverIdx] !== undefined && (
        <div className="flex flex-wrap gap-3 rounded border border-[#243549] bg-[#142030] px-2.5 py-1.5 text-[11px] font-mono tabular-nums">
          <span className="text-[#e4edf5]">x = {data.xAll[hoverIdx].toFixed(3)}</span>
          <span className="text-[#6cc9ac]">y_real = {fmt(data.yAll[hoverIdx], 4)}</span>
          {visibleModels.map((m) => (
            <span key={m.id} style={{ color: m.color }}>
              {m.label} = {fmt(m.yEvalPred[hoverIdx], 4)}
            </span>
          ))}
        </div>
      )}

      {!compact && showLoss && data.hasLossCurves && <LossCurveChart models={visibleModels} />}
      {!compact && sweepModel?.windowSweep && <WindowSweepChart sweep={sweepModel.windowSweep} />}
    </div>
  );
}
