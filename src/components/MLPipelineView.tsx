import { ShieldCheck, AlertTriangle, CheckCircle2, XCircle, Layers, Activity } from 'lucide-react';
import { MLPipelineResult, LayerInspection, EpochPoint, EquityPoint, QuantileBandPoint } from '../engine/mlEngine';
import { ClassificationMetrics, FitDiagnostic, SplitMetrics } from '../engine/mlMetrics';

function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (Math.abs(v) > 0 && Math.abs(v) < 0.0005) return v.toExponential(2);
  return v.toFixed(digits);
}

function pct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

export function MLPipelineView({ data, compact = false }: { data: MLPipelineResult; compact?: boolean }) {
  const st = data.pipeline;

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="text-sm font-semibold text-[#e4edf5] print:text-[#0f172a]">{data.title}</div>
          <div className="text-xs text-[#98b0c7] print:text-[#475569]">{data.subtitle}</div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
          {st.modelFamily && (
            <span className="px-2 py-0.5 rounded bg-[#1c2635] border border-[#3b4f69] text-[#facc15] font-semibold">
              {st.modelFamily}
            </span>
          )}
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border ${
              data.leakageCheck.passed
                ? 'bg-[#14332a] border-[#2d6a58] text-[#6cc9ac]'
                : 'bg-[#33191d] border-[#7a2f39] text-[#f87171]'
            }`}
          >
            <ShieldCheck className="w-3 h-3" />
            {data.leakageCheck.passed ? 'Anti-leakage TR OK' : 'Revisar fuga'}
          </span>
        </div>
      </div>

      {/* Summary metric cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        {data.summaryCards.map((c) => (
          <div
            key={c.label}
            className="rounded-md border border-[#243549] bg-[#0d1520] px-3 py-2 print:bg-[#f8fafc] print:border-[#cbd5e1]"
          >
            <div className="text-[10px] uppercase tracking-wider text-[#8fa8c1]">{c.label}</div>
            <div
              className={`text-sm font-mono font-semibold tabular-nums mt-0.5 truncate ${
                c.tone === 'positive'
                  ? 'text-[#6cc9ac]'
                  : c.tone === 'negative'
                    ? 'text-[#f87171]'
                    : c.tone === 'accent'
                      ? 'text-[#facc15]'
                      : 'text-[#e4edf5] print:text-[#0f172a]'
              }`}
            >
              {c.value}
            </div>
          </div>
        ))}
      </div>

      {/* Stage: Input — Feature list & class/target distribution */}
      {data.stage === 'input' && (
        <div className="rounded-md border border-[#243549] bg-[#0d1520] p-3 space-y-2 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[#cbd5e1]">
            <span className="font-semibold flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-[#6cc9ac]" />
              Features ({st.featureNames.length})
            </span>
            <span className="text-[11px] text-[#8fa8c1] font-mono">
              Lags: {st.lags} · Poly: g{st.polyDegree} · Scaler: {st.scalerKind}
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {st.featureNames.map((f) => (
              <span key={f} className="px-2 py-0.5 rounded bg-[#142233] border border-[#243549] text-[11px] font-mono text-[#9bdcc6]">
                {f}
              </span>
            ))}
          </div>
          {data.classDistribution && (
            <div className="pt-2 border-t border-[#1c2b3d] space-y-1.5">
              <div className="text-[11px] text-[#8fa8c1]">Distribución de clases ({st.targetName}):</div>
              {data.classDistribution.map((cd) => (
                <div key={cd.label} className="flex items-center gap-2 text-[11px] font-mono">
                  <span className="w-24 text-[#cbd5e1]">{cd.label}</span>
                  <div className="flex-1 h-2 bg-[#162333] rounded overflow-hidden">
                    <div className="h-full bg-[#6cc9ac]" style={{ width: `${cd.pct}%` }} />
                  </div>
                  <span className="w-24 text-right text-[#98b0c7]">{cd.count} ({cd.pct.toFixed(1)}%)</span>
                </div>
              ))}
            </div>
          )}
          {data.targetStats && !data.classDistribution && (
            <div className="pt-2 border-t border-[#1c2b3d] flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-[#98b0c7]">
              <span>y media: <b className="text-[#e4edf5]">{fmt(data.targetStats.mean, 5)}</b></span>
              <span>DE: <b className="text-[#e4edf5]">{fmt(data.targetStats.std, 5)}</b></span>
              <span>mín: <b className="text-[#e4edf5]">{fmt(data.targetStats.min, 5)}</b></span>
              <span>máx: <b className="text-[#e4edf5]">{fmt(data.targetStats.max, 5)}</b></span>
            </div>
          )}
        </div>
      )}

      {/* Stage: Hidden Layer Inspection (Modo Partitura) */}
      {data.layerInspection && <LayerInspectionCard info={data.layerInspection} compact={compact} />}

      {/* Automatic Fit Diagnostic Traffic Light */}
      {st.diagnostic && (data.stage === 'optimizer' || data.stage === 'classical' || data.stage === 'rl' || data.stage === 'ql' || data.stage === 'evaluator') && (
        <DiagnosticCard diag={st.diagnostic} />
      )}

      {/* Side-by-side TR / VA / TE Metrics Table */}
      {st.metricsTR && st.metricsVA && (
        <MetricsComparisonTable
          tr={st.metricsTR}
          va={st.metricsVA}
          te={st.metricsTE ?? null}
          baselineName={st.baselineName}
          baselineTE={st.baselineTE}
        />
      )}

      {/* Confusion Matrix (Classification) */}
      {st.metricsTE?.classification && !compact && (
        <ConfusionMatrixCard cm={st.metricsTE.classification} title="Matriz de confusión (TE — Prueba)" />
      )}

      {/* Loss / Learning Curve (TR vs VA) */}
      {st.lossCurve && st.lossCurve.length > 1 && (
        <LossCurveChart
          points={st.lossCurve}
          xLabel={st.modelFamily === 'ML' ? 'Tamaño muestra TR' : st.modelFamily === 'RL' ? 'Episodio' : 'Época'}
          yLabel={st.modelFamily === 'ML' ? (st.task === 'regression' ? 'RMSE' : 'Log-Loss') : st.modelFamily === 'RL' ? '−Recompensa' : 'Loss'}
          earlyStoppedEpoch={st.earlyStoppedEpoch}
        />
      )}

      {/* RL Equity Curve vs Buy & Hold */}
      {st.equityCurve && st.equityCurve.length > 1 && (
        <EquityCurveChart points={st.equityCurve} />
      )}

      {/* QL Quantile Bands (configurable P_low / P_mid / P_high) */}
      {st.quantileBands && st.quantileBands.length > 1 && (
        <QuantileBandsChart points={st.quantileBands} meta={st.quantileMeta} />
      )}

      {/* QL Calibration Curve */}
      {st.calibrationBins && st.calibrationBins.length > 0 && !compact && (
        <div className="rounded-md border border-[#243549] bg-[#0d1520] p-3 space-y-2 text-xs">
          <div className="text-[#cbd5e1] font-semibold">Curva de calibración (TE — Brier Score)</div>
          <div className="grid gap-2 text-center font-mono text-[11px]" style={{ gridTemplateColumns: `repeat(${Math.min(st.calibrationBins.length, 6)}, minmax(0, 1fr))` }}>
            {st.calibrationBins.map((b) => (
              <div key={b.binCenter} className="rounded border border-[#1c2b3d] bg-[#111b29] p-1.5">
                <div className="text-[#8fa8c1]">Pred {(b.predicted * 100).toFixed(0)}%</div>
                <div className="text-[#6cc9ac] font-semibold">Obs {(b.observed * 100).toFixed(0)}%</div>
                <div className="text-[10px] text-[#6e88a1]">n={b.count}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Formulas & Anti-leakage Audit */}
      <div className="rounded-md border border-[#243549] bg-[#0d1520] px-3 py-2 space-y-1 text-[11px] print:bg-[#f8fafc] print:border-[#cbd5e1]">
        {data.formulas.length > 0 && (
          <div className="flex flex-wrap gap-x-4 gap-y-0.5 font-mono text-[#9bdcc6] print:text-[#0f766e]">
            {data.formulas.map((f, i) => (
              <span key={i}>{f}</span>
            ))}
          </div>
        )}
        <div className="text-[#8fa8c1] space-y-0.5 pt-0.5">
          {data.leakageCheck.details.map((d, i) => (
            <div key={i} className="flex items-start gap-1.5">
              <Activity className="w-3 h-3 text-[#6cc9ac] shrink-0 mt-0.5" />
              <span>{d}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function DiagnosticCard({ diag }: { diag: FitDiagnostic }) {
  const palette =
    diag.severity === 'ok'
      ? { border: 'border-[#2d6a58]', bg: 'bg-[#102620]', text: 'text-[#6cc9ac]', icon: <CheckCircle2 className="w-4 h-4 text-[#6cc9ac]" /> }
      : diag.severity === 'warn'
        ? { border: 'border-[#7c5d1d]', bg: 'bg-[#2a210f]', text: 'text-[#facc15]', icon: <AlertTriangle className="w-4 h-4 text-[#facc15]" /> }
        : { border: 'border-[#7a2f39]', bg: 'bg-[#2a1418]', text: 'text-[#f87171]', icon: <XCircle className="w-4 h-4 text-[#f87171]" /> };

  return (
    <div className={`rounded-md border ${palette.border} ${palette.bg} p-3 space-y-2 text-xs print:bg-[#f8fafc] print:border-[#94a3b8]`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className={`font-semibold flex items-center gap-1.5 ${palette.text}`}>
          {palette.icon}
          <span>Diagnóstico: {diag.label}</span>
        </div>
        <span className="font-mono text-[11px] text-[#cbd5e1] print:text-[#334155]">
          Brecha TR→VA: {diag.gapPct >= 0 ? `+${diag.gapPct.toFixed(1)}%` : `${diag.gapPct.toFixed(1)}%`}
        </span>
      </div>
      <p className="text-[#cbd5e1] leading-relaxed print:text-[#334155]">{diag.rationale}</p>
      <ul className="list-disc pl-4 space-y-0.5 text-[#98b0c7] print:text-[#475569]">
        {diag.recommendations.map((rec, i) => (
          <li key={i}>{rec}</li>
        ))}
      </ul>
    </div>
  );
}

function MetricsComparisonTable({
  tr,
  va,
  te,
  baselineName,
  baselineTE,
}: {
  tr: SplitMetrics;
  va: SplitMetrics;
  te: SplitMetrics | null;
  baselineName?: string;
  baselineTE?: SplitMetrics;
}) {
  if (tr.task === 'regression' && tr.regression && va.regression) {
    const rTr = tr.regression;
    const rVa = va.regression;
    const rTe = te?.regression;
    const rBase = baselineTE?.regression;
    const rows = [
      { label: 'MAE / MSA', vTr: fmt(rTr.mae, 5), vVa: fmt(rVa.mae, 5), vTe: fmt(rTe?.mae, 5), vBase: rBase ? fmt(rBase.mae, 5) : undefined },
      { label: 'MSE', vTr: fmt(rTr.mse, 6), vVa: fmt(rVa.mse, 6), vTe: fmt(rTe?.mse, 6), vBase: rBase ? fmt(rBase.mse, 6) : undefined },
      { label: 'RMSE', vTr: fmt(rTr.rmse, 5), vVa: fmt(rVa.rmse, 5), vTe: fmt(rTe?.rmse, 5), vBase: rBase ? fmt(rBase.rmse, 5) : undefined },
      { label: 'R²', vTr: fmt(rTr.r2, 4), vVa: fmt(rVa.r2, 4), vTe: fmt(rTe?.r2, 4), vBase: rBase ? fmt(rBase.r2, 4) : undefined },
      { label: 'R² ajustado', vTr: fmt(rTr.adjR2, 4), vVa: fmt(rVa.adjR2, 4), vTe: fmt(rTe?.adjR2, 4), vBase: rBase ? fmt(rBase.adjR2, 4) : undefined },
      { label: 'Precisión direccional', vTr: pct(rTr.directionalAccuracy), vVa: pct(rVa.directionalAccuracy), vTe: pct(rTe?.directionalAccuracy), vBase: rBase ? pct(rBase.directionalAccuracy) : undefined },
      { label: 'Sharpe estrategia', vTr: fmt(rTr.sharpeRatio, 2), vVa: fmt(rVa.sharpeRatio, 2), vTe: fmt(rTe?.sharpeRatio, 2), vBase: rBase ? fmt(rBase.sharpeRatio, 2) : undefined },
    ];
    return (
      <div className="overflow-x-auto rounded-md border border-[#243549]">
        <table className="w-full text-xs font-mono tabular-nums border-collapse">
          <thead>
            <tr className="bg-[#121c2a] text-[#8fa8c1] border-b border-[#243549]">
              <th className="py-2 px-3 text-left font-sans font-medium">Métrica (Regresión)</th>
              <th className="py-2 px-2 text-right font-medium">TR (n={rTr.n})</th>
              <th className="py-2 px-2 text-right font-medium">VA (n={rVa.n})</th>
              <th className="py-2 px-2 text-right font-medium text-[#facc15]">TE (n={rTe?.n ?? 0})</th>
              {baselineName && <th className="py-2 px-2 text-right font-medium text-[#60a5fa]">{baselineName} (TE)</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label} className="border-b border-[#1c2b3d] last:border-b-0">
                <td className="py-1.5 px-3 text-left text-[#e4edf5] font-sans">{r.label}</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1]">{r.vTr}</td>
                <td className="py-1.5 px-2 text-right text-[#6cc9ac]">{r.vVa}</td>
                <td className="py-1.5 px-2 text-right text-[#facc15] font-semibold">{r.vTe}</td>
                {baselineName && <td className="py-1.5 px-2 text-right text-[#93c5fd]">{r.vBase ?? '—'}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  const cTr = tr.classification!;
  const cVa = va.classification!;
  const cTe = te?.classification;
  const rows = [
    { label: 'Accuracy', vTr: pct(cTr.accuracy), vVa: pct(cVa.accuracy), vTe: pct(cTe?.accuracy) },
    { label: 'Precision', vTr: pct(cTr.precision), vVa: pct(cVa.precision), vTe: pct(cTe?.precision) },
    { label: 'Recall', vTr: pct(cTr.recall), vVa: pct(cVa.recall), vTe: pct(cTe?.recall) },
    { label: 'F1-Score', vTr: fmt(cTr.f1, 4), vVa: fmt(cVa.f1, 4), vTe: fmt(cTe?.f1, 4) },
    { label: 'ROC-AUC', vTr: fmt(cTr.rocAuc, 4), vVa: fmt(cVa.rocAuc, 4), vTe: fmt(cTe?.rocAuc, 4) },
    { label: 'Log-Loss (CE)', vTr: fmt(cTr.logLoss, 4), vVa: fmt(cVa.logLoss, 4), vTe: fmt(cTe?.logLoss, 4) },
    { label: 'Brier Score', vTr: fmt(cTr.brierScore, 4), vVa: fmt(cVa.brierScore, 4), vTe: fmt(cTe?.brierScore, 4) },
  ];
  return (
    <div className="overflow-x-auto rounded-md border border-[#243549]">
      <table className="w-full text-xs font-mono tabular-nums border-collapse">
        <thead>
          <tr className="bg-[#121c2a] text-[#8fa8c1] border-b border-[#243549]">
            <th className="py-2 px-3 text-left font-sans font-medium">Métrica (Clasificación)</th>
            <th className="py-2 px-2 text-right font-medium">TR (n={cTr.n})</th>
            <th className="py-2 px-2 text-right font-medium">VA (n={cVa.n})</th>
            <th className="py-2 px-2 text-right font-medium text-[#facc15]">TE (n={cTe?.n ?? 0})</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label} className="border-b border-[#1c2b3d] last:border-b-0">
              <td className="py-1.5 px-3 text-left text-[#e4edf5] font-sans">{r.label}</td>
              <td className="py-1.5 px-2 text-right text-[#cbd5e1]">{r.vTr}</td>
              <td className="py-1.5 px-2 text-right text-[#6cc9ac]">{r.vVa}</td>
              <td className="py-1.5 px-2 text-right text-[#facc15] font-semibold">{r.vTe}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ConfusionMatrixCard({ cm, title }: { cm: ClassificationMetrics; title: string }) {
  const maxCell = Math.max(1, ...cm.confusionMatrix.flat());
  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] p-3 space-y-2 text-xs">
      <div className="flex items-center justify-between text-[#cbd5e1]">
        <span className="font-semibold">{title}</span>
        {cm.threshold !== undefined && (
          <span className="font-mono text-[11px] text-[#8fa8c1]">Umbral: {cm.threshold.toFixed(2)}</span>
        )}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-center font-mono text-xs border-collapse">
          <thead>
            <tr className="text-[#8fa8c1]">
              <th className="p-1.5 text-left font-sans">Real \ Pred</th>
              {cm.labels.map((l) => (
                <th key={l} className="p-1.5 font-medium">{l}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cm.confusionMatrix.map((row, ri) => (
              <tr key={ri}>
                <td className="p-1.5 text-left text-[#cbd5e1] font-sans">{cm.labels[ri]}</td>
                {row.map((val, ci) => {
                  const intensity = Math.max(0.12, val / maxCell);
                  const isDiag = ri === ci;
                  return (
                    <td
                      key={ci}
                      className="p-2 border border-[#1c2b3d] font-semibold text-[#e4edf5]"
                      style={{
                        backgroundColor: isDiag
                          ? `rgba(108, 201, 172, ${intensity * 0.45})`
                          : `rgba(248, 113, 113, ${intensity * 0.35})`,
                      }}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function LayerInspectionCard({ info, compact }: { info: LayerInspection; compact: boolean }) {
  const maxH = Math.max(1, ...info.histogram.map((b) => b.count));
  const xs = info.latent2D.map((p) => p.x);
  const ys = info.latent2D.map((p) => p.y);
  const mnX = Math.min(...xs, -1), mxX = Math.max(...xs, 1);
  const mnY = Math.min(...ys, -1), mxY = Math.max(...ys, 1);

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
      {/* Activation Histogram */}
      <div className="rounded-md border border-[#243549] bg-[#0d1520] p-3 space-y-2">
        <div className="flex items-center justify-between text-[11px] font-mono text-[#8fa8c1]">
          <span>Histograma de activaciones ({info.activation})</span>
          <span>[{info.minAct.toFixed(2)}, {info.maxAct.toFixed(2)}]</span>
        </div>
        <div className="flex items-end gap-1 h-24 pt-2">
          {info.histogram.map((b, i) => (
            <div key={i} className="flex-1 flex flex-col items-center justify-end h-full" title={`${b.bin}: ${b.count}`}>
              <div
                className="w-full rounded-t bg-[#60a5fa]/80"
                style={{ height: `${Math.max(2, (b.count / maxH) * 100)}%` }}
              />
            </div>
          ))}
        </div>
      </div>

      {/* Latent 2D projection */}
      {!compact && info.latent2D.length > 0 && (
        <div className="rounded-md border border-[#243549] bg-[#0d1520] p-3 space-y-2">
          <div className="flex items-center justify-between text-[11px] font-mono text-[#8fa8c1]">
            <span>Proyección latente 2D (top-2 varianza)</span>
            <span>n={info.latent2D.length}</span>
          </div>
          <svg viewBox="0 0 260 110" className="w-full h-24 block">
            <rect x="4" y="4" width="252" height="102" fill="#0b111b" stroke="#1c2b3d" />
            {info.latent2D.map((p, i) => {
              const cx = 12 + ((p.x - mnX) / (mxX - mnX || 1)) * 236;
              const cy = 98 - ((p.y - mnY) / (mxY - mnY || 1)) * 86;
              return (
                <circle
                  key={i}
                  cx={cx}
                  cy={cy}
                  r="2.6"
                  fill={p.label > 0 ? '#6cc9ac' : '#f87171'}
                  fillOpacity="0.72"
                />
              );
            })}
          </svg>
        </div>
      )}
    </div>
  );
}

function LossCurveChart({
  points,
  xLabel,
  yLabel,
  earlyStoppedEpoch,
}: {
  points: EpochPoint[];
  xLabel: string;
  yLabel: string;
  earlyStoppedEpoch?: number | null;
}) {
  const W = 720, H = 170, padL = 52, padR = 16, padT = 18, padB = 26;
  const allY = points.flatMap((p) => [p.trainLoss, p.valLoss]).filter(Number.isFinite);
  const mn = Math.min(...allY);
  const mx = Math.max(...allY);
  const pad = (mx - mn) * 0.1 || 0.1;
  const yMin = mn - pad;
  const yMax = mx + pad;
  const xOf = (i: number) => padL + (i / Math.max(1, points.length - 1)) * (W - padL - padR);
  const yOf = (v: number) => padT + ((yMax - v) / (yMax - yMin || 1)) * (H - padT - padB);

  const trLine = points.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.trainLoss).toFixed(1)}`).join(' ');
  const vaLine = points.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.valLoss).toFixed(1)}`).join(' ');

  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] p-2.5 print:bg-white print:border-[#cbd5e1]">
      <div className="flex flex-wrap items-center justify-between text-[11px] font-mono text-[#8fa8c1] px-1 pb-1">
        <span>Curva de aprendizaje: {yLabel} ({xLabel})</span>
        <span className="flex gap-3">
          <span className="text-[#60a5fa]">— TR</span>
          <span className="text-[#facc15]">— VA</span>
          {earlyStoppedEpoch && <span className="text-[#6cc9ac]">EarlyStop: ep {earlyStoppedEpoch}</span>}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        <line x1={padL} y1={padT} x2={padL} y2={H - padB} stroke="#243549" />
        <line x1={padL} y1={H - padB} x2={W - padR} y2={H - padB} stroke="#243549" />
        <text x={padL - 6} y={yOf(mx) + 3} textAnchor="end" fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{fmt(mx, 3)}</text>
        <text x={padL - 6} y={yOf(mn) + 3} textAnchor="end" fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{fmt(mn, 3)}</text>
        <polyline fill="none" stroke="#60a5fa" strokeWidth="2" points={trLine} />
        <polyline fill="none" stroke="#facc15" strokeWidth="2" strokeDasharray="5,2" points={vaLine} />
        <text x={padL} y={H - 8} fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{points[0].epoch}</text>
        <text x={W - padR} y={H - 8} textAnchor="end" fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{points[points.length - 1].epoch}</text>
      </svg>
    </div>
  );
}

function EquityCurveChart({ points }: { points: EquityPoint[] }) {
  const W = 720, H = 180, padL = 52, padR = 16, padT = 18, padB = 24;
  const all = points.flatMap((p) => [p.equity, p.benchmark]);
  const mn = Math.min(...all);
  const mx = Math.max(...all);
  const xOf = (i: number) => padL + (i / Math.max(1, points.length - 1)) * (W - padL - padR);
  const yOf = (v: number) => padT + ((mx - v) / (mx - mn || 1)) * (H - padT - padB);
  const vaStart = points.findIndex((p) => p.split === 'VA');
  const teStart = points.findIndex((p) => p.split === 'TE');

  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] p-2.5">
      <div className="flex flex-wrap items-center justify-between text-[11px] font-mono text-[#8fa8c1] px-1 pb-1">
        <span>Curva de capital RL vs Buy &amp; Hold (base = 1.00)</span>
        <span className="flex gap-3">
          <span className="text-[#6cc9ac]">— Agente RL</span>
          <span className="text-[#94a3b8]">-- Buy &amp; Hold</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        {vaStart > 0 && (
          <line x1={xOf(vaStart)} y1={padT} x2={xOf(vaStart)} y2={H - padB} stroke="#facc15" strokeDasharray="3,3" strokeOpacity="0.6" />
        )}
        {teStart > 0 && (
          <line x1={xOf(teStart)} y1={padT} x2={xOf(teStart)} y2={H - padB} stroke="#f87171" strokeDasharray="3,3" strokeOpacity="0.7" />
        )}
        <text x={padL - 6} y={padT + 4} textAnchor="end" fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{mx.toFixed(2)}</text>
        <text x={padL - 6} y={H - padB} textAnchor="end" fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{mn.toFixed(2)}</text>
        <polyline fill="none" stroke="#94a3b8" strokeWidth="1.4" strokeDasharray="4,2" points={points.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.benchmark).toFixed(1)}`).join(' ')} />
        <polyline fill="none" stroke="#6cc9ac" strokeWidth="2" points={points.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.equity).toFixed(1)}`).join(' ')} />
        {vaStart > 0 && <text x={xOf(vaStart) + 4} y={padT + 10} fontSize="9" fill="#facc15" fontFamily="monospace">VA</text>}
        {teStart > 0 && <text x={xOf(teStart) + 4} y={padT + 10} fontSize="9" fill="#f87171" fontFamily="monospace">TE</text>}
      </svg>
    </div>
  );
}

function QuantileBandsChart({
  points,
  meta,
}: {
  points: QuantileBandPoint[];
  meta?: { low: number; mid: number; high: number; targetCoverage: number };
}) {
  const slice = points.length > 140 ? points.slice(points.length - 140) : points;
  const W = 720, H = 180, padL = 52, padR = 16, padT = 18, padB = 24;
  const pLo = `P${String(Math.round((meta?.low ?? 0.1) * 100)).padStart(2, '0')}`;
  const pMid = `P${String(Math.round((meta?.mid ?? 0.5) * 100)).padStart(2, '0')}`;
  const pHi = `P${String(Math.round((meta?.high ?? 0.9) * 100)).padStart(2, '0')}`;
  const all = slice.flatMap((p) => [p.actual, p.q10, p.q90]);
  const mn = Math.min(...all);
  const mx = Math.max(...all);
  const xOf = (i: number) => padL + (i / Math.max(1, slice.length - 1)) * (W - padL - padR);
  const yOf = (v: number) => padT + ((mx - v) / (mx - mn || 1)) * (H - padT - padB);
  const upper = slice.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.q90).toFixed(1)}`);
  const lower = [...slice].reverse().map((p, ri) => `${xOf(slice.length - 1 - ri).toFixed(1)},${yOf(p.q10).toFixed(1)}`);
  const area = `M ${upper.join(' L ')} L ${lower.join(' L ')} Z`;

  return (
    <div className="rounded-md border border-[#243549] bg-[#0d1520] p-2.5">
      <div className="flex flex-wrap items-center justify-between text-[11px] font-mono text-[#8fa8c1] px-1 pb-1">
        <span>Bandas Cuantílicas {pLo} – {pMid} – {pHi} (últimas {slice.length} obs.)</span>
        <span className="flex gap-3">
          <span className="text-[#a78bfa]">▮ {pLo}–{pHi}</span>
          <span className="text-[#facc15]">— {pMid}</span>
          <span className="text-[#6cc9ac]">● Real</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        <path d={area} fill="#a78bfa" fillOpacity="0.18" />
        <polyline fill="none" stroke="#facc15" strokeWidth="1.6" points={slice.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.q50).toFixed(1)}`).join(' ')} />
        {slice.map((p, i) => (
          <circle key={i} cx={xOf(i)} cy={yOf(p.actual)} r="2" fill="#6cc9ac" fillOpacity="0.75" />
        ))}
        <text x={padL - 6} y={padT + 4} textAnchor="end" fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{fmt(mx, 3)}</text>
        <text x={padL - 6} y={H - padB} textAnchor="end" fontSize="9.5" fill="#7c96b0" fontFamily="monospace">{fmt(mn, 3)}</text>
      </svg>
    </div>
  );
}
