import { EvalResult, NNArchitectureResult, NNNetworkSpec, NNTrainResult } from '../engine/neuralNet';

function fmt(v: number | null | undefined, d = 5): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(d);
}

function ArchitectureTable({ network }: { network: NNNetworkSpec }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs border-collapse font-mono tabular-nums">
        <thead>
          <tr className="border-b border-[#243549] text-[#98b0c7]">
            <th className="py-2 pr-3 text-left font-medium font-sans">Capa</th>
            <th className="py-2 px-2 text-left font-medium font-sans">Operación</th>
            <th className="py-2 px-2 text-right font-medium font-sans">Entrada</th>
            <th className="py-2 px-2 text-right font-medium font-sans">Salida</th>
            <th className="py-2 px-2 text-left font-medium font-sans">Activación</th>
            <th className="py-2 pl-2 text-right font-medium font-sans">Parámetros</th>
          </tr>
        </thead>
        <tbody>
          {network.layers.map((l, idx) => (
            <tr key={`${l.name}-${idx}`} className="border-b border-[#1c2b3d] hover:bg-[#172334]/60">
              <td className="py-2 pr-3 text-left text-[#e4edf5] font-sans font-medium whitespace-nowrap">{l.name}</td>
              <td className="py-2 px-2 text-left text-[#cbd5e1] font-sans">{l.operation}</td>
              <td className="py-2 px-2 text-right text-[#98b0c7]">{l.inDim ?? '—'}</td>
              <td className="py-2 px-2 text-right text-[#6cc9ac]">{l.outDim}</td>
              <td className="py-2 px-2 text-left text-[#facc15]">{l.activation === 'none' ? '—' : l.activation}</td>
              <td className="py-2 pl-2 text-right text-[#e4edf5]">{l.params.toLocaleString('es-ES')}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function NNArchitectureView({ data }: { data: NNArchitectureResult; compact?: boolean }) {
  const { network } = data;
  return (
    <div className="space-y-4">
      <div className="space-y-1.5">
        <div className="text-[11px] uppercase tracking-wider text-[#98b0c7]">Arquitectura de la red</div>
        <ArchitectureTable network={network} />
      </div>

      <div className="grid grid-cols-3 gap-3 font-mono tabular-nums">
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
          <div className="text-[11px] text-[#98b0c7] font-sans">Capas ocultas</div>
          <div className="text-lg font-semibold text-[#e4edf5] mt-0.5">{network.hiddenCount}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
          <div className="text-[11px] text-[#98b0c7] font-sans">Parámetros</div>
          <div className="text-lg font-semibold text-[#6cc9ac] mt-0.5">{network.totalParams.toLocaleString('es-ES')}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
          <div className="text-[11px] text-[#98b0c7] font-sans">Red completa</div>
          <div className={`text-lg font-semibold mt-0.5 ${network.complete ? 'text-[#6cc9ac]' : 'text-[#98b0c7]'}`}>
            {network.complete ? 'sí' : 'no'}
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-[#243549] bg-[#121c2a] px-3.5 py-2.5 text-xs text-[#cbd5e1] leading-relaxed">
        <span className="font-semibold text-[#e4edf5]">Veredicto: </span>
        {data.verdict}
      </div>
    </div>
  );
}

export function NNTrainView({ data, compact = false }: { data: NNTrainResult; compact?: boolean }) {
  const { trainLossHistory, valLossHistory, bestEpoch } = data;
  const w = 640;
  const h = compact ? 170 : 220;
  const pad = { top: 18, right: 20, bottom: 32, left: 54 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const allVals = [...trainLossHistory, ...valLossHistory].filter((v) => Number.isFinite(v));
  const minY = 0;
  const maxY = Math.max(1e-4, ...allVals) * 1.08;
  const maxX = Math.max(2, trainLossHistory.length);

  const sx = (epochIdx: number) => pad.left + (epochIdx / Math.max(1, maxX - 1)) * innerW;
  const sy = (val: number) => pad.top + innerH - ((Math.min(maxY, Math.max(minY, val)) - minY) / (maxY - minY)) * innerH;

  const trainPath = trainLossHistory.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  const valPath = valLossHistory.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  const bestX = sx(Math.max(0, bestEpoch - 1));

  return (
    <div className="space-y-4">
      <div className="space-y-1.5">
        <div className="text-[11px] uppercase tracking-wider text-[#98b0c7]">Arquitectura entrenada</div>
        <ArchitectureTable network={data.architecture} />
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 font-mono tabular-nums">
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">n ajuste / val.</div>
          <div className="text-sm font-semibold text-[#e4edf5] mt-0.5">{data.nFit} / {data.nVal}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Épocas / Mejor</div>
          <div className="text-sm font-semibold text-[#facc15] mt-0.5">{data.epochsRun} / {data.bestEpoch}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Parámetros</div>
          <div className="text-sm font-semibold text-[#e4edf5] mt-0.5">{data.architecture.totalParams.toLocaleString('es-ES')}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Pérdida val.</div>
          <div className="text-sm font-semibold text-[#6cc9ac] mt-0.5">{fmt(data.valLoss, 6)}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">
            {data.architecture.task === 'clasificacion' ? 'Exactitud ajuste' : 'R² ajuste'}
          </div>
          <div className="text-sm font-semibold text-[#6cc9ac] mt-0.5">
            {data.architecture.task === 'clasificacion' && data.trainAcc !== undefined
              ? `${(data.trainAcc * 100).toFixed(1)}%`
              : fmt(data.trainR2, 4)}
          </div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">
            {data.architecture.task === 'clasificacion' ? 'Exactitud validación' : 'R² validación'}
          </div>
          <div className="text-sm font-semibold text-[#6cc9ac] mt-0.5">
            {data.architecture.task === 'clasificacion' && data.valAcc !== undefined
              ? `${(data.valAcc * 100).toFixed(1)}%`
              : fmt(data.valR2, 4)}
          </div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">
            {data.architecture.task === 'clasificacion' ? 'RMSE ajuste (√Brier)' : 'RMSE ajuste'}
          </div>
          <div className="text-sm font-semibold text-[#e4edf5] mt-0.5">{fmt(data.trainRMSE, 5)}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">
            {data.architecture.task === 'clasificacion' ? 'RMSE val. (√Brier)' : 'RMSE validación'}
          </div>
          <div className="text-sm font-semibold text-[#e4edf5] mt-0.5">{fmt(data.valRMSE, 5)}</div>
        </div>
      </div>

      {/* Loss curve */}
      <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
        <div className="flex items-center justify-between text-[11px] text-[#98b0c7] mb-2">
          <span>Curva de pérdida ({data.architecture.task === 'clasificacion' ? 'entropía cruzada' : 'MSE'}) · {data.optimizer.toUpperCase()}</span>
          <span className="flex items-center gap-3 font-mono">
            <span className="text-[#60a5fa]">— Ajuste</span>
            <span className="text-[#6cc9ac]">— Validación</span>
            <span className="text-[#facc15]">┆ Mejor época ({data.bestEpoch})</span>
          </span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const y = pad.top + innerH * (1 - t);
            const val = minY + (maxY - minY) * t;
            return (
              <g key={t}>
                <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#1e2d42" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3} fill="#8fa8c1" fontSize="10" textAnchor="end" fontFamily="monospace">
                  {val.toFixed(3)}
                </text>
              </g>
            );
          })}
          <line x1={bestX} y1={pad.top} x2={bestX} y2={pad.top + innerH} stroke="#facc15" strokeWidth="1.2" strokeDasharray="4 3" />
          <path d={trainPath} fill="none" stroke="#60a5fa" strokeWidth="2" />
          <path d={valPath} fill="none" stroke="#6cc9ac" strokeWidth="2" />
          <text x={pad.left + innerW / 2} y={h - 6} fill="#98b0c7" fontSize="10" textAnchor="middle">
            Época (1 … {data.epochsRun})
          </text>
        </svg>
      </div>

      {data.trainAccHistory && data.valAccHistory && data.trainAccHistory.length > 0 && (() => {
        const trAccPath = data.trainAccHistory.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(i).toFixed(1)},${(pad.top + innerH * (1 - v)).toFixed(1)}`).join(' ');
        const vaAccPath = data.valAccHistory.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(i).toFixed(1)},${(pad.top + innerH * (1 - v)).toFixed(1)}`).join(' ');
        return (
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="flex items-center justify-between text-[11px] text-[#98b0c7] mb-2">
              <span>Curva de exactitud (Accuracy)</span>
              <span className="flex items-center gap-3 font-mono">
                <span className="text-[#60a5fa]">— Ajuste</span>
                <span className="text-[#6cc9ac]">— Validación</span>
                <span className="text-[#facc15]">┆ Mejor época ({data.bestEpoch})</span>
              </span>
            </div>
            <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
              {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                const y = pad.top + innerH * (1 - t);
                return (
                  <g key={t}>
                    <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#1e2d42" strokeWidth="1" />
                    <text x={pad.left - 8} y={y + 3} fill="#8fa8c1" fontSize="10" textAnchor="end" fontFamily="monospace">
                      {Math.round(t * 100)}%
                    </text>
                  </g>
                );
              })}
              <line x1={bestX} y1={pad.top} x2={bestX} y2={pad.top + innerH} stroke="#facc15" strokeWidth="1.2" strokeDasharray="4 3" />
              <path d={trAccPath} fill="none" stroke="#60a5fa" strokeWidth="2" />
              <path d={vaAccPath} fill="none" stroke="#6cc9ac" strokeWidth="2" />
              <text x={pad.left + innerW / 2} y={h - 6} fill="#98b0c7" fontSize="10" textAnchor="middle">
                Época (1 … {data.epochsRun})
              </text>
            </svg>
          </div>
        );
      })()}

      {/* Diagnostic summary */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
        <div className={`rounded-lg border p-3 ${data.diagnostic.predictiveOk ? 'border-[#2d5a4b] bg-[#132922]' : 'border-[#5a3b2d] bg-[#291b13]'}`}>
          <div className="font-semibold text-[#e4edf5]">
            Capacidad predictiva en validación · {data.diagnostic.predictiveOk ? 'cumple' : 'alerta'}
          </div>
          <div className="text-[#98b0c7] mt-0.5 font-mono">R² validación = {fmt(data.valR2, 4)} (ideal &gt; 0)</div>
        </div>
        <div className={`rounded-lg border p-3 ${data.diagnostic.overfitOk ? 'border-[#2d5a4b] bg-[#132922]' : 'border-[#5a3b2d] bg-[#291b13]'}`}>
          <div className="font-semibold text-[#e4edf5]">
            Sobreajuste (R² ajuste − val.) · {data.diagnostic.overfitOk ? 'cumple' : 'alerta'}
          </div>
          <div className="text-[#98b0c7] mt-0.5 font-mono">brecha = {fmt(data.diagnostic.r2Gap, 5)} (ideal ≤ 0.10)</div>
        </div>
      </div>

      <div className="rounded-lg border border-[#243549] bg-[#121c2a] px-3.5 py-2.5 text-xs text-[#cbd5e1] leading-relaxed">
        {data.verdict}
      </div>
    </div>
  );
}

export function EvaluateView({ data, compact = false }: { data: EvalResult; compact?: boolean }) {
  const w = 640;
  const h = compact ? 185 : 230;
  const pad = { top: 18, right: 20, bottom: 34, left: 54 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  if (data.isClassification) {
    const cm = data.confusionMatrix ?? { tp: 0, fp: 0, tn: 0, fn: 0 };
    const sx = (v: number) => pad.left + Math.max(0, Math.min(1, v)) * innerW;
    const sy = (v: number) => pad.top + innerH - Math.max(0, Math.min(1, v)) * innerH;
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 font-mono tabular-nums">
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="text-[11px] text-[#98b0c7] font-sans">n prueba</div>
            <div className="text-lg font-semibold text-[#e4edf5] mt-0.5">{data.n}</div>
          </div>
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="text-[11px] text-[#98b0c7] font-sans">Exactitud</div>
            <div className="text-lg font-semibold text-[#6cc9ac] mt-0.5">
              {data.accuracy !== undefined ? `${(data.accuracy * 100).toFixed(1)}%` : '—'}
            </div>
          </div>
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="text-[11px] text-[#98b0c7] font-sans">RMSE (√Brier)</div>
            <div className="text-lg font-semibold text-[#facc15] mt-0.5">{fmt(data.rmse, 5)}</div>
          </div>
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="text-[11px] text-[#98b0c7] font-sans">Brier Score</div>
            <div className="text-lg font-semibold text-[#cbd5e1] mt-0.5">{fmt(data.brierScore, 5)}</div>
          </div>
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="text-[11px] text-[#98b0c7] font-sans">Log-Loss</div>
            <div className="text-lg font-semibold text-[#60a5fa] mt-0.5">{fmt(data.logLoss, 5)}</div>
          </div>
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="text-[11px] text-[#98b0c7] font-sans">Parámetros</div>
            <div className="text-lg font-semibold text-[#e4edf5] mt-0.5">{data.paramCount ?? '—'}</div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {/* Matriz de confusión */}
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3 space-y-2">
            <div className="text-[11px] uppercase tracking-wider text-[#98b0c7]">
              Matriz de confusión (umbral p ≥ 0.5)
            </div>
            <table className="w-full text-xs font-mono tabular-nums border-collapse">
              <thead>
                <tr className="text-[#98b0c7] border-b border-[#243549]">
                  <th className="py-1.5 px-2 text-left font-sans font-medium">Real \ Pred.</th>
                  <th className="py-1.5 px-2 text-center font-sans font-medium">Clase 0</th>
                  <th className="py-1.5 px-2 text-center font-sans font-medium">Clase 1</th>
                </tr>
              </thead>
              <tbody>
                <tr className="border-b border-[#1c2b3d]">
                  <td className="py-2 px-2 text-[#cbd5e1] font-sans font-medium">Real 0</td>
                  <td className="py-2 px-2 text-center rounded bg-[#12332c]/60 text-[#6cc9ac] font-semibold">
                    {cm.tn} <span className="text-[10px] font-normal opacity-80">(VN)</span>
                  </td>
                  <td className="py-2 px-2 text-center text-[#fca5a5]">
                    {cm.fp} <span className="text-[10px] opacity-80">(FP)</span>
                  </td>
                </tr>
                <tr>
                  <td className="py-2 px-2 text-[#cbd5e1] font-sans font-medium">Real 1</td>
                  <td className="py-2 px-2 text-center text-[#fca5a5]">
                    {cm.fn} <span className="text-[10px] opacity-80">(FN)</span>
                  </td>
                  <td className="py-2 px-2 text-center rounded bg-[#12332c]/60 text-[#6cc9ac] font-semibold">
                    {cm.tp} <span className="text-[10px] font-normal opacity-80">(VP)</span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Distribución de probabilidades predichas */}
          <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
            <div className="flex items-center justify-between text-[11px] text-[#98b0c7] mb-1">
              <span>Probabilidad predicha P̂(y=1|x) vs. clase real</span>
              <span className="font-mono text-[#facc15]">┆ Umbral 0.50</span>
            </div>
            <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
              {[0, 0.5, 1].map((t) => (
                <g key={t}>
                  <line x1={pad.left} y1={sy(t)} x2={w - pad.right} y2={sy(t)} stroke="#1e2d42" strokeWidth="1" />
                  <text x={pad.left - 8} y={sy(t) + 3} fill="#8fa8c1" fontSize="10" textAnchor="end" fontFamily="monospace">
                    {t.toFixed(1)}
                  </text>
                </g>
              ))}
              <line x1={sx(0.5)} y1={pad.top} x2={sx(0.5)} y2={pad.top + innerH} stroke="#facc15" strokeWidth="1.4" strokeDasharray="4 3" />
              {data.points.map((pt, i) => {
                const jitter = ((i * 19) % 11 - 5) * 0.012;
                const yVal = Math.max(0.03, Math.min(0.97, pt.actual === 1 ? 0.88 + jitter : 0.12 + jitter));
                const ok = (pt.predicted >= 0.5 ? 1 : 0) === (pt.actual >= 0.5 ? 1 : 0);
                return (
                  <circle key={i} cx={sx(pt.predicted)} cy={sy(yVal)} r="3.4" fill={ok ? '#6cc9ac' : '#f87171'} fillOpacity="0.72" />
                );
              })}
              <text x={pad.left + innerW / 2} y={h - 6} fill="#98b0c7" fontSize="10" textAnchor="middle">
                Probabilidad predicha P̂({data.yCol} = 1)
              </text>
            </svg>
          </div>
        </div>

        <div className="rounded-lg border border-[#243549] bg-[#121c2a] px-3.5 py-2.5 text-xs text-[#cbd5e1] leading-relaxed">
          {data.summary}
        </div>
      </div>
    );
  }

  const vals = data.points.flatMap((p) => [p.actual, p.predicted]);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(1e-6, maxV - minV);
  const lo = minV - span * 0.06;
  const hi = maxV + span * 0.06;
  const sx = (v: number) => pad.left + ((v - lo) / (hi - lo)) * innerW;
  const sy = (v: number) => pad.top + innerH - ((v - lo) / (hi - lo)) * innerH;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 font-mono tabular-nums">
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
          <div className="text-[11px] text-[#98b0c7] font-sans">n evaluación</div>
          <div className="text-lg font-semibold text-[#e4edf5] mt-0.5">{data.n}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
          <div className="text-[11px] text-[#98b0c7] font-sans">RMSE</div>
          <div className="text-lg font-semibold text-[#facc15] mt-0.5">{fmt(data.rmse, 6)}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
          <div className="text-[11px] text-[#98b0c7] font-sans">MAE</div>
          <div className="text-lg font-semibold text-[#6cc9ac] mt-0.5">{fmt(data.mae, 6)}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
          <div className="text-[11px] text-[#98b0c7] font-sans">R² prueba</div>
          <div className="text-lg font-semibold text-[#6cc9ac] mt-0.5">{fmt(data.r2Oos, 4)}</div>
        </div>
      </div>

      <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
        <div className="flex items-center justify-between text-[11px] text-[#98b0c7] mb-2">
          <span>Observado vs Predicho · {data.modelLabel} ({data.modelKind})</span>
          <span className="font-mono text-[#facc15]">— Identidad y = x</span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const y = pad.top + innerH * (1 - t);
            const v = lo + (hi - lo) * t;
            return (
              <g key={t}>
                <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#1e2d42" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3} fill="#8fa8c1" fontSize="10" textAnchor="end" fontFamily="monospace">
                  {v.toFixed(2)}
                </text>
              </g>
            );
          })}
          <line x1={sx(lo)} y1={sy(lo)} x2={sx(hi)} y2={sy(hi)} stroke="#facc15" strokeWidth="1.5" strokeDasharray="5 4" />
          {data.points.map((pt, i) => (
            <circle key={i} cx={sx(pt.actual)} cy={sy(pt.predicted)} r="3" fill="#6cc9ac" fillOpacity="0.72" />
          ))}
          <text x={pad.left + innerW / 2} y={h - 6} fill="#98b0c7" fontSize="10" textAnchor="middle">
            Observado ({data.yCol})
          </text>
        </svg>
      </div>

      <div className="rounded-lg border border-[#243549] bg-[#121c2a] px-3.5 py-2.5 text-xs text-[#cbd5e1] leading-relaxed">
        {data.summary}
      </div>
    </div>
  );
}
