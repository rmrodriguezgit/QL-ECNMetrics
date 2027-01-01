import { RLAction, RLTabularResult } from '../engine/rlTabular';

function fmtPct(v: number): string {
  if (!Number.isFinite(v)) return '—';
  return `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`;
}

function actionBadge(action: RLAction) {
  if (action === 1) return 'bg-[#12332c] text-[#6cc9ac] border-[#266152]';
  if (action === -1) return 'bg-[#36201a] text-[#fca5a5] border-[#7a372a]';
  return 'bg-[#1c2838] text-[#cbd5e1] border-[#354c66]';
}

export function RLTabularView({ data, compact = false }: { data: RLTabularResult; compact?: boolean }) {
  const { equityCurve } = data;
  const w = 640;
  const h = compact ? 185 : 230;
  const pad = { top: 18, right: 20, bottom: 32, left: 54 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const vals = equityCurve.flatMap((p) => [p.agentEquity, p.bhEquity]);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(1e-4, maxV - minV);
  const lo = minV - span * 0.06;
  const hi = maxV + span * 0.06;
  const sx = (i: number) => pad.left + (i / Math.max(1, equityCurve.length - 1)) * innerW;
  const sy = (v: number) => pad.top + innerH - ((v - lo) / (hi - lo)) * innerH;

  // Downsample SVG path for very large series (> 400 pts) while preserving endpoints
  const stride = Math.max(1, Math.floor(equityCurve.length / 320));
  const sampled = equityCurve.filter((_, i) => i % stride === 0 || i === equityCurve.length - 1);
  const agentPath = sampled.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.step).toFixed(1)},${sy(p.agentEquity).toFixed(1)}`).join(' ');
  const bhPath = sampled.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.step).toFixed(1)},${sy(p.bhEquity).toFixed(1)}`).join(' ');

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5 font-mono tabular-nums">
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Agente ({data.methodLabel})</div>
          <div className={`text-sm font-semibold mt-0.5 ${data.agentTotalReturnPct >= 0 ? 'text-[#6cc9ac]' : 'text-[#fca5a5]'}`}>
            {fmtPct(data.agentTotalReturnPct)}
          </div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Comprar y mantener</div>
          <div className={`text-sm font-semibold mt-0.5 ${data.bhTotalReturnPct >= 0 ? 'text-[#6cc9ac]' : 'text-[#fca5a5]'}`}>
            {fmtPct(data.bhTotalReturnPct)}
          </div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Sharpe prueba</div>
          <div className="text-sm font-semibold text-[#facc15] mt-0.5">{data.agentSharpe.toFixed(2)}</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Max Drawdown</div>
          <div className="text-sm font-semibold text-[#fca5a5] mt-0.5">{data.agentMaxDdPct.toFixed(1)}%</div>
        </div>
        <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-2.5">
          <div className="text-[11px] text-[#98b0c7] font-sans">Cambios ({data.costBps} pb)</div>
          <div className="text-sm font-semibold text-[#e4edf5] mt-0.5">{data.positionChanges}</div>
        </div>
      </div>

      {/* Equity Curve */}
      <div className="rounded-lg border border-[#243549] bg-[#0f1722] p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#98b0c7] mb-2">
          <span>Curva de capital fuera de muestra (base 100 · {data.nTest} sesiones de prueba)</span>
          <span className="flex items-center gap-3 font-mono">
            <span className="text-[#6cc9ac]">— {data.methodLabel}</span>
            <span className="text-[#94a3b8]">-- Comprar y mantener</span>
          </span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const y = pad.top + innerH * (1 - t);
            const v = lo + (hi - lo) * t;
            return (
              <g key={t}>
                <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#1e2d42" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3} fill="#8fa8c1" fontSize="10" textAnchor="end" fontFamily="monospace">
                  {v.toFixed(0)}
                </text>
              </g>
            );
          })}
          <path d={bhPath} fill="none" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 3" />
          <path d={agentPath} fill="none" stroke="#6cc9ac" strokeWidth="2" />
          <text x={pad.left + innerW / 2} y={h - 6} fill="#98b0c7" fontSize="10" textAnchor="middle">
            Sesiones de prueba (train {Math.round(data.trainFraction * 100)}% / test {Math.round((1 - data.trainFraction) * 100)}%)
          </text>
        </svg>
      </div>

      {/* Position exposure bar */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px] text-[#98b0c7]">
          <span>Distribución de posiciones en prueba</span>
          <span className="font-mono tabular-nums">
            Short {data.pctShort.toFixed(1)}% · Efectivo {data.pctCash.toFixed(1)}% · Long {data.pctLong.toFixed(1)}%
          </span>
        </div>
        <div className="h-2.5 w-full rounded-full overflow-hidden flex bg-[#1c2b3d]">
          <div style={{ width: `${data.pctShort}%` }} className="bg-[#f87171]" />
          <div style={{ width: `${data.pctCash}%` }} className="bg-[#64748b]" />
          <div style={{ width: `${data.pctLong}%` }} className="bg-[#6cc9ac]" />
        </div>
      </div>

      {/* Q-table and learned policy */}
      <div className="space-y-1.5">
        <div className="text-[11px] uppercase tracking-wider text-[#98b0c7]">
          Tabla de valores Q y política aprendida (estado: {data.stateCol} × posición)
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse font-mono tabular-nums">
            <thead>
              <tr className="border-b border-[#243549] text-[#98b0c7]">
                <th className="py-2 pr-3 text-left font-sans font-medium">Estado ({data.stateCol})</th>
                <th className="py-2 px-2 text-left font-sans font-medium">Posición actual</th>
                <th className="py-2 px-2 text-right font-sans font-medium">Q(Short)</th>
                <th className="py-2 px-2 text-right font-sans font-medium">Q(Efectivo)</th>
                <th className="py-2 px-2 text-right font-sans font-medium">Q(Long)</th>
                <th className="py-2 pl-2 text-left font-sans font-medium">Política</th>
              </tr>
            </thead>
            <tbody>
              {data.qTable.map((row, idx) => (
                <tr key={idx} className="border-b border-[#1c2b3d] hover:bg-[#172334]/60">
                  <td className="py-1.5 pr-3 text-left font-sans text-[#e4edf5] whitespace-nowrap">{row.stateLabel}</td>
                  <td className="py-1.5 px-2 text-left font-sans text-[#98b0c7] whitespace-nowrap">{row.currentPosLabel}</td>
                  <td className={`py-1.5 px-2 text-right ${row.bestAction === -1 ? 'text-[#fca5a5] font-semibold' : 'text-[#98b0c7]'}`}>{row.qShort.toFixed(5)}</td>
                  <td className={`py-1.5 px-2 text-right ${row.bestAction === 0 ? 'text-[#e4edf5] font-semibold' : 'text-[#98b0c7]'}`}>{row.qCash.toFixed(5)}</td>
                  <td className={`py-1.5 px-2 text-right ${row.bestAction === 1 ? 'text-[#6cc9ac] font-semibold' : 'text-[#98b0c7]'}`}>{row.qLong.toFixed(5)}</td>
                  <td className="py-1.5 pl-2 text-left font-sans">
                    <span className={`inline-block px-2 py-0.5 rounded border text-[11px] font-medium ${actionBadge(row.bestAction)}`}>
                      {row.bestActionLabel}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="rounded-lg border border-[#243549] bg-[#121c2a] px-3.5 py-2.5 text-xs text-[#cbd5e1] leading-relaxed">
        {data.summary}
      </div>
    </div>
  );
}
