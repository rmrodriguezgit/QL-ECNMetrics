import {
  AuctionResult,
  BertrandResult,
  CournotResult,
  GameTheoryResult,
  getGameTheoryModelMeta,
  Nash2x2Result,
  RepeatedPDResult,
  ReplicatorResult,
  ShapleyResult,
  StackelbergResult,
  ZeroSumResult,
} from '../engine/gameTheory';

function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const clean = Math.abs(v) < 1e-9 ? 0 : v;
  return Number(clean.toFixed(digits)).toString();
}

function ticks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return [min || 0];
  return Array.from({ length: count }, (_, i) => min + (i / (count - 1)) * (max - min));
}

function SummaryBox({ label, value, sub, color = 'emerald' }: { label: string; value: string; sub?: string; color?: 'emerald' | 'yellow' | 'blue' | 'slate' }) {
  const cls =
    color === 'yellow'
      ? 'text-[#facc15] print:text-[#854d0e]'
      : color === 'blue'
        ? 'text-[#7db8ff] print:text-[#1d4ed8]'
        : color === 'slate'
          ? 'text-[#e4edf5] print:text-[#0f172a]'
          : 'text-[#6cc9ac] print:text-[#0f766e]';
  return (
    <div className="rounded-lg border border-[#243549] bg-[#101a28] px-3 py-2.5 space-y-0.5 print:bg-white print:border-[#cbd5e1]">
      <div className="text-[10px] text-[#8fa8c1]">{label}</div>
      <div className={`text-sm font-semibold font-mono tabular-nums ${cls}`}>{value}</div>
      {sub && <div className="text-[10px] text-[#7fa0be] font-mono tabular-nums">{sub}</div>}
    </div>
  );
}

function ChartFrame({ title, legend, children }: { title: string; legend?: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-[#243549] bg-[#0d1520] overflow-hidden print:bg-white print:border-[#cbd5e1]">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-[#1c2b3d] text-xs print:border-[#cbd5e1]">
        <span className="font-semibold text-[#e4edf5] print:text-[#0f172a]">{title}</span>
        {legend && <span className="text-[10px] text-[#98b0c7] font-mono print:text-[#475569]">{legend}</span>}
      </div>
      {children}
    </div>
  );
}

// -------- 1. Nash 2x2 View --------

function NashBestResponseSVG({ data }: { data: Nash2x2Result }) {
  const w = 420;
  const h = 230;
  const pad = { top: 20, right: 24, bottom: 38, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const sx = (q: number) => pad.left + q * pw; // x-axis = q = P(J2 plays c0)
  const sy = (p: number) => pad.top + (1 - p) * ph; // y-axis = p = P(J1 plays r0)

  const { u1, u2 } = data;
  // Build BR1(q): p in [0,1] for each q
  const br1Points = (q: number): number[] => {
    const e0 = q * u1[0][0] + (1 - q) * u1[0][1];
    const e1 = q * u1[1][0] + (1 - q) * u1[1][1];
    if (Math.abs(e0 - e1) < 1e-7) return [0, 1];
    return e0 > e1 ? [1] : [0];
  };
  const br2Points = (p: number): number[] => {
    const e0 = p * u2[0][0] + (1 - p) * u2[1][0];
    const e1 = p * u2[0][1] + (1 - p) * u2[1][1];
    if (Math.abs(e0 - e1) < 1e-7) return [0, 1];
    return e0 > e1 ? [1] : [0];
  };

  // Construct polylines finely over q / p
  const buildBR1Path = () => {
    const denQ = u1[0][0] - u1[0][1] - u1[1][0] + u1[1][1];
    const qStar = Math.abs(denQ) > 1e-9 ? (u1[1][1] - u1[0][1]) / denQ : null;
    if (qStar !== null && qStar > 0 && qStar < 1) {
      const pLeft = br1Points(qStar / 2)[0];
      const pRight = br1Points((qStar + 1) / 2)[0];
      return `M${sx(0)},${sy(pLeft)} L${sx(qStar)},${sy(pLeft)} L${sx(qStar)},${sy(pRight)} L${sx(1)},${sy(pRight)}`;
    }
    const pMid = br1Points(0.5)[0];
    return `M${sx(0)},${sy(pMid)} L${sx(1)},${sy(pMid)}`;
  };

  const buildBR2Path = () => {
    const denP = u2[0][0] - u2[1][0] - u2[0][1] + u2[1][1];
    const pStar = Math.abs(denP) > 1e-9 ? (u2[1][1] - u2[1][0]) / denP : null;
    if (pStar !== null && pStar > 0 && pStar < 1) {
      const qBot = br2Points(pStar / 2)[0];
      const qTop = br2Points((pStar + 1) / 2)[0];
      return `M${sx(qBot)},${sy(0)} L${sx(qBot)},${sy(pStar)} L${sx(qTop)},${sy(pStar)} L${sx(qTop)},${sy(1)}`;
    }
    const qMid = br2Points(0.5)[0];
    return `M${sx(qMid)},${sy(0)} L${sx(qMid)},${sy(1)}`;
  };

  return (
    <ChartFrame title="Correspondencias de Mejor Respuesta (BR₁ vs BR₂)" legend="Verde: BR₁(q) · Ámbar: BR₂(p)">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={sx(t)} x2={sx(t)} y1={pad.top} y2={pad.top + ph} stroke="#1a2738" />
            <line x1={pad.left} x2={pad.left + pw} y1={sy(t)} y2={sy(t)} stroke="#1a2738" />
            <text x={sx(t)} y={pad.top + ph + 14} textAnchor="middle" fill="#89a3bc" fontSize="9" className="font-mono">{t}</text>
            <text x={pad.left - 8} y={sy(t) + 3} textAnchor="end" fill="#89a3bc" fontSize="9" className="font-mono">{t}</text>
          </g>
        ))}
        <path d={buildBR1Path()} fill="none" stroke="#6cc9ac" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
        <path d={buildBR2Path()} fill="none" stroke="#facc15" strokeWidth="2.5" strokeDasharray="6 3" strokeLinecap="round" strokeLinejoin="round" />
        {data.pureEquilibria.map((eq) => (
          <circle
            key={eq.label}
            cx={sx(eq.j === 0 ? 1 : 0)}
            cy={sy(eq.i === 0 ? 1 : 0)}
            r="7"
            fill="#ffffff"
            stroke="#0d141e"
            strokeWidth="2"
          />
        ))}
        {data.mixedEquilibrium.exists && data.mixedEquilibrium.p !== null && data.mixedEquilibrium.q !== null && (
          <g>
            <circle cx={sx(data.mixedEquilibrium.q)} cy={sy(data.mixedEquilibrium.p)} r="6.5" fill="#60a5fa" stroke="#ffffff" strokeWidth="1.5" />
            <text
              x={sx(data.mixedEquilibrium.q) + 9}
              y={sy(data.mixedEquilibrium.p) - 6}
              fill="#7db8ff"
              fontSize="9"
              className="font-mono print:fill-[#1d4ed8]"
            >
              ({fmt(data.mixedEquilibrium.q, 2)}, {fmt(data.mixedEquilibrium.p, 2)})
            </text>
          </g>
        )}
        <text x={pad.left + pw / 2} y={h - 7} textAnchor="middle" fill="#98b0c7" fontSize="10">
          q = P(J2 juega {data.cLabels[0]})
        </text>
        <text x={14} y={pad.top + ph / 2} textAnchor="middle" fill="#98b0c7" fontSize="10" transform={`rotate(-90 14 ${pad.top + ph / 2})`}>
          p = P(J1 juega {data.rLabels[0]})
        </text>
      </svg>
    </ChartFrame>
  );
}

function Nash2x2View({ data, compact }: { data: Nash2x2Result; compact?: boolean }) {
  return (
    <div className="space-y-4">
      <div className="overflow-x-auto rounded-lg border border-[#243549] bg-[#0e1622] print:bg-white print:border-[#cbd5e1]">
        <table className="w-full text-xs border-collapse font-mono tabular-nums">
          <thead>
            <tr className="border-b border-[#1f3145] bg-[#121e2e] text-[#8fa8c1] print:bg-[#f1f5f9] print:text-[#334155]">
              <th className="py-2 px-3 text-left font-sans">J1 \ J2</th>
              {data.cLabels.map((c) => (
                <th key={c} className="py-2 px-3 text-center font-semibold text-[#facc15] print:text-[#854d0e]">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[0, 1].map((i) => (
              <tr key={i} className="border-b border-[#182536] last:border-b-0">
                <td className="py-2.5 px-3 font-sans font-semibold text-[#6cc9ac] print:text-[#0f766e]">
                  {data.rLabels[i]}
                </td>
                {[0, 1].map((j) => {
                  const isNE = data.pureEquilibria.some((e) => e.i === i && e.j === j);
                  const isPO = data.paretoOptimal.some((p) => p.i === i && p.j === j);
                  return (
                    <td
                      key={j}
                      className={`py-2.5 px-3 text-center border-l border-[#182536] ${
                        isNE ? 'bg-[#12332c]/70 print:bg-[#dcfce7]' : ''
                      }`}
                    >
                      <div className="text-sm font-bold text-[#f1f5f9] print:text-[#0f172a]">
                        <span className="text-[#6cc9ac] print:text-[#0f766e]">{fmt(data.u1[i][j], 2)}</span>
                        <span className="text-[#6e88a1] mx-1">,</span>
                        <span className="text-[#facc15] print:text-[#854d0e]">{fmt(data.u2[i][j], 2)}</span>
                      </div>
                      <div className="flex items-center justify-center gap-1.5 mt-1 font-sans text-[9px]">
                        {isNE && <span className="px-1.5 py-0.5 rounded bg-[#1b4d40] text-[#6cc9ac] font-semibold">Nash</span>}
                        {isPO && <span className="px-1.5 py-0.5 rounded bg-[#1e2d42] text-[#7db8ff]">Pareto</span>}
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <SummaryBox
          label="Equilibrios puros"
          value={String(data.pureEquilibria.length)}
          sub={data.pureEquilibria.map((e) => e.label).join(' · ') || 'Ninguno'}
          color="emerald"
        />
        <SummaryBox
          label="Equilibrio mixto (p*, q*)"
          value={data.mixedEquilibrium.exists ? `(${fmt(data.mixedEquilibrium.p, 2)}, ${fmt(data.mixedEquilibrium.q, 2)})` : 'N/A'}
          sub={data.mixedEquilibrium.exists ? `E[u]=(${fmt(data.mixedEquilibrium.eu1, 2)}, ${fmt(data.mixedEquilibrium.eu2, 2)})` : 'Fuera de (0,1)'}
          color="blue"
        />
        <SummaryBox label="Maximin J1" value={fmt(data.maximinJ1, 2)} sub="Valor de seguridad" color="slate" />
        <SummaryBox label="Maximin J2" value={fmt(data.maximinJ2, 2)} sub="Valor de seguridad" color="yellow" />
      </div>

      {!compact && <NashBestResponseSVG data={data} />}

      {(data.dominatedJ1.length > 0 || data.dominatedJ2.length > 0) && (
        <div className="rounded-md border border-[#243549] bg-[#101a28] px-3 py-2 text-[11px] text-[#cbd5e1] space-y-0.5 print:bg-[#f8fafc] print:text-[#1e293b]">
          {data.dominatedJ1.length > 0 && <div><strong className="text-[#6cc9ac]">Dominadas J1:</strong> {data.dominatedJ1.join(', ')}</div>}
          {data.dominatedJ2.length > 0 && <div><strong className="text-[#facc15]">Dominadas J2:</strong> {data.dominatedJ2.join(', ')}</div>}
        </div>
      )}
    </div>
  );
}

// -------- 2 & 3. Cournot & Stackelberg View --------

function ReactionCurveSVG({
  a,
  b,
  c1,
  c2,
  eqQ1,
  eqQ2,
  cournotQ1,
  cournotQ2,
  isStackelberg,
  leaderPi,
}: {
  a: number;
  b: number;
  c1: number;
  c2: number;
  eqQ1: number;
  eqQ2: number;
  cournotQ1?: number;
  cournotQ2?: number;
  isStackelberg?: boolean;
  leaderPi?: number;
}) {
  const w = 520;
  const h = 250;
  const pad = { top: 20, right: 24, bottom: 38, left: 52 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const qMax = Math.max(10, (a - Math.min(c1, c2)) / b, eqQ1 * 1.25, eqQ2 * 1.25) * 1.05;
  const sx = (q1: number) => pad.left + (q1 / qMax) * pw;
  const sy = (q2: number) => pad.top + ph - (q2 / qMax) * ph;

  // R1(q2): q1 = (a - c1 - b*q2)/(2b) => intercepts q2=0 -> q1=(a-c1)/(2b), q1=0 -> q2=(a-c1)/b
  const r1x0 = Math.max(0, (a - c1) / (2 * b));
  const r1y0 = Math.max(0, (a - c1) / b);
  // R2(q1): q2 = (a - c2 - b*q1)/(2b) => intercepts q1=0 -> q2=(a-c2)/(2b), q2=0 -> q1=(a-c2)/b
  const r2y0 = Math.max(0, (a - c2) / (2 * b));
  const r2x0 = Math.max(0, (a - c2) / b);

  // Leader isoprofit curve for Stackelberg: q2 = (a - c1 - b*q1) - pi1 / (b*q1)
  let isoPath = '';
  if (isStackelberg && leaderPi !== undefined && leaderPi > 0) {
    const pts: string[] = [];
    for (let i = 4; i <= 100; i++) {
      const q1 = (i / 100) * qMax;
      const q2 = (a - c1 - b * q1) / b - leaderPi / (b * q1);
      if (q2 >= 0 && q2 <= qMax) {
        pts.push(`${pts.length === 0 ? 'M' : 'L'}${sx(q1).toFixed(1)},${sy(q2).toFixed(1)}`);
      }
    }
    isoPath = pts.join(' ');
  }

  return (
    <ChartFrame
      title={isStackelberg ? 'Inducción hacia atrás: Stackelberg vs Cournot' : 'Funciones de Mejor Respuesta (Cournot)'}
      legend={isStackelberg ? 'Ámbar: R₂(q₁) · Azul: Isobeneficio líder · Blanco: SPNE' : 'Verde: R₁(q₂) · Ámbar: R₂(q₁) · Blanco: Nash'}
    >
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
        {ticks(0, qMax, 5).map((t, i) => (
          <g key={i}>
            <line x1={sx(t)} x2={sx(t)} y1={pad.top} y2={pad.top + ph} stroke="#1a2738" />
            <line x1={pad.left} x2={pad.left + pw} y1={sy(t)} y2={sy(t)} stroke="#1a2738" />
            <text x={sx(t)} y={pad.top + ph + 14} textAnchor="middle" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(t, 1)}</text>
            <text x={pad.left - 8} y={sy(t) + 3} textAnchor="end" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(t, 1)}</text>
          </g>
        ))}

        {/* R1(q2) */}
        <line x1={sx(r1x0)} y1={sy(0)} x2={sx(0)} y2={sy(r1y0)} stroke="#6cc9ac" strokeWidth="2.2" strokeOpacity={isStackelberg ? 0.45 : 1} strokeDasharray={isStackelberg ? '4 4' : undefined} />
        {/* R2(q1) */}
        <line x1={sx(0)} y1={sy(r2y0)} x2={sx(r2x0)} y2={sy(0)} stroke="#facc15" strokeWidth="2.5" />
        {/* Iso-profit tangent */}
        {isoPath && <path d={isoPath} fill="none" stroke="#60a5fa" strokeWidth="1.8" strokeDasharray="5 3" />}

        {/* Cournot benchmark on Stackelberg chart */}
        {isStackelberg && cournotQ1 !== undefined && cournotQ2 !== undefined && (
          <g>
            <circle cx={sx(cournotQ1)} cy={sy(cournotQ2)} r="5" fill="#6cc9ac" stroke="#0d141e" strokeWidth="1.5" />
            <text x={sx(cournotQ1) - 6} y={sy(cournotQ2) - 8} textAnchor="end" fill="#6cc9ac" fontSize="9" className="font-mono print:fill-[#0f766e]">
              Cournot
            </text>
          </g>
        )}

        {/* Active Equilibrium */}
        <circle cx={sx(eqQ1)} cy={sy(eqQ2)} r="6.5" fill="#ffffff" stroke="#0d141e" strokeWidth="1.8" />
        <text x={sx(eqQ1) + 9} y={sy(eqQ2) - 7} fill="#f8fafc" fontSize="9.5" fontWeight="700" className="font-mono print:fill-[#0f172a]">
          ({fmt(eqQ1, 1)}, {fmt(eqQ2, 1)})
        </text>

        <text x={pad.left + pw / 2} y={h - 7} textAnchor="middle" fill="#98b0c7" fontSize="10">
          Cantidad Empresa 1 (q₁{isStackelberg ? ' · Líder' : ''})
        </text>
        <text x={15} y={pad.top + ph / 2} textAnchor="middle" fill="#98b0c7" fontSize="10" transform={`rotate(-90 15 ${pad.top + ph / 2})`}>
          Cantidad Empresa 2 (q₂{isStackelberg ? ' · Seguidora' : ''})
        </text>
      </svg>
    </ChartFrame>
  );
}

function OligopolyTable({ rows }: { rows: CournotResult['comparison'] }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-[#243549] bg-[#0e1622] print:bg-white print:border-[#cbd5e1]">
      <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
        <thead className="bg-[#121e2e] text-[#8fa8c1] border-b border-[#1f3145] print:bg-[#f1f5f9] print:text-[#334155]">
          <tr>
            <th className="py-1.5 px-2.5 text-left font-sans">Régimen</th>
            <th className="py-1.5 px-2 text-right">q₁</th>
            <th className="py-1.5 px-2 text-right">q₂</th>
            <th className="py-1.5 px-2 text-right">Q</th>
            <th className="py-1.5 px-2 text-right">P</th>
            <th className="py-1.5 px-2 text-right">π₁</th>
            <th className="py-1.5 px-2 text-right">π₂</th>
            <th className="py-1.5 px-2 text-right">EC</th>
            <th className="py-1.5 px-2.5 text-right">Bienestar</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[#182536] print:divide-[#e2e8f0]">
          {rows.map((r) => (
            <tr key={r.regime} className={r.regime.includes('Nash') || r.regime.includes('SPNE') ? 'bg-[#12332c]/45 font-semibold print:bg-[#dcfce7]' : ''}>
              <td className="py-1.5 px-2.5 text-left font-sans text-[#e4edf5] print:text-[#0f172a]">{r.regime}</td>
              <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmt(r.q1, 2)}</td>
              <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmt(r.q2, 2)}</td>
              <td className="py-1.5 px-2 text-right text-[#7db8ff] print:text-[#1d4ed8]">{fmt(r.qTotal, 2)}</td>
              <td className="py-1.5 px-2 text-right text-[#facc15] print:text-[#854d0e]">{fmt(r.price, 2)}</td>
              <td className="py-1.5 px-2 text-right text-[#6cc9ac] print:text-[#0f766e]">{fmt(r.pi1, 1)}</td>
              <td className="py-1.5 px-2 text-right text-[#6cc9ac] print:text-[#0f766e]">{fmt(r.pi2, 1)}</td>
              <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmt(r.consumerSurplus, 1)}</td>
              <td className="py-1.5 px-2.5 text-right text-[#e4edf5] print:text-[#0f172a]">{fmt(r.totalWelfare, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function CournotView({ data, compact }: { data: CournotResult; compact?: boolean }) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <SummaryBox label="Producción (q₁*, q₂*)" value={`(${fmt(data.q1, 2)}, ${fmt(data.q2, 2)})`} sub={`Q* = ${fmt(data.qTotal, 2)}`} color="emerald" />
        <SummaryBox label="Precio P*" value={fmt(data.price, 2)} sub={`Lerner = ${(data.lernerIndex * 100).toFixed(1)}%`} color="yellow" />
        <SummaryBox label="Beneficios (π₁*, π₂*)" value={`${fmt(data.pi1, 1)} / ${fmt(data.pi2, 1)}`} sub={`Total: ${fmt(data.pi1 + data.pi2, 1)}`} color="blue" />
        <SummaryBox label="Pérdida irrecup. (DWL)" value={fmt(data.dwl, 1)} sub={`EC = ${fmt(data.consumerSurplus, 1)}`} color="slate" />
      </div>
      {!compact && <ReactionCurveSVG a={data.a} b={data.b} c1={data.c1} c2={data.c2} eqQ1={data.q1} eqQ2={data.q2} />}
      {!compact && <OligopolyTable rows={data.comparison} />}
    </div>
  );
}

function StackelbergView({ data, compact }: { data: StackelbergResult; compact?: boolean }) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <SummaryBox label="Líder q₁ˢ / Seguidora q₂ˢ" value={`${fmt(data.q1, 2)} / ${fmt(data.q2, 2)}`} sub={`Qˢ = ${fmt(data.qTotal, 2)}`} color="emerald" />
        <SummaryBox label="Precio Pˢ" value={fmt(data.price, 2)} sub={`vs Cournot ${fmt(data.a - data.b * (data.cournotQ1 + data.cournotQ2), 2)}`} color="yellow" />
        <SummaryBox label="Ventaja 1er jugador (Δπ₁)" value={`${data.leaderAdvantage >= 0 ? '+' : ''}${fmt(data.leaderAdvantage, 1)}`} sub={`π₁ˢ = ${fmt(data.pi1, 1)}`} color="blue" />
        <SummaryBox label="Variación seguidora (Δπ₂)" value={`${data.followerDelta >= 0 ? '+' : ''}${fmt(data.followerDelta, 1)}`} sub={`π₂ˢ = ${fmt(data.pi2, 1)}`} color="slate" />
      </div>
      {!compact && (
        <ReactionCurveSVG
          a={data.a}
          b={data.b}
          c1={data.c1}
          c2={data.c2}
          eqQ1={data.q1}
          eqQ2={data.q2}
          cournotQ1={data.cournotQ1}
          cournotQ2={data.cournotQ2}
          isStackelberg
          leaderPi={data.pi1}
        />
      )}
      {!compact && <OligopolyTable rows={data.comparison} />}
    </div>
  );
}

// -------- 4. Bertrand View --------

function BertrandView({ data, compact }: { data: BertrandResult; compact?: boolean }) {
  const w = 500;
  const h = 230;
  const pad = { top: 20, right: 24, bottom: 38, left: 52 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const pMax =
    data.mode === 'differentiated'
      ? Math.max(data.p1, data.p2, data.monopolyP1 ?? 0, data.monopolyP2 ?? 0) * 1.25
      : Math.max(data.p1 * 1.6, 40);
  const sx = (x: number) => pad.left + (x / pMax) * pw;
  const sy = (y: number) => pad.top + ph - (y / pMax) * ph;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <SummaryBox label="Precios (p₁*, p₂*)" value={`${fmt(data.p1, 2)} / ${fmt(data.p2, 2)}`} sub={data.mode === 'homogeneous' ? 'Homogéneo' : 'Diferenciado'} color="yellow" />
        <SummaryBox label="Cantidades (q₁*, q₂*)" value={`${fmt(data.q1, 2)} / ${fmt(data.q2, 2)}`} sub={`Total: ${fmt(data.q1 + data.q2, 2)}`} color="blue" />
        <SummaryBox label="Beneficios (π₁*, π₂*)" value={`${fmt(data.pi1, 1)} / ${fmt(data.pi2, 1)}`} color="emerald" />
        <SummaryBox label="Índice de Lerner (L₁, L₂)" value={`${(data.lerner1 * 100).toFixed(1)}% / ${(data.lerner2 * 100).toFixed(1)}%`} color="slate" />
      </div>

      {!compact && data.mode === 'differentiated' && (
        <ChartFrame title="Mejores Respuestas en Precios (Bertrand Diferenciado)" legend="Verde: R₁(p₂) · Ámbar: R₂(p₁) · Azul: Monopolio conjunto">
          <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
            {ticks(0, pMax, 5).map((t, i) => (
              <g key={i}>
                <line x1={sx(t)} x2={sx(t)} y1={pad.top} y2={pad.top + ph} stroke="#1a2738" />
                <line x1={pad.left} x2={pad.left + pw} y1={sy(t)} y2={sy(t)} stroke="#1a2738" />
                <text x={sx(t)} y={pad.top + ph + 14} textAnchor="middle" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(t, 1)}</text>
                <text x={pad.left - 8} y={sy(t) + 3} textAnchor="end" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(t, 1)}</text>
              </g>
            ))}
            {/* R1(p2): p1 = (a + b*c1 + d*p2) / (2b) */}
            <line
              x1={sx((data.a + data.b * data.c1) / (2 * data.b))}
              y1={sy(0)}
              x2={sx((data.a + data.b * data.c1 + data.d * pMax) / (2 * data.b))}
              y2={sy(pMax)}
              stroke="#6cc9ac"
              strokeWidth="2.4"
            />
            {/* R2(p1): p2 = (a + b*c2 + d*p1) / (2b) */}
            <line
              x1={sx(0)}
              y1={sy((data.a + data.b * data.c2) / (2 * data.b))}
              x2={sx(pMax)}
              y2={sy((data.a + data.b * data.c2 + data.d * pMax) / (2 * data.b))}
              stroke="#facc15"
              strokeWidth="2.4"
            />
            {data.monopolyP1 !== null && data.monopolyP2 !== null && (
              <g>
                <circle cx={sx(data.monopolyP1)} cy={sy(data.monopolyP2)} r="5.5" fill="#60a5fa" stroke="#0d141e" strokeWidth="1.5" />
                <text x={sx(data.monopolyP1) + 7} y={sy(data.monopolyP2) + 3} fill="#7db8ff" fontSize="9" className="font-mono print:fill-[#1d4ed8]">Cártel</text>
              </g>
            )}
            <circle cx={sx(data.p1)} cy={sy(data.p2)} r="6.5" fill="#ffffff" stroke="#0d141e" strokeWidth="1.8" />
            <text x={sx(data.p1) + 8} y={sy(data.p2) + 12} fill="#f8fafc" fontSize="9.5" fontWeight="700" className="font-mono print:fill-[#0f172a]">
              ({fmt(data.p1, 1)}, {fmt(data.p2, 1)})
            </text>
            <text x={pad.left + pw / 2} y={h - 7} textAnchor="middle" fill="#98b0c7" fontSize="10">Precio Empresa 1 (p₁)</text>
            <text x={15} y={pad.top + ph / 2} textAnchor="middle" fill="#98b0c7" fontSize="10" transform={`rotate(-90 15 ${pad.top + ph / 2})`}>Precio Empresa 2 (p₂)</text>
          </svg>
        </ChartFrame>
      )}
    </div>
  );
}

// -------- 5. Zero-Sum / Minimax View --------

function ZeroSumView({ data, compact }: { data: ZeroSumResult; compact?: boolean }) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <SummaryBox label="Valor del juego v*" value={fmt(data.value, 3)} sub={data.method.split('(')[0].trim()} color="emerald" />
        <SummaryBox label="Maximin (v̲)" value={fmt(data.maximin, 3)} color="blue" />
        <SummaryBox label="Minimax (v‾)" value={fmt(data.minimax, 3)} color="yellow" />
        <SummaryBox label="Punto de silla" value={data.saddlePoints.length > 0 ? 'Sí (puro)' : 'No (mixto)'} sub={`Gap = ${fmt(data.dualityGap, 4)}`} color="slate" />
      </div>

      <div className="overflow-x-auto rounded-lg border border-[#243549] bg-[#0e1622] print:bg-white print:border-[#cbd5e1]">
        <table className="w-full text-xs font-mono tabular-nums border-collapse">
          <thead className="bg-[#121e2e] text-[#8fa8c1] border-b border-[#1f3145] print:bg-[#f1f5f9] print:text-[#334155]">
            <tr>
              <th className="py-1.5 px-3 text-left font-sans">J1 \ J2</th>
              {data.cols.map((c, j) => (
                <th key={c} className="py-1.5 px-2 text-center">
                  <div className="text-[#facc15] print:text-[#854d0e]">{c}</div>
                  <div className="text-[9px] font-normal text-[#7fa0be]">q*={(data.qOpt[j] * 100).toFixed(1)}%</div>
                </th>
              ))}
              <th className="py-1.5 px-2 text-right border-l border-[#1f3145]">Mín. fila</th>
              <th className="py-1.5 px-2 text-right">p*</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#182536]">
            {data.matrix.map((row, i) => (
              <tr key={i}>
                <td className="py-2 px-3 font-sans font-semibold text-[#6cc9ac] print:text-[#0f766e]">{data.rows[i]}</td>
                {row.map((val, j) => {
                  const isSaddle = data.saddlePoints.some((sp) => sp.i === i && sp.j === j);
                  return (
                    <td
                      key={j}
                      className={`py-2 px-2 text-center ${
                        isSaddle ? 'bg-[#12332c] text-[#6cc9ac] font-bold print:bg-[#dcfce7] print:text-[#0f766e]' : 'text-[#e4edf5] print:text-[#0f172a]'
                      }`}
                    >
                      {fmt(val, 2)}
                      {isSaddle && <span className="ml-1 text-[9px]">★</span>}
                    </td>
                  );
                })}
                <td className="py-2 px-2 text-right text-[#7db8ff] border-l border-[#1f3145]">{fmt(data.rowMins[i], 2)}</td>
                <td className="py-2 px-2 text-right text-[#6cc9ac] font-semibold">{(data.pOpt[i] * 100).toFixed(1)}%</td>
              </tr>
            ))}
            <tr className="border-t border-[#1f3145] bg-[#121e2e]/60">
              <td className="py-1.5 px-3 font-sans text-[#8fa8c1]">Máx. col.</td>
              {data.colMaxs.map((cm, j) => (
                <td key={j} className="py-1.5 px-2 text-center text-[#facc15] print:text-[#854d0e]">{fmt(cm, 2)}</td>
              ))}
              <td colSpan={2} className="py-1.5 px-2 text-right text-[10px] text-[#7fa0be] border-l border-[#1f3145]">
                v* = {fmt(data.value, 3)}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {!compact && data.convergence.length > 2 && (
        <ChartFrame title="Convergencia Minimax (cotas inferior y superior)" legend="Verde: garantía J1 · Ámbar: tope J2">
          {(() => {
            const w = 500;
            const h = 155;
            const pad = { top: 16, right: 20, bottom: 28, left: 48 };
            const pw = w - pad.left - pad.right;
            const ph = h - pad.top - pad.bottom;
            const maxIt = data.convergence[data.convergence.length - 1].iter;
            const ys = data.convergence.flatMap((c) => [c.low, c.high]);
            const y0 = Math.min(...ys) - 0.1;
            const y1 = Math.max(...ys) + 0.1;
            const sx = (it: number) => pad.left + (it / maxIt) * pw;
            const sy = (v: number) => pad.top + ph - ((v - y0) / (y1 - y0 || 1)) * ph;
            const pLow = data.convergence.map((c, i) => `${i === 0 ? 'M' : 'L'}${sx(c.iter).toFixed(1)},${sy(c.low).toFixed(1)}`).join(' ');
            const pHigh = data.convergence.map((c, i) => `${i === 0 ? 'M' : 'L'}${sx(c.iter).toFixed(1)},${sy(c.high).toFixed(1)}`).join(' ');
            return (
              <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
                <line x1={pad.left} x2={pad.left + pw} y1={sy(data.value)} y2={sy(data.value)} stroke="#334b66" strokeDasharray="3 3" />
                <path d={pLow} fill="none" stroke="#6cc9ac" strokeWidth="2" />
                <path d={pHigh} fill="none" stroke="#facc15" strokeWidth="2" />
                <text x={pad.left - 6} y={sy(data.value) + 3} textAnchor="end" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(data.value, 2)}</text>
                <text x={pad.left + pw / 2} y={h - 6} textAnchor="middle" fill="#98b0c7" fontSize="9.5">Iteraciones</text>
              </svg>
            );
          })()}
        </ChartFrame>
      )}
    </div>
  );
}

// -------- 6. Repeated Prisoner's Dilemma View --------

function RepeatedPDView({ data, compact }: { data: RepeatedPDResult; compact?: boolean }) {
  const w = 520;
  const h = 195;
  const pad = { top: 20, right: 20, bottom: 32, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const maxCum = Math.max(10, ...data.history.flatMap((r) => [r.cum1, r.cum2]));
  const sx = (round: number) => pad.left + ((round - 1) / Math.max(1, data.rounds - 1)) * pw;
  const sy = (v: number) => pad.top + ph - (v / maxCum) * ph;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <SummaryBox label="Factor descuento δ" value={fmt(data.delta, 2)} sub={data.coopSustainableGrim ? 'Coop. sostenible' : 'Coop. inestable'} color={data.coopSustainableGrim ? 'emerald' : 'yellow'} />
        <SummaryBox label="Umbral Grim δ*" value={fmt(data.deltaGrim, 3)} sub="(T−R)/(T−P)" color="blue" />
        <SummaryBox label="Umbral TFT δ*" value={fmt(data.deltaTFT, 3)} sub="(T−R)/(R−S)" color="slate" />
        <SummaryBox label="Valor presente (V₁, V₂)" value={`${fmt(data.pvTotal1, 1)} / ${fmt(data.pvTotal2, 1)}`} sub={`Σ acum: ${fmt(data.totalU1, 0)} / ${fmt(data.totalU2, 0)}`} color="emerald" />
      </div>

      {/* Round-by-round action tape */}
      <div className="rounded-lg border border-[#243549] bg-[#0e1622] p-3 space-y-1.5 overflow-x-auto print:bg-white print:border-[#cbd5e1]">
        <div className="text-[11px] font-medium text-[#cbd5e1] print:text-[#0f172a]">Secuencia de acciones por ronda (C = Cooperar, D = Delatar)</div>
        <div className="flex gap-1 min-w-max">
          {data.history.map((r) => (
            <div key={r.round} className="flex flex-col items-center gap-0.5 text-[9px] font-mono w-6">
              <span className="text-[#6e88a1]">{r.round}</span>
              <span className={`w-5 h-5 flex items-center justify-center rounded font-bold ${r.a1 === 'C' ? 'bg-[#12332c] text-[#6cc9ac]' : 'bg-[#3b1c20] text-[#f87171]'}`}>{r.a1}</span>
              <span className={`w-5 h-5 flex items-center justify-center rounded font-bold ${r.a2 === 'C' ? 'bg-[#12332c] text-[#6cc9ac]' : 'bg-[#3b1c20] text-[#f87171]'}`}>{r.a2}</span>
            </div>
          ))}
        </div>
        <div className="text-[10px] text-[#7fa0be]">Fila superior: {data.strat1Label} · Fila inferior: {data.strat2Label}</div>
      </div>

      {!compact && (
        <ChartFrame title="Pagos Acumulados por Ronda" legend={`Verde: ${data.strat1Label} · Ámbar: ${data.strat2Label}`}>
          <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
            {ticks(0, maxCum, 5).map((t, i) => (
              <g key={i}>
                <line x1={pad.left} x2={pad.left + pw} y1={sy(t)} y2={sy(t)} stroke="#1e2d42" strokeDasharray="3 3" />
                <text x={pad.left - 8} y={sy(t) + 3} textAnchor="end" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(t, 0)}</text>
              </g>
            ))}
            <path d={data.history.map((r, i) => `${i === 0 ? 'M' : 'L'}${sx(r.round).toFixed(1)},${sy(r.cum1).toFixed(1)}`).join(' ')} fill="none" stroke="#6cc9ac" strokeWidth="2.4" />
            <path d={data.history.map((r, i) => `${i === 0 ? 'M' : 'L'}${sx(r.round).toFixed(1)},${sy(r.cum2).toFixed(1)}`).join(' ')} fill="none" stroke="#facc15" strokeWidth="2.2" strokeDasharray="5 3" />
            <text x={pad.left + pw / 2} y={h - 6} textAnchor="middle" fill="#98b0c7" fontSize="10">Ronda (t)</text>
          </svg>
        </ChartFrame>
      )}
    </div>
  );
}

// -------- 7. Auctions View --------

function AuctionView({ data, compact }: { data: AuctionResult; compact?: boolean }) {
  const w = 500;
  const h = 225;
  const pad = { top: 20, right: 24, bottom: 38, left: 52 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const sx = (v: number) => pad.left + ((v - data.vMin) / Math.max(1e-6, data.vMax - data.vMin)) * pw;
  const sy = (b: number) => pad.top + ph - ((b - data.vMin) / Math.max(1e-6, data.vMax - data.vMin)) * ph;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <SummaryBox label={`Puja 1er precio (v=${fmt(data.sampleVal, 0)})`} value={fmt(data.fpsbBidAtSample, 2)} sub={`Shading: −${data.bidShadingPct.toFixed(1)}%`} color="emerald" />
        <SummaryBox label="Puja Vickrey (2º precio)" value={fmt(data.spsbBidAtSample, 2)} sub="b*(v) = v (dominante)" color="yellow" />
        <SummaryBox label="Ingreso esperado E[R]" value={fmt(data.expectedRevenueSPSB, 2)} sub={`FPSB = ${fmt(data.expectedRevenueFPSB, 2)}`} color="blue" />
        <SummaryBox label="Excedente ganador" value={fmt(data.expectedWinnerSurplus, 2)} sub={`E[V_(1)] = ${fmt(data.expectedMaxVal, 2)}`} color="slate" />
      </div>

      {!compact && (
        <ChartFrame title={`Funciones Óptimas de Puja (n = ${data.n} postores)`} legend="Ámbar: Vickrey (b=v) · Verde: Primer precio BNE">
          <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
            {ticks(data.vMin, data.vMax, 5).map((t, i) => (
              <g key={i}>
                <line x1={sx(t)} x2={sx(t)} y1={pad.top} y2={pad.top + ph} stroke="#1a2738" />
                <line x1={pad.left} x2={pad.left + pw} y1={sy(t)} y2={sy(t)} stroke="#1a2738" />
                <text x={sx(t)} y={pad.top + ph + 14} textAnchor="middle" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(t, 0)}</text>
                <text x={pad.left - 8} y={sy(t) + 3} textAnchor="end" fill="#89a3bc" fontSize="9" className="font-mono">{fmt(t, 0)}</text>
              </g>
            ))}
            <path d={data.curve.map((c, i) => `${i === 0 ? 'M' : 'L'}${sx(c.v).toFixed(1)},${sy(c.spsb).toFixed(1)}`).join(' ')} fill="none" stroke="#facc15" strokeWidth="2" strokeDasharray="5 3" />
            <path d={data.curve.map((c, i) => `${i === 0 ? 'M' : 'L'}${sx(c.v).toFixed(1)},${sy(c.fpsb).toFixed(1)}`).join(' ')} fill="none" stroke="#6cc9ac" strokeWidth="2.5" />
            {/* Sample point shading line */}
            <line x1={sx(data.sampleVal)} x2={sx(data.sampleVal)} y1={sy(data.fpsbBidAtSample)} y2={sy(data.spsbBidAtSample)} stroke="#60a5fa" strokeWidth="2" />
            <circle cx={sx(data.sampleVal)} cy={sy(data.fpsbBidAtSample)} r="5" fill="#6cc9ac" stroke="#0d141e" strokeWidth="1.5" />
            <circle cx={sx(data.sampleVal)} cy={sy(data.spsbBidAtSample)} r="5" fill="#facc15" stroke="#0d141e" strokeWidth="1.5" />
            <text x={pad.left + pw / 2} y={h - 7} textAnchor="middle" fill="#98b0c7" fontSize="10">Valoración privada (v)</text>
            <text x={15} y={pad.top + ph / 2} textAnchor="middle" fill="#98b0c7" fontSize="10" transform={`rotate(-90 15 ${pad.top + ph / 2})`}>Puja óptima b*(v)</text>
          </svg>
        </ChartFrame>
      )}
    </div>
  );
}

// -------- 8. Replicator Dynamics (ESS) View --------

function ReplicatorView({ data, compact }: { data: ReplicatorResult; compact?: boolean }) {
  const w1 = 500;
  const h1 = 155;
  const pad1 = { top: 18, right: 20, bottom: 30, left: 48 };
  const pw1 = w1 - pad1.left - pad1.right;
  const ph1 = h1 - pad1.top - pad1.bottom;
  const maxAbsDx = Math.max(0.05, ...data.phasePoints.map((p) => Math.abs(p.dx)));
  const sx1 = (x: number) => pad1.left + x * pw1;
  const sy1 = (dx: number) => pad1.top + ph1 / 2 - (dx / (maxAbsDx * 1.15)) * (ph1 / 2);

  const w2 = 500;
  const h2 = 175;
  const pad2 = { top: 16, right: 20, bottom: 30, left: 48 };
  const pw2 = w2 - pad2.left - pad2.right;
  const ph2 = h2 - pad2.top - pad2.bottom;
  const sx2 = (t: number) => pad2.left + (t / data.horizon) * pw2;
  const sy2 = (x: number) => pad2.top + (1 - x) * ph2;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
        {data.restPoints.map((rp) => (
          <SummaryBox
            key={rp.label}
            label={rp.label}
            value={rp.stability}
            sub={`f'(x*) = ${fmt(rp.derivative, 3)}`}
            color={rp.stability === 'ESS (estable)' ? 'emerald' : rp.stability === 'Inestable' ? 'yellow' : 'slate'}
          />
        ))}
      </div>

      {!compact && (
        <div className="space-y-3">
          <ChartFrame title="Línea de Fase: velocidad de cambio ẋ(x)" legend="Verde: ESS estable · Ámbar: inestable">
            <svg viewBox={`0 0 ${w1} ${h1}`} className="w-full h-auto block">
              <line x1={pad1.left} x2={pad1.left + pw1} y1={sy1(0)} y2={sy1(0)} stroke="#47607c" strokeWidth="1.2" />
              <path d={data.phasePoints.map((pt, i) => `${i === 0 ? 'M' : 'L'}${sx1(pt.x).toFixed(1)},${sy1(pt.dx).toFixed(1)}`).join(' ')} fill="none" stroke="#60a5fa" strokeWidth="2.2" />
              {data.restPoints.map((rp) => (
                <circle
                  key={rp.label}
                  cx={sx1(rp.x)}
                  cy={sy1(0)}
                  r="5.5"
                  fill={rp.stability === 'ESS (estable)' ? '#6cc9ac' : '#facc15'}
                  stroke="#0d141e"
                  strokeWidth="1.5"
                />
              ))}
              <text x={pad1.left + pw1 / 2} y={h1 - 6} textAnchor="middle" fill="#98b0c7" fontSize="9.5">Proporción x ({data.s1})</text>
              <text x={14} y={pad1.top + ph1 / 2} textAnchor="middle" fill="#98b0c7" fontSize="9.5" transform={`rotate(-90 14 ${pad1.top + ph1 / 2})`}>ẋ = dx/dt</text>
            </svg>
          </ChartFrame>

          <ChartFrame title={`Trayectorias Evolutivas x(t) (x₀ = ${(data.x0 * 100).toFixed(0)}% → ${(data.finalX * 100).toFixed(1)}%)`} legend="Verde: x₀ elegida · Gris: referencias">
            <svg viewBox={`0 0 ${w2} ${h2}`} className="w-full h-auto block">
              {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                <g key={v}>
                  <line x1={pad2.left} x2={pad2.left + pw2} y1={sy2(v)} y2={sy2(v)} stroke="#1e2d42" strokeDasharray="3 3" />
                  <text x={pad2.left - 8} y={sy2(v) + 3} textAnchor="end" fill="#89a3bc" fontSize="9" className="font-mono">{(v * 100).toFixed(0)}%</text>
                </g>
              ))}
              {data.refTrajectories.map((rt) => (
                <path key={rt.x0} d={rt.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx2(p.t).toFixed(1)},${sy2(p.x).toFixed(1)}`).join(' ')} fill="none" stroke="#47607c" strokeWidth="1.2" strokeDasharray="4 3" />
              ))}
              <path d={data.trajectory.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx2(p.t).toFixed(1)},${sy2(p.x).toFixed(1)}`).join(' ')} fill="none" stroke="#6cc9ac" strokeWidth="2.8" />
              <text x={pad2.left + pw2 / 2} y={h2 - 6} textAnchor="middle" fill="#98b0c7" fontSize="9.5">Tiempo (t)</text>
              <text x={14} y={pad2.top + ph2 / 2} textAnchor="middle" fill="#98b0c7" fontSize="9.5" transform={`rotate(-90 14 ${pad2.top + ph2 / 2})`}>Cuota {data.s1}</text>
            </svg>
          </ChartFrame>
        </div>
      )}
    </div>
  );
}

// -------- 9. Shapley Value & Core View --------

function ShapleyView({ data, compact }: { data: ShapleyResult; compact?: boolean }) {
  const maxVal = Math.max(1, ...data.shapleyValues.map(Math.abs));
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
        {data.players.map((pl, idx) => (
          <SummaryBox
            key={pl}
            label={`Valor de Shapley · ${pl}`}
            value={`φ${idx + 1} = ${fmt(data.shapleyValues[idx], 3)}`}
            sub={`${data.shapleyShares[idx].toFixed(1)}% de v(N)=${fmt(data.grandValue, 1)}`}
            color={idx === 0 ? 'emerald' : idx === 1 ? 'blue' : 'yellow'}
          />
        ))}
      </div>

      {/* Horizontal bar chart */}
      <div className="rounded-lg border border-[#243549] bg-[#0d1520] p-3.5 space-y-2.5 print:bg-white print:border-[#cbd5e1]">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-[#e4edf5] print:text-[#0f172a]">Reparto justo de la gran coalición</span>
          <span className="text-[10px] font-mono text-[#98b0c7]">
            Superaditivo: {data.isSuperadditive ? 'Sí' : 'No'} · En el Núcleo: {data.isInCore ? 'Sí' : 'No'}
          </span>
        </div>
        {data.players.map((pl, idx) => {
          const pct = Math.max(4, Math.min(100, (Math.max(0, data.shapleyValues[idx]) / maxVal) * 100));
          const barColor = idx === 0 ? 'bg-[#6cc9ac]' : idx === 1 ? 'bg-[#60a5fa]' : 'bg-[#facc15]';
          return (
            <div key={pl} className="space-y-1">
              <div className="flex justify-between text-[11px] font-mono">
                <span className="text-[#e4edf5] font-sans print:text-[#0f172a]">{pl}</span>
                <span className="text-[#cbd5e1] print:text-[#334155]">
                  {fmt(data.shapleyValues[idx], 3)} ({data.shapleyShares[idx].toFixed(1)}%)
                </span>
              </div>
              <div className="h-2.5 w-full rounded bg-[#182536] overflow-hidden print:bg-[#e2e8f0]">
                <div className={`h-full rounded ${barColor}`} style={{ width: `${pct}%` }} />
              </div>
            </div>
          );
        })}
      </div>

      {!compact && (
        <div className="overflow-x-auto rounded-lg border border-[#243549] bg-[#0e1622] print:bg-white print:border-[#cbd5e1]">
          <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
            <thead className="bg-[#121e2e] text-[#8fa8c1] border-b border-[#1f3145] print:bg-[#f1f5f9] print:text-[#334155]">
              <tr>
                <th className="py-1.5 px-2.5 text-left font-sans">Subcoalición S</th>
                <th className="py-1.5 px-2 text-right">Valor v(S)</th>
                <th className="py-1.5 px-2 text-right">Asignado Σφᵢ</th>
                <th className="py-1.5 px-2.5 text-right font-sans">Condición del Núcleo</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#182536]">
              {data.coreChecks.map((c) => (
                <tr key={c.coalition}>
                  <td className="py-1.5 px-2.5 text-left text-[#e4edf5] print:text-[#0f172a]">{c.coalition}</td>
                  <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmt(c.value, 2)}</td>
                  <td className="py-1.5 px-2 text-right text-[#7db8ff] print:text-[#1d4ed8]">{fmt(c.allocated, 2)}</td>
                  <td className={`py-1.5 px-2.5 text-right font-sans font-semibold ${c.satisfied ? 'text-[#6cc9ac]' : 'text-[#f87171]'}`}>
                    {c.satisfied ? 'Satisfecha (Σφ ≥ v)' : 'Violada'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

// -------- Main Exported Component --------

export function GameTheoryView({ data, compact = false }: { data: GameTheoryResult; compact?: boolean }) {
  const meta = getGameTheoryModelMeta(data.model);

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="rounded-lg border border-[#5c481c] bg-[#1f190d] p-3.5 space-y-1.5 print:bg-[#fefce8] print:border-[#fde047]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-[#facc15] print:text-[#854d0e]">{meta.name}</div>
          <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#2d2410] border border-[#5c481c] text-[#fde68a] print:bg-white print:text-[#854d0e]">
            {meta.family}
          </span>
        </div>
        <div className="font-mono text-[11px] text-[#e4edf5] print:text-[#0f172a]">{meta.formula}</div>
      </div>

      {/* Specialized Body */}
      {data.model === 'nash_2x2' && <Nash2x2View data={data} compact={compact} />}
      {data.model === 'cournot' && <CournotView data={data} compact={compact} />}
      {data.model === 'stackelberg' && <StackelbergView data={data} compact={compact} />}
      {data.model === 'bertrand' && <BertrandView data={data} compact={compact} />}
      {data.model === 'zero_sum' && <ZeroSumView data={data} compact={compact} />}
      {data.model === 'repeated_pd' && <RepeatedPDView data={data} compact={compact} />}
      {data.model === 'auction' && <AuctionView data={data} compact={compact} />}
      {data.model === 'replicator' && <ReplicatorView data={data} compact={compact} />}
      {data.model === 'shapley' && <ShapleyView data={data} compact={compact} />}

      {/* Interpretation & Formulas */}
      <div className="rounded-md border border-[#243549] bg-[#111c2b] px-3.5 py-2.5 text-xs text-[#d5e4f3] leading-relaxed print:bg-[#f8fafc] print:text-[#1e293b] print:border-[#cbd5e1]">
        <strong className="text-[#e4edf5] print:text-[#0f172a]">Interpretación:</strong> {data.interpretation}
      </div>

      {!compact && (
        <div className="rounded-md border border-[#1f3145] bg-[#0e1622] px-3.5 py-2.5 space-y-1 text-[10px] font-mono text-[#8fa8c1] print:bg-[#f8fafc] print:border-[#cbd5e1] print:text-[#475569]">
          {data.formulas.map((f, i) => (
            <div key={i}>• {f}</div>
          ))}
        </div>
      )}
    </div>
  );
}
