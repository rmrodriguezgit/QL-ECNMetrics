import { computeGoodnessOfFit } from '../engine/report';
import { RegressionResult } from '../engine/types';

function fmtSS(v: number): string {
  if (!Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 1_000_000) return v.toExponential(4);
  if (Math.abs(v) >= 1_000) return v.toLocaleString('es-MX', { maximumFractionDigits: 2 });
  return v.toFixed(4);
}

export function GoodnessOfFitCard({
  model,
  compact = false,
}: {
  model: RegressionResult;
  compact?: boolean;
}) {
  const gof = computeGoodnessOfFit(model);

  return (
    <div className="rounded-lg border border-[#22354b] bg-[#0d1520] p-3.5 space-y-3 print:bg-white print:border-[#cbd5e1]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
          Bondad de ajuste (descomposición de varianza)
        </div>
        <div className="text-[11px] font-mono text-[#7fa0be] print:text-[#475569]">
          STC = SEC + SRC · R² = SEC / STC = 1 − SRC / STC
        </div>
      </div>

      <div className={`grid ${compact ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-4'} gap-2.5`}>
        <div className="rounded-md border border-[#1f3145] bg-[#111b28] p-2.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#8fa8c1] print:text-[#475569]">
            STC (Total)
          </div>
          <div className="text-sm font-semibold font-mono tabular-nums text-[#e4edf5] print:text-[#0f172a]">
            {fmtSS(gof.stc)}
          </div>
          <div className="text-[10px] text-[#6e88a1] font-mono">Σ(yᵢ − ȳ)² · 100.0%</div>
        </div>

        <div className="rounded-md border border-[#1e3d35] bg-[#0f221e] p-2.5 print:bg-[#f0fdf4] print:border-[#86efac]">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6cc9ac] print:text-[#15803d]">
            SEC (Explicada)
          </div>
          <div className="text-sm font-semibold font-mono tabular-nums text-[#6cc9ac] print:text-[#166534]">
            {fmtSS(gof.sec)}
          </div>
          <div className="text-[10px] text-[#7fa0be] font-mono print:text-[#15803d]">
            Σ(ŷᵢ − ȳ)² · {gof.explainedPct.toFixed(1)}%
          </div>
        </div>

        <div className="rounded-md border border-[#4a2b2b] bg-[#211518] p-2.5 print:bg-[#fef2f2] print:border-[#fca5a5]">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#f87171] print:text-[#b91c1c]">
            SRC (Residual)
          </div>
          <div className="text-sm font-semibold font-mono tabular-nums text-[#f87171] print:text-[#991b1b]">
            {fmtSS(gof.src)}
          </div>
          <div className="text-[10px] text-[#98b0c7] font-mono print:text-[#b91c1c]">
            Σûᵢ² · {gof.residualPct.toFixed(1)}%
          </div>
        </div>

        <div className="rounded-md border border-[#3a361d] bg-[#1d1c12] p-2.5 print:bg-[#fefce8] print:border-[#fde047]">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#facc15] print:text-[#a16207]">
            R²
          </div>
          <div className="text-sm font-semibold font-mono tabular-nums text-[#facc15] print:text-[#854d0e]">
            {gof.r2.toFixed(4)}
          </div>
          <div className="text-[10px] text-[#98b0c7] font-mono print:text-[#a16207]">
            {gof.explainedPct.toFixed(2)}% explicado
          </div>
        </div>
      </div>

      {/* Proportional variance bar: SEC vs SRC */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[10px] font-mono tabular-nums">
          <span className="text-[#6cc9ac] print:text-[#15803d]">
            Explicada (SEC): {gof.explainedPct.toFixed(2)}%
          </span>
          <span className="text-[#f87171] print:text-[#b91c1c]">
            No explicada (SRC): {gof.residualPct.toFixed(2)}%
          </span>
        </div>
        <div
          className="h-2.5 w-full rounded-full overflow-hidden flex bg-[#1a2636] print:bg-[#e2e8f0]"
          role="img"
          aria-label={`SEC explica ${gof.explainedPct.toFixed(1)}% y SRC representa ${gof.residualPct.toFixed(1)}% de la STC`}
        >
          <div
            className="h-full bg-[#6cc9ac] print:bg-[#16a34a] transition-all"
            style={{ width: `${Math.max(0, Math.min(100, gof.explainedPct))}%` }}
          />
          <div
            className="h-full bg-[#f87171]/85 print:bg-[#dc2626] transition-all"
            style={{ width: `${Math.max(0, Math.min(100, gof.residualPct))}%` }}
          />
        </div>
      </div>

      <p className="text-[11px] leading-relaxed text-[#b8cce1] print:text-[#334155]">
        El modelo explica <strong className="text-[#e4edf5] print:text-[#0f172a]">{gof.explainedPct.toFixed(2)}%</strong>{' '}
        de la variación total (STC) de <span className="font-mono text-[#e4edf5] print:text-[#0f172a]">{model.yCol}</span>;{' '}
        el <strong className="text-[#e4edf5] print:text-[#0f172a]">{gof.residualPct.toFixed(2)}%</strong> restante
        corresponde a los residuos (SRC).
      </p>
    </div>
  );
}
