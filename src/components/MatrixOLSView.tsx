import { useState } from 'react';
import { Download } from 'lucide-react';
import { MatrixOLSResult } from '../engine/types';
import { RegressionChart } from './Charts';
import { GoodnessOfFitCard } from './GoodnessOfFitCard';

function fmtCell(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a > 0 && a < 0.0005) return v.toExponential(2);
  if (a >= 1e6) return v.toExponential(3);
  if (a >= 10000) return v.toLocaleString('en-US', { maximumFractionDigits: 1 });
  return Number(v.toFixed(digits)).toString();
}

function pStars(p: number): string {
  if (!Number.isFinite(p)) return '';
  if (p < 0.01) return '***';
  if (p < 0.05) return '**';
  if (p < 0.1) return '*';
  return '';
}

function SquareMatrixCard({
  title,
  subtitle,
  rowLabels,
  colLabels,
  values,
  digits = 4,
  highlightDiag = false,
}: {
  title: string;
  subtitle: string;
  rowLabels: string[];
  colLabels: string[];
  values: number[][];
  digits?: number;
  highlightDiag?: boolean;
}) {
  return (
    <div className="rounded-lg border border-[#243549] bg-[#0e1622] p-3 space-y-2 min-w-0 print:bg-white print:border-[#cbd5e1]">
      <div className="flex items-baseline justify-between gap-2">
        <span className="font-mono text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">{title}</span>
        <span className="text-[10px] font-mono text-[#7fa0be]">{subtitle}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
          <thead>
            <tr className="border-b border-[#1f3145] text-[#8fa8c1] print:border-[#cbd5e1] print:text-[#475569]">
              <th className="py-1 pr-2 text-left font-normal" />
              {colLabels.map((c, idx) => (
                <th key={idx} className="py-1 px-1.5 text-right font-medium whitespace-nowrap">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {values.map((row, i) => (
              <tr key={i} className="border-b border-[#182536] last:border-b-0 print:border-[#e2e8f0]">
                <td className="py-1 pr-2 text-left text-[#8fa8c1] whitespace-nowrap print:text-[#475569]">
                  {rowLabels[i]}
                </td>
                {row.map((val, j) => (
                  <td
                    key={j}
                    className={`py-1 px-1.5 text-right whitespace-nowrap ${
                      highlightDiag && i === j
                        ? 'text-[#6cc9ac] font-semibold print:text-[#0f766e]'
                        : 'text-[#d5e4f3] print:text-[#0f172a]'
                    }`}
                  >
                    {fmtCell(val, digits)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ColumnVectorCard({
  title,
  subtitle,
  labels,
  values,
  digits = 4,
  accent = false,
}: {
  title: string;
  subtitle: string;
  labels: string[];
  values: number[];
  digits?: number;
  accent?: boolean;
}) {
  return (
    <div className="rounded-lg border border-[#243549] bg-[#0e1622] p-3 space-y-2 min-w-0 print:bg-white print:border-[#cbd5e1]">
      <div className="flex items-baseline justify-between gap-2">
        <span className="font-mono text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">{title}</span>
        <span className="text-[10px] font-mono text-[#7fa0be]">{subtitle}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
          <tbody>
            {values.map((val, i) => (
              <tr key={i} className="border-b border-[#182536] last:border-b-0 print:border-[#e2e8f0]">
                <td className="py-1 pr-2 text-left text-[#8fa8c1] whitespace-nowrap print:text-[#475569]">
                  {labels[i]}
                </td>
                <td
                  className={`py-1 pl-2 text-right whitespace-nowrap ${
                    accent
                      ? 'text-[#facc15] font-semibold print:text-[#854d0e]'
                      : 'text-[#d5e4f3] print:text-[#0f172a]'
                  }`}
                >
                  {fmtCell(val, digits)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function downloadMatricesCsv(data: MatrixOLSResult) {
  const header = [
    'obs',
    `Y_${data.model.yCol}`,
    ...data.termNames.map((t) => (t === 'Intercepto' ? 'X_const' : `X_${t}`)),
    'Y_hat',
    'u_hat',
  ];
  const lines = [header.join(',')];
  for (let i = 0; i < data.n; i++) {
    lines.push(
      [
        i + 1,
        data.yVector[i],
        ...data.xMatrix[i],
        data.model.fitted[i],
        data.model.residuals[i],
      ].join(',')
    );
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `matrices_Y_X_${data.model.yCol}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function MatrixOLSView({
  data,
  compact = false,
}: {
  data: MatrixOLSResult;
  compact?: boolean;
}) {
  const [showAllRows, setShowAllRows] = useState(false);
  const { model } = data;
  const maxDefault = compact ? 6 : 12;
  const visibleLimit = showAllRows ? Math.min(data.n, 200) : Math.min(data.n, maxDefault);
  const shortCols = data.termNames.map((t) => (t === 'Intercepto' ? '1' : t));
  const condWarn =
    data.conditionNumber !== null && data.conditionNumber > 1000
      ? 'text-[#f87171]'
      : data.conditionNumber !== null && data.conditionNumber > 30
        ? 'text-[#f59e0b]'
        : 'text-[#6cc9ac]';
  const hasVif = !compact && model.coefficients.some((c) => typeof c.vif === 'number');

  return (
    <div className="space-y-4">
      {/* Encabezado matricial */}
      <div className="rounded-lg border border-[#245a4c] bg-[#0f2421] px-3.5 py-2.5 space-y-1 print:bg-[#eef7f4] print:border-[#94d3bf]">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[#6cc9ac] print:text-[#0f766e]">
          <span>Y = X·β + u &nbsp;→&nbsp; β̂ = (X′X)⁻¹ X′Y</span>
          <span className="text-[#98b0c7] print:text-[#475569]">
            Y: {data.n}×1 · X: {data.n}×{data.k} · β̂: {data.k}×1
          </span>
        </div>
        <div className="font-mono text-xs sm:text-sm text-[#e9fbf5] break-words print:text-[#0f172a]">
          {model.formulaFitted}
        </div>
      </div>

      {/* Identidades y propiedades matriciales */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 font-mono tabular-nums text-[11px]">
        <div className="rounded border border-[#243549] bg-[#0e1622] px-2.5 py-1.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <div className="text-[10px] font-sans text-[#7fa0be]">det(X′X)</div>
          <div className="text-[#e4edf5] truncate print:text-[#0f172a]">{fmtCell(data.detXTX, 3)}</div>
        </div>
        <div className="rounded border border-[#243549] bg-[#0e1622] px-2.5 py-1.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <div className="text-[10px] font-sans text-[#7fa0be]">Condición κ(X′X)</div>
          <div className={`${condWarn} truncate`}>
            {data.conditionNumber !== null ? fmtCell(data.conditionNumber, 2) : '—'}
          </div>
        </div>
        <div className="rounded border border-[#243549] bg-[#0e1622] px-2.5 py-1.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <div className="text-[10px] font-sans text-[#7fa0be]">max |X′û|</div>
          <div className="text-[#6cc9ac] truncate print:text-[#0f766e]">
            {data.orthogonalityMax.toExponential(1)}
          </div>
        </div>
        <div className="rounded border border-[#243549] bg-[#0e1622] px-2.5 py-1.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <div className="text-[10px] font-sans text-[#7fa0be]">tr(H) = k</div>
          <div className="text-[#e4edf5] print:text-[#0f172a]">
            {data.hatTrace.toFixed(3)} ({data.k})
          </div>
        </div>
        <div className="rounded border border-[#243549] bg-[#0e1622] px-2.5 py-1.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <div className="text-[10px] font-sans text-[#7fa0be]">SRC = û′û</div>
          <div className="text-[#e4edf5] truncate print:text-[#0f172a]">{fmtCell(data.src, 3)}</div>
        </div>
        <div className="rounded border border-[#243549] bg-[#0e1622] px-2.5 py-1.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <div className="text-[10px] font-sans text-[#7fa0be]">s² = û′û/(n−k)</div>
          <div className="text-[#e4edf5] truncate print:text-[#0f172a]">{fmtCell(data.s2, 4)}</div>
        </div>
      </div>

      {/* Álgebra matricial paso a paso: X'X, X'Y, (X'X)⁻¹, β̂, Var(β̂) */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <SquareMatrixCard
          title="X′X"
          subtitle={`${data.k}×${data.k}`}
          rowLabels={shortCols}
          colLabels={shortCols}
          values={data.xtx}
          digits={3}
          highlightDiag
        />
        <SquareMatrixCard
          title="(X′X)⁻¹"
          subtitle={`${data.k}×${data.k}`}
          rowLabels={shortCols}
          colLabels={shortCols}
          values={data.xtxInv}
          digits={4}
          highlightDiag
        />
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <ColumnVectorCard
            title="X′Y"
            subtitle={`${data.k}×1`}
            labels={shortCols}
            values={data.xty}
            digits={3}
          />
          <ColumnVectorCard
            title="β̂ = (X′X)⁻¹X′Y"
            subtitle={`${data.k}×1`}
            labels={data.termNames}
            values={data.beta}
            digits={5}
            accent
          />
        </div>
        {!compact && (
          <SquareMatrixCard
            title={`Var(β̂) ${data.model.covariance.includes('HC3') ? 'HC3' : '= s²(X′X)⁻¹'}`}
            subtitle={`${data.k}×${data.k}`}
            rowLabels={shortCols}
            colLabels={shortCols}
            values={data.covMatrix}
            digits={5}
            highlightDiag
          />
        )}
      </div>

      {/* Matrices de datos Y y X (con Ŷ y û) */}
      <div className="rounded-lg border border-[#243549] bg-[#0e1622] overflow-hidden print:bg-white print:border-[#cbd5e1]">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-[#1f3145] bg-[#121e2e] print:bg-[#f1f5f9] print:border-[#cbd5e1]">
          <div className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
            Matrices Y y X · Valores ajustados Ŷ = Xβ̂ y residuos û = Y − Ŷ
          </div>
          <div className="flex items-center gap-2 print:hidden">
            {data.n > maxDefault && (
              <button
                type="button"
                onClick={() => setShowAllRows((v) => !v)}
                className="px-2 py-0.5 rounded border border-[#354c66] text-[11px] text-[#cbd5e1] hover:border-[#6cc9ac]"
              >
                {showAllRows ? `Ver ${maxDefault} filas` : `Ver ${Math.min(data.n, 200)} de ${data.n}`}
              </button>
            )}
            {!compact && (
              <button
                type="button"
                onClick={() => downloadMatricesCsv(data)}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-[#354c66] text-[11px] text-[#6cc9ac] hover:border-[#6cc9ac]"
              >
                <Download className="w-3 h-3" />
                CSV [Y, X, Ŷ, û]
              </button>
            )}
          </div>
        </div>
        <div className="overflow-x-auto max-h-80 print:max-h-none">
          <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
            <thead className="sticky top-0 bg-[#121e2e] text-[#8fa8c1] border-b border-[#1f3145] print:static print:bg-[#f8fafc] print:text-[#334155]">
              <tr>
                <th className="py-1.5 px-2 text-left font-normal">i</th>
                <th className="py-1.5 px-2 text-right font-semibold text-[#6cc9ac] border-r border-[#1f3145] print:text-[#0f766e]">
                  Y ({model.yCol})
                </th>
                {shortCols.map((c, j) => (
                  <th
                    key={j}
                    className={`py-1.5 px-2 text-right font-medium text-[#7db8ff] print:text-[#1d4ed8] ${
                      j === shortCols.length - 1 ? 'border-r border-[#1f3145]' : ''
                    }`}
                  >
                    X: {c}
                  </th>
                ))}
                <th className="py-1.5 px-2 text-right font-medium text-[#facc15] print:text-[#854d0e]">Ŷ = Xβ̂</th>
                <th className="py-1.5 px-2 text-right font-medium text-[#fca5a5] print:text-[#991b1b]">û = Y−Ŷ</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#182536] print:divide-[#e2e8f0]">
              {Array.from({ length: visibleLimit }, (_, i) => (
                <tr key={i} className="hover:bg-[#162233]/60">
                  <td className="py-1 px-2 text-left text-[#6e88a1]">{i + 1}</td>
                  <td className="py-1 px-2 text-right text-[#e4edf5] border-r border-[#1f3145] print:text-[#0f172a]">
                    {fmtCell(data.yVector[i], 4)}
                  </td>
                  {data.xMatrix[i].map((val, j) => (
                    <td
                      key={j}
                      className={`py-1 px-2 text-right text-[#cbd5e1] print:text-[#334155] ${
                        j === data.k - 1 ? 'border-r border-[#1f3145]' : ''
                      }`}
                    >
                      {fmtCell(val, 4)}
                    </td>
                  ))}
                  <td className="py-1 px-2 text-right text-[#facc15]/90 print:text-[#854d0e]">
                    {fmtCell(model.fitted[i], 4)}
                  </td>
                  <td className="py-1 px-2 text-right text-[#fca5a5]/90 print:text-[#991b1b]">
                    {fmtCell(model.residuals[i], 4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {data.n > visibleLimit && (
          <div className="px-3 py-1.5 text-[10px] text-[#6e88a1] border-t border-[#182536]">
            Mostrando {visibleLimit} de {data.n} observaciones.
            {data.droppedRows > 0 ? ` (${data.droppedRows} fila(s) omitida(s) por NA.)` : ''}
          </div>
        )}
      </div>

      {/* Tabla de estadísticos t individuales (H₀: βⱼ = 0) */}
      <div className="rounded-lg border border-[#243549] bg-[#0e1622] p-3.5 space-y-2.5 print:bg-white print:border-[#cbd5e1]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
            Pruebas t individuales (H₀: βⱼ = 0)
          </div>
          <div className="text-[11px] font-mono text-[#8fa8c1] tabular-nums">
            t crítico (α=5%, gl={model.dfResid}) = ±{data.tCrit.toFixed(4)}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className={`w-full ${compact ? 'text-xs' : 'text-[11px]'} border-collapse font-mono tabular-nums`}>
            <thead>
              <tr className="text-[#98b0c7] border-b border-[#243549] print:border-[#cbd5e1] print:text-[#475569]">
                <th className="py-1.5 pr-2 text-left font-sans font-medium">Término</th>
                <th className="py-1.5 px-1.5 text-right font-sans font-medium">β̂</th>
                <th className="py-1.5 px-1.5 text-right font-sans font-medium">EE</th>
                <th className="py-1.5 px-1.5 text-right font-sans font-medium">t = β̂/EE</th>
                <th className="py-1.5 px-1.5 text-right font-sans font-medium">p-valor</th>
                {!compact && <th className="py-1.5 px-1.5 text-right font-sans font-medium">IC 95%</th>}
                {hasVif && <th className="py-1.5 px-1.5 text-right font-sans font-medium">VIF</th>}
                <th className="py-1.5 pl-2 text-right font-sans font-medium">Decisión (5%)</th>
              </tr>
            </thead>
            <tbody>
              {model.coefficients.map((c) => {
                const sig = c.pValue < 0.05;
                return (
                  <tr key={c.term} className="border-b border-[#1c2b3d] last:border-b-0 print:border-[#e2e8f0]">
                    <td className="py-1.5 pr-2 text-left text-[#e4edf5] font-medium whitespace-nowrap print:text-[#0f172a]">
                      {c.term}
                    </td>
                    <td className="py-1.5 px-1.5 text-right text-[#facc15] whitespace-nowrap print:text-[#854d0e]">
                      {c.estimate.toFixed(compact ? 3 : 4)}
                      <span className="text-[#6cc9ac] ml-0.5">{pStars(c.pValue)}</span>
                    </td>
                    <td className="py-1.5 px-1.5 text-right text-[#cbd5e1] whitespace-nowrap print:text-[#334155]">
                      {c.stdError.toFixed(compact ? 3 : 4)}
                    </td>
                    <td className="py-1.5 px-1.5 text-right text-[#7db8ff] font-semibold whitespace-nowrap print:text-[#1d4ed8]">
                      {c.tStat.toFixed(3)}
                    </td>
                    <td
                      className={`py-1.5 px-1.5 text-right whitespace-nowrap ${
                        sig ? 'text-[#6cc9ac] print:text-[#0f766e]' : 'text-[#98b0c7]'
                      }`}
                    >
                      {c.pValue < 0.0001 ? '<0.0001' : c.pValue.toFixed(compact ? 3 : 4)}
                    </td>
                    {!compact && (
                      <td className="py-1.5 px-1.5 text-right text-[#98b0c7] whitespace-nowrap">
                        [{c.ciLow.toFixed(2)}, {c.ciHigh.toFixed(2)}]
                      </td>
                    )}
                    {hasVif && (
                      <td className="py-1.5 px-1.5 text-right text-[#98b0c7]">
                        {c.vif !== undefined ? c.vif.toFixed(2) : '—'}
                      </td>
                    )}
                    <td
                      className={`py-1.5 pl-2 text-right font-sans text-[10px] font-semibold whitespace-nowrap ${
                        sig ? 'text-[#facc15] print:text-[#854d0e]' : 'text-[#8fa8c1]'
                      }`}
                    >
                      {sig ? 'Rechaza H₀' : 'No rechaza H₀'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Tabla ANOVA y prueba F global */}
      <div className="rounded-lg border border-[#243549] bg-[#0e1622] p-3.5 space-y-2.5 print:bg-white print:border-[#cbd5e1]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
            Análisis de varianza (ANOVA) y estadístico F global
          </div>
          {model.fStat !== null && model.fPValue !== null && (
            <span
              className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                model.fPValue < 0.05
                  ? 'bg-[#362c14] text-[#facc15] border-[#78611e] print:bg-[#fef9c3] print:text-[#854d0e]'
                  : 'bg-[#1c2838] text-[#98b0c7] border-[#314761]'
              }`}
            >
              {model.fPValue < 0.05
                ? 'F significativo: se rechaza H₀ (5%)'
                : 'F no significativo (5%)'}
            </span>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
            <thead>
              <tr className="text-[#98b0c7] border-b border-[#243549] print:border-[#cbd5e1] print:text-[#475569]">
                <th className="py-1.5 pr-2 text-left font-sans font-medium">Fuente</th>
                <th className="py-1.5 px-2 text-right font-sans font-medium">Suma de cuad.</th>
                <th className="py-1.5 px-2 text-right font-sans font-medium">gl</th>
                <th className="py-1.5 px-2 text-right font-sans font-medium">Cuad. medio</th>
                <th className="py-1.5 px-2 text-right font-sans font-medium">F</th>
                <th className="py-1.5 pl-2 text-right font-sans font-medium">p-valor</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#182536] print:divide-[#e2e8f0]">
              <tr>
                <td className="py-1.5 pr-2 text-left font-sans text-[#e4edf5] print:text-[#0f172a]">Modelo (SEC)</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmtCell(data.sec, 3)}</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{data.dfModel}</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">
                  {data.dfModel > 0 ? fmtCell(data.sec / data.dfModel, 3) : '—'}
                </td>
                <td className="py-1.5 px-2 text-right text-[#6cc9ac] font-semibold print:text-[#0f766e]">
                  {model.fStat !== null ? model.fStat.toFixed(3) : '—'}
                </td>
                <td className="py-1.5 pl-2 text-right text-[#6cc9ac] print:text-[#0f766e]">
                  {model.fPValue !== null
                    ? model.fPValue < 0.0001
                      ? '<0.0001'
                      : model.fPValue.toFixed(4)
                    : '—'}
                </td>
              </tr>
              <tr>
                <td className="py-1.5 pr-2 text-left font-sans text-[#e4edf5] print:text-[#0f172a]">Residuos (SRC)</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmtCell(data.src, 3)}</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{model.dfResid}</td>
                <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmtCell(data.s2, 4)}</td>
                <td className="py-1.5 px-2 text-right text-[#6e88a1]">—</td>
                <td className="py-1.5 pl-2 text-right text-[#6e88a1]">—</td>
              </tr>
              <tr className="font-semibold">
                <td className="py-1.5 pr-2 text-left font-sans text-[#e4edf5] print:text-[#0f172a]">
                  Total (STC{!data.includeIntercept ? ' no centrado' : ''})
                </td>
                <td className="py-1.5 px-2 text-right text-[#e4edf5] print:text-[#0f172a]">{fmtCell(data.stc, 3)}</td>
                <td className="py-1.5 px-2 text-right text-[#e4edf5] print:text-[#0f172a]">
                  {data.includeIntercept ? data.n - 1 : data.n}
                </td>
                <td className="py-1.5 px-2 text-right text-[#6e88a1]">—</td>
                <td className="py-1.5 px-2 text-right text-[#6e88a1]">—</td>
                <td className="py-1.5 pl-2 text-right text-[#6e88a1]">—</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-[#98b0c7] tabular-nums">
          <span>R² = {model.r2.toFixed(4)}</span>
          <span>R² ajust. = {model.adjR2.toFixed(4)}</span>
          <span>RMSE = {model.rmse.toFixed(4)}</span>
          {data.fCrit !== null && (
            <span>F crítico ({data.dfModel}, {model.dfResid}; 5%) = {data.fCrit.toFixed(3)}</span>
          )}
          <span>AIC = {model.aic.toFixed(2)}</span>
          <span>BIC = {model.bic.toFixed(2)}</span>
          {model.durbinWatson !== null && <span>DW = {model.durbinWatson.toFixed(3)}</span>}
        </div>
        {model.notes?.map((note, idx) => (
          <p key={idx} className="text-xs text-[#f59e0b]/90 leading-relaxed">
            {note}
          </p>
        ))}
      </div>

      {model.showGoodnessOfFit && <GoodnessOfFitCard model={model} compact={compact} />}

      {/* Gráfico OLS (solo en vista completa) */}
      {!compact && (
        <div className="pt-1">
          <RegressionChart data={model} />
        </div>
      )}
    </div>
  );
}
