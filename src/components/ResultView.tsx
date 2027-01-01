import { OutputPayload, RegressionResult } from '../engine/types';
import {
  ACFChart,
  ARForecastChart,
  BoxPlotChart,
  HistogramChart,
  KMeansChart,
  MatrixHeatmap,
  QQPlotChart,
  RegressionChart,
  ScatterChart,
  TimeSeriesChart,
} from './Charts';
import { MatrixOLSView } from './MatrixOLSView';
import { PredictView, WaldTestView } from './InferenceViews';
import { GameTheoryView } from './GameTheoryView';
import { GoodnessOfFitCard } from './GoodnessOfFitCard';
import { TechnicalChart } from './TechnicalChart';
import { MLPipelineView } from './MLPipelineView';
import { EvaluateView, NNArchitectureView, NNTrainView } from './NeuralNetViews';
import { RLTabularView } from './RLTabularView';
import {
  BVArrayView,
  BVEvalView,
  BVModelView,
  BVSeriesView,
  BVSplitView,
  BVVizView,
} from './BiasVarianceViews';
import {
  GarchView,
  MonteCarloView,
  MultiTickerView,
  PortfolioOptView,
  RiskMetricsView,
  SarimaxView,
  StatTestsView,
  VarCointView,
} from './QuantSuiteViews';

function pStars(p: number): string {
  if (!Number.isFinite(p)) return '';
  if (p < 0.01) return '***';
  if (p < 0.05) return '**';
  if (p < 0.1) return '*';
  return '';
}

function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

function RegressionTable({ data, compact = false }: { data: RegressionResult; compact?: boolean }) {
  const hasVif = !compact && data.coefficients.some((c) => typeof c.vif === 'number');
  return (
    <div className="space-y-4">
      <div className="space-y-1">
        <div className="text-xs font-mono text-[#6cc9ac] break-words">{data.formulaFitted}</div>
        <div className="text-xs text-[#98b0c7] tabular-nums">
          Covarianza: {data.covariance} · n = {data.n} · gl = {data.dfResid} · R² = {fmt(data.r2)} · R² ajust. = {fmt(data.adjR2)} · RMSE = {fmt(data.rmse)}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className={`w-full ${compact ? 'text-xs' : 'text-[11px]'} border-collapse font-mono tabular-nums`}>
          <thead>
            <tr className="text-[#98b0c7] border-b border-[#243549]">
              <th className="py-2 pr-1.5 text-left font-medium">Término</th>
              <th className="py-2 px-1 text-right font-medium">Coef.</th>
              <th className="py-2 px-1 text-right font-medium whitespace-nowrap">{compact ? 'EE' : 'Err. est.'}</th>
              {!compact && <th className="py-2 px-1 text-right font-medium">{data.kind === 'logit' ? 'z' : 't'}</th>}
              <th className="py-2 px-1 text-right font-medium whitespace-nowrap">p-valor</th>
              {!compact && <th className="py-2 px-1 text-right font-medium whitespace-nowrap">IC 95%</th>}
              {hasVif && <th className="py-2 pl-1.5 text-right font-medium">VIF</th>}
            </tr>
          </thead>
          <tbody>
            {data.coefficients.map((c) => {
              const ciDigits = Math.max(Math.abs(c.ciLow), Math.abs(c.ciHigh)) >= 1000 ? 1 : 2;
              return (
                <tr key={c.term} className="border-b border-[#1c2b3d] hover:bg-[#172334]/60">
                  <td className="py-2 pr-1.5 text-left text-[#e4edf5] font-medium whitespace-nowrap">{c.term}</td>
                  <td className="py-2 px-1 text-right text-[#facc15] whitespace-nowrap">
                    {fmt(c.estimate, compact ? 3 : 4)}
                    <span className="text-[#6cc9ac] ml-0.5">{pStars(c.pValue)}</span>
                  </td>
                  <td className="py-2 px-1 text-right text-[#cbd5e1] whitespace-nowrap">{fmt(c.stdError, compact ? 3 : 4)}</td>
                  {!compact && <td className="py-2 px-1 text-right text-[#cbd5e1] whitespace-nowrap">{fmt(c.tStat, 3)}</td>}
                  <td className={`py-2 px-1 text-right whitespace-nowrap ${c.pValue < 0.05 ? 'text-[#6cc9ac]' : 'text-[#98b0c7]'}`}>
                    {c.pValue < 0.0001 ? '<0.0001' : fmt(c.pValue, compact ? 3 : 4)}
                  </td>
                  {!compact && (
                    <td className="py-2 px-1 text-right text-[#98b0c7] whitespace-nowrap">
                      [{fmt(c.ciLow, ciDigits)}, {fmt(c.ciHigh, ciDigits)}]
                    </td>
                  )}
                  {hasVif && (
                    <td
                      className={`py-2 pl-1.5 text-right whitespace-nowrap ${
                        (c.vif ?? 0) >= 10 ? 'text-[#f87171]' : (c.vif ?? 0) >= 5 ? 'text-[#f59e0b]' : 'text-[#98b0c7]'
                      }`}
                    >
                      {c.vif !== undefined ? fmt(c.vif, 2) : '—'}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-[#98b0c7] font-mono tabular-nums">
        {data.fStat !== null && <span>F = {fmt(data.fStat, 2)} (p = {data.fPValue !== null && data.fPValue < 0.0001 ? '<0.0001' : fmt(data.fPValue)})</span>}
        <span>AIC = {fmt(data.aic, 2)}</span>
        <span>BIC = {fmt(data.bic, 2)}</span>
        {data.durbinWatson !== null && <span>DW = {fmt(data.durbinWatson, 3)}</span>}
        {data.firstStageF != null && <span>F 1ª etapa = {fmt(data.firstStageF, 2)}</span>}
        <span className="text-[#6e88a1]">Signif.: *** p&lt;0.01 · ** p&lt;0.05 · * p&lt;0.1</span>
      </div>

      {data.showGoodnessOfFit && <GoodnessOfFitCard model={data} compact={compact} />}

      {data.notes?.map((note, i) => (
        <p key={i} className="text-xs text-[#98b0c7] leading-relaxed">{note}</p>
      ))}

      {!compact && <RegressionChart data={data} />}
    </div>
  );
}

export function ResultView({ output, compact = false }: { output: OutputPayload; compact?: boolean }) {
  switch (output.type) {
    case 'dataset_preview': {
      const ds = output.dataset;
      const previewRows = ds.rows.slice(0, compact ? 6 : 14);
      return (
        <div className="space-y-3">
          <div className="text-xs text-[#98b0c7]">
            <span className="text-[#e4edf5] font-medium">{ds.name}</span> · {ds.source} · {ds.rows.length} filas · {ds.columns.length} columnas
          </div>
          {output.transformNote && <p className="text-xs text-[#6cc9ac]">{output.transformNote}</p>}
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse font-mono tabular-nums">
              <thead>
                <tr className="border-b border-[#243549] text-[#98b0c7]">
                  {ds.columns.map((c) => (
                    <th key={c} className="py-1.5 px-2 text-right first:text-left font-medium whitespace-nowrap">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {previewRows.map((row, idx) => (
                  <tr key={idx} className="border-b border-[#1c2b3d] hover:bg-[#172334]/50">
                    {ds.columns.map((c) => {
                      const val = row[c];
                      return (
                        <td key={c} className="py-1.5 px-2 text-right first:text-left text-[#cbd5e1] whitespace-nowrap">
                          {val === null || val === undefined ? <span className="text-[#6e88a1]">NA</span> : typeof val === 'number' ? val.toFixed(Math.abs(val) >= 100 || Number.isInteger(val) ? 0 : 3) : String(val)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {ds.rows.length > previewRows.length && (
            <div className="text-[11px] text-[#6e88a1]">Mostrando {previewRows.length} de {ds.rows.length} filas.</div>
          )}
        </div>
      );
    }

    case 'describe':
      return (
        <div className="space-y-2 overflow-x-auto">
          <div className="text-xs text-[#98b0c7]">Estadísticos descriptivos · {output.n} filas totales</div>
          <table className="w-full text-xs border-collapse font-mono tabular-nums">
            <thead>
              <tr className="border-b border-[#243549] text-[#98b0c7]">
                <th className="py-2 pr-3 text-left font-medium">Variable</th>
                <th className="py-2 px-2 text-right font-medium">n</th>
                <th className="py-2 px-2 text-right font-medium">Falt.</th>
                <th className="py-2 px-2 text-right font-medium">Media</th>
                <th className="py-2 px-2 text-right font-medium">Desv.</th>
                <th className="py-2 px-2 text-right font-medium">Mín.</th>
                <th className="py-2 px-2 text-right font-medium">Mediana</th>
                <th className="py-2 px-2 text-right font-medium">Máx.</th>
                <th className="py-2 pl-2 text-right font-medium">Asim.</th>
              </tr>
            </thead>
            <tbody>
              {output.stats.map((s) => (
                <tr key={s.column} className="border-b border-[#1c2b3d] hover:bg-[#172334]/50">
                  <td className="py-2 pr-3 text-left text-[#e4edf5] font-medium whitespace-nowrap">{s.column}</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{s.n}</td>
                  <td className="py-2 px-2 text-right text-[#98b0c7]">{s.missing}</td>
                  <td className="py-2 px-2 text-right text-[#6cc9ac]">{fmt(s.mean, 2)}</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{fmt(s.std, 2)}</td>
                  <td className="py-2 px-2 text-right text-[#98b0c7]">{fmt(s.min, 2)}</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{fmt(s.median, 2)}</td>
                  <td className="py-2 px-2 text-right text-[#98b0c7]">{fmt(s.max, 2)}</td>
                  <td className="py-2 pl-2 text-right text-[#98b0c7]">{fmt(s.skewness, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );

    case 'scatter':
      return <ScatterChart data={output.data} />;
    case 'histogram':
      return <HistogramChart data={output.data} />;
    case 'boxplot':
      return <BoxPlotChart data={output.data} />;
    case 'time_plot':
      return <TimeSeriesChart data={output.data} />;
    case 'matrix':
      return <MatrixHeatmap data={output.data} />;
    case 'regression':
      return <RegressionTable data={output.data} compact={compact} />;
    case 'matrix_ols':
      return <MatrixOLSView data={output.data} compact={compact} />;
    case 'kmeans':
      return <KMeansChart data={output.data} />;
    case 'acf':
      return <ACFChart data={output.data} />;
    case 'arima':
      return <ARForecastChart data={output.data} />;

    case 'normality':
      return (
        <div className="space-y-4">
          <div className="text-xs text-[#98b0c7]">Evaluación de normalidad · {output.sourceName}</div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse font-mono tabular-nums">
              <thead>
                <tr className="border-b border-[#243549] text-[#98b0c7]">
                  <th className="py-2 pr-3 text-left font-medium">Variable</th>
                  <th className="py-2 px-2 text-right font-medium">n</th>
                  <th className="py-2 px-2 text-right font-medium">Asim.</th>
                  <th className="py-2 px-2 text-right font-medium">Curt. exc.</th>
                  <th className="py-2 px-2 text-right font-medium">Jarque–Bera (p)</th>
                  <th className="py-2 px-2 text-right font-medium">Shapiro W (p)</th>
                  <th className="py-2 pl-2 text-left font-medium">Conclusión 5%</th>
                </tr>
              </thead>
              <tbody>
                {output.columns.map((c) => (
                  <tr key={c.column} className="border-b border-[#1c2b3d]">
                    <td className="py-2 pr-3 text-left text-[#e4edf5] font-medium">{c.column}</td>
                    <td className="py-2 px-2 text-right text-[#cbd5e1]">{c.n}</td>
                    <td className="py-2 px-2 text-right text-[#cbd5e1]">{fmt(c.skewness, 3)}</td>
                    <td className="py-2 px-2 text-right text-[#cbd5e1]">{fmt(c.excessKurtosis, 3)}</td>
                    <td className="py-2 px-2 text-right text-[#cbd5e1] whitespace-nowrap">{fmt(c.jarqueBera, 2)} ({fmt(c.jbPValue, 3)})</td>
                    <td className="py-2 px-2 text-right text-[#cbd5e1] whitespace-nowrap">{fmt(c.shapiroW, 3)} ({fmt(c.shapiroPValue, 3)})</td>
                    <td className={`py-2 pl-2 text-left font-sans ${c.isNormal5pct ? 'text-[#6cc9ac]' : 'text-[#f59e0b]'}`}>
                      {c.isNormal5pct ? 'No se rechaza normalidad' : 'Evidencia de no normalidad'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!compact && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {output.columns.map((c) => (
                <QQPlotChart key={c.column} col={c} />
              ))}
            </div>
          )}
        </div>
      );

    case 'diagnostics': {
      const d = output.data;
      return (
        <div className="space-y-4">
          <div className="text-xs text-[#98b0c7]">
            Auditoría de supuestos · <span className="text-[#e4edf5] font-medium">{d.modelLabel}</span> · n={d.n}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-y border-[#243549] py-3 text-xs font-mono tabular-nums">
            <div>
              <div className="text-[#98b0c7] font-sans mb-1">Breusch–Pagan</div>
              <div className="text-sm text-[#e4edf5]">{d.breuschPaganLM !== null ? fmt(d.breuschPaganLM, 2) : '—'}</div>
              <div className="text-[#98b0c7]">p = {d.breuschPaganP !== null ? fmt(d.breuschPaganP, 4) : '—'}</div>
            </div>
            <div>
              <div className="text-[#98b0c7] font-sans mb-1">Jarque–Bera</div>
              <div className="text-sm text-[#e4edf5]">{fmt(d.jarqueBera, 2)}</div>
              <div className="text-[#98b0c7]">p = {fmt(d.jarqueBeraP, 4)}</div>
            </div>
            <div>
              <div className="text-[#98b0c7] font-sans mb-1">Durbin–Watson</div>
              <div className="text-sm text-[#e4edf5]">{d.durbinWatson !== null ? fmt(d.durbinWatson, 3) : '—'}</div>
              <div className="text-[#98b0c7]">Ref. ≈ 2.000</div>
            </div>
            <div>
              <div className="text-[#98b0c7] font-sans mb-1">VIF máximo</div>
              <div className="text-sm text-[#e4edf5]">{d.maxVIF !== null ? fmt(d.maxVIF, 2) : '—'}</div>
              <div className="text-[#98b0c7]">Alerta ≥ 10</div>
            </div>
          </div>
          <div className="space-y-2">
            {d.flags.map((f, i) => (
              <div key={i} className="text-xs leading-relaxed pb-2 border-b border-[#1c2b3d] last:border-b-0">
                <span
                  className={`font-medium mr-2 ${
                    f.severity === 'ok' ? 'text-[#6cc9ac]' : f.severity === 'warn' ? 'text-[#f59e0b]' : 'text-[#f87171]'
                  }`}
                >
                  {f.severity === 'ok' ? 'Correcto' : f.severity === 'warn' ? 'Atención' : 'Alerta'} · {f.title}
                </span>
                <span className="text-[#98b0c7]">{f.detail}</span>
              </div>
            ))}
          </div>
        </div>
      );
    }

    case 'pca':
      return (
        <div className="space-y-2 overflow-x-auto">
          <div className="text-xs text-[#98b0c7]">Componentes principales estandarizados · n={output.data.n}</div>
          <table className="w-full text-xs border-collapse font-mono tabular-nums">
            <thead>
              <tr className="border-b border-[#243549] text-[#98b0c7]">
                <th className="py-2 pr-3 text-left font-medium">Comp.</th>
                <th className="py-2 px-2 text-right font-medium">Autovalor</th>
                <th className="py-2 px-2 text-right font-medium">% Varianza</th>
                <th className="py-2 px-2 text-right font-medium">% Acum.</th>
                {output.data.columns.map((c) => (
                  <th key={c} className="py-2 px-2 text-right font-medium">{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {output.data.components.map((comp) => (
                <tr key={comp.name} className="border-b border-[#1c2b3d]">
                  <td className="py-2 pr-3 text-left text-[#e4edf5] font-medium">{comp.name}</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{fmt(comp.eigenvalue, 3)}</td>
                  <td className="py-2 px-2 text-right text-[#6cc9ac]">{(comp.varianceRatio * 100).toFixed(1)}%</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{(comp.cumulativeRatio * 100).toFixed(1)}%</td>
                  {comp.loadings.map((l, idx) => (
                    <td key={idx} className="py-2 px-2 text-right text-[#98b0c7]">{fmt(l, 3)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );

    case 'adf':
      return (
        <div className="space-y-3 text-xs">
          <div className="text-[#e4edf5] font-medium">
            Pruebas de estacionariedad (ADF / KPSS): {output.data.column} (n={output.data.n})
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 py-3 border-y border-[#243549] font-mono tabular-nums">
            <div><span className="block text-[#98b0c7] font-sans">ADF τ</span>{fmt(output.data.tauStat, 3)}</div>
            <div><span className="block text-[#98b0c7] font-sans">Crítico 5%</span>{fmt(output.data.critical5pct, 2)}</div>
            <div><span className="block text-[#98b0c7] font-sans">p-valor aprox.</span>{fmt(output.data.pValueApprox, 3)}</div>
            <div><span className="block text-[#98b0c7] font-sans">Coef. γ</span>{fmt(output.data.gamma, 4)}</div>
          </div>
          {output.data.kpss && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 py-2.5 border-b border-[#243549] font-mono tabular-nums">
              <div><span className="block text-[#98b0c7] font-sans">KPSS stat (lags={output.data.kpss.lags})</span>{fmt(output.data.kpss.stat, 4)}</div>
              <div><span className="block text-[#98b0c7] font-sans">Crítico 5% / 1%</span>{fmt(output.data.kpss.critical5pct, 3)} / {fmt(output.data.kpss.critical1pct, 3)}</div>
              <div><span className="block text-[#98b0c7] font-sans">p-valor aprox.</span>{fmt(output.data.kpss.pValueApprox, 3)}</div>
              <div className={`font-sans ${output.data.kpss.stationary5pct ? 'text-[#6cc9ac]' : 'text-[#f59e0b]'}`}>
                <span className="block text-[#98b0c7]">H₀: estacionaria</span>
                {output.data.kpss.stationary5pct ? 'No se rechaza' : 'Se rechaza'}
              </div>
            </div>
          )}
          <p className={output.data.stationary5pct && (output.data.kpss?.stationary5pct ?? true) ? 'text-[#6cc9ac]' : 'text-[#f59e0b]'}>
            {output.data.jointDiagnosis ??
              (output.data.stationary5pct
                ? 'Se rechaza raíz unitaria al 5%: evidencia de serie estacionaria.'
                : 'No se rechaza raíz unitaria al 5%: conviene diferenciar la serie.')}
          </p>
        </div>
      );

    case 'mean_ci':
      return (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
          <div><span className="block text-[#98b0c7] font-sans">Media ({output.data.column})</span>{fmt(output.data.mean, 3)}</div>
          <div><span className="block text-[#98b0c7] font-sans">Error estándar</span>{fmt(output.data.stdError, 3)}</div>
          <div><span className="block text-[#98b0c7] font-sans">IC {Math.round(output.data.level * 100)}%</span>[{fmt(output.data.low, 2)}, {fmt(output.data.high, 2)}]</div>
          <div><span className="block text-[#98b0c7] font-sans">n / t crítico</span>{output.data.n} / {fmt(output.data.tCrit, 3)}</div>
        </div>
      );

    case 'paired_test':
      return (
        <div className="space-y-2 text-xs">
          <div className="text-[#e4edf5] font-medium">Prueba t pareada: {output.data.colA} − {output.data.colB}</div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 py-2 border-y border-[#243549] font-mono tabular-nums">
            <div><span className="block text-[#98b0c7] font-sans">Diferencia media</span>{fmt(output.data.meanDiff, 3)}</div>
            <div><span className="block text-[#98b0c7] font-sans">t</span>{fmt(output.data.tStat, 3)}</div>
            <div><span className="block text-[#98b0c7] font-sans">p-valor</span>{fmt(output.data.pValue, 4)}</div>
            <div><span className="block text-[#98b0c7] font-sans">IC 95%</span>[{fmt(output.data.ciLow, 2)}, {fmt(output.data.ciHigh, 2)}]</div>
          </div>
        </div>
      );

    case 'wald_test':
      return <WaldTestView data={output.data} compact={compact} />;

    case 'predict':
      return <PredictView data={output.data} compact={compact} />;

    case 'game_theory':
      return <GameTheoryView data={output.data} compact={compact} />;

    case 'technical_analysis':
      return <TechnicalChart data={output.data} compact={compact} />;

    case 'ml_pipeline':
      return <MLPipelineView data={output.data} compact={compact} />;

    case 'multi_ticker':
      return <MultiTickerView data={output.data} compact={compact} />;
    case 'portfolio_opt':
      return <PortfolioOptView data={output.data} compact={compact} />;
    case 'sarimax_model':
      return <SarimaxView data={output.data} />;
    case 'garch_model':
      return <GarchView data={output.data} />;
    case 'var_coint':
      return <VarCointView data={output.data} />;
    case 'risk_metrics':
      return <RiskMetricsView data={output.data} />;
    case 'stat_tests':
      return <StatTestsView data={output.data} />;
    case 'monte_carlo':
      return <MonteCarloView data={output.data} />;
    case 'nn_architecture':
      return <NNArchitectureView data={output.data} compact={compact} />;
    case 'nn_train':
      return <NNTrainView data={output.data} compact={compact} />;
    case 'evaluate':
      return <EvaluateView data={output.data} compact={compact} />;
    case 'rl_tabular':
      return <RLTabularView data={output.data} compact={compact} />;
    case 'bv_series':
      return <BVSeriesView data={output.data} compact={compact} />;
    case 'bv_array':
      return <BVArrayView data={output.data} />;
    case 'bv_split':
      return <BVSplitView data={output.data} />;
    case 'bv_model':
      return <BVModelView data={output.data} compact={compact} />;
    case 'bv_eval':
      return <BVEvalView data={output.data} />;
    case 'bv_viz':
      return <BVVizView data={output.data} compact={compact} />;

    case 'compare_models':
      return (
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse font-mono tabular-nums">
            <thead>
              <tr className="border-b border-[#243549] text-[#98b0c7]">
                <th className="py-2 pr-3 text-left font-medium">Modelo</th>
                <th className="py-2 px-2 text-left font-medium">Estimador</th>
                <th className="py-2 px-2 text-right font-medium">n</th>
                <th className="py-2 px-2 text-right font-medium">R²</th>
                <th className="py-2 px-2 text-right font-medium">R² aj.</th>
                <th className="py-2 px-2 text-right font-medium">RMSE</th>
                <th className="py-2 px-2 text-right font-medium">AIC</th>
                <th className="py-2 pl-2 text-right font-medium">BIC</th>
              </tr>
            </thead>
            <tbody>
              {output.data.models.map((m) => (
                <tr key={m.id} className="border-b border-[#1c2b3d]">
                  <td className="py-2 pr-3 text-left text-[#e4edf5] font-sans font-medium">{m.label}</td>
                  <td className="py-2 px-2 text-left text-[#98b0c7] font-sans">{m.kind}</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{m.n}</td>
                  <td className="py-2 px-2 text-right text-[#6cc9ac]">{fmt(m.r2)}</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{fmt(m.adjR2)}</td>
                  <td className="py-2 px-2 text-right text-[#facc15]">{fmt(m.rmse)}</td>
                  <td className="py-2 px-2 text-right text-[#cbd5e1]">{fmt(m.aic, 2)}</td>
                  <td className="py-2 pl-2 text-right text-[#cbd5e1]">{fmt(m.bic, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );

    case 'report':
      return (
        <div className="space-y-3 text-xs">
          <div className="text-sm font-semibold text-[#e4edf5]">{output.data.title}</div>
          <p className="text-[#cbd5e1] leading-relaxed">{output.data.summary}</p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 py-3 border-y border-[#243549] font-mono tabular-nums">
            {output.data.metrics.map((m) => (
              <div key={m.label}>
                <span className="block text-[#98b0c7] font-sans text-[11px]">{m.label}</span>
                <span className="text-sm text-[#6cc9ac]">{m.value}</span>
              </div>
            ))}
          </div>
          <ul className="space-y-1.5 text-[#98b0c7] list-disc pl-4">
            {output.data.bullets.map((b, i) => (
              <li key={i}>{b}</li>
            ))}
          </ul>
        </div>
      );
  }
}
