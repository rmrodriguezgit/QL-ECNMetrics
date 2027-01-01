import { Fragment, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Download,
  FileText,
  HelpCircle,
  Play,
  Printer,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import { APP_VERSION } from '../engine/catalog';
import { RegressionChart } from './Charts';
import { MatrixOLSView } from './MatrixOLSView';
import { ResultView } from './ResultView';
import { GoodnessOfFitCard } from './GoodnessOfFitCard';
import {
  analyzeModelCoefficients,
  buildWorkflowFingerprint,
  computeHypothesisSteps,
  computeOutlierSummary,
  describeDatasetQuick,
  fmtNum,
  generateMarkdownReport,
  getOrderedReportSteps,
  REPORT_GLOSSARY,
  ReportStep,
} from '../engine/report';
import { ExecutionRun, Project, RegressionResult } from '../engine/types';

interface ReportViewProps {
  project: Project;
  run: ExecutionRun | null;
  isRunning: boolean;
  onRunAll: () => void;
  onBackToCanvas: () => void;
}

function downloadText(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function signBadge(status: 'coincide' | 'opuesto' | 'exploratorio') {
  if (status === 'coincide') {
    return {
      text: 'Coincide con la teoría',
      cls: 'bg-[#12332c] text-[#6cc9ac] border-[#266152]',
      Icon: CheckCircle2,
    };
  }
  if (status === 'opuesto') {
    return {
      text: 'Signo opuesto al esperado',
      cls: 'bg-[#36201a] text-[#fca5a5] border-[#7a372a]',
      Icon: AlertTriangle,
    };
  }
  return {
    text: 'Exploratorio',
    cls: 'bg-[#1c2838] text-[#98b0c7] border-[#314761]',
    Icon: HelpCircle,
  };
}

function elasticityBadgeClass(cls: string): string {
  if (cls === 'Elástica') return 'bg-[#1d2d45] text-[#7db8ff] border-[#315580]';
  if (cls === 'Unitaria') return 'bg-[#2c2a17] text-[#facc15] border-[#665c20]';
  if (cls === 'Inelástica') return 'bg-[#12332c] text-[#6cc9ac] border-[#266152]';
  if (cls === 'Razón de momios (OR)') return 'bg-[#251f3b] text-[#c4b5fd] border-[#4f3e80]';
  return 'bg-[#1f2631] text-[#98b0c7] border-[#384659]';
}

function RegressionStepReport({ step, model }: { step: ReportStep; model: RegressionResult }) {
  const econList = useMemo(() => analyzeModelCoefficients(model), [model]);
  const outlier = useMemo(() => computeOutlierSummary(model), [model]);
  const primaryCoef = model.coefficients[1];
  const hypSteps = useMemo(
    () => (primaryCoef ? computeHypothesisSteps(model, primaryCoef) : []),
    [model, primaryCoef]
  );
  const droppedRows =
    step.upstreamDataset ? Math.max(0, step.upstreamDataset.rows.length - model.n) : 0;
  const isMultiple = model.xCols.length > 1;
  const isHC = model.covariance.toLowerCase().includes('hc');

  return (
    <div className="space-y-4">
      {/* Ecuación estimada */}
      <div className="rounded-lg border border-[#245a4c] bg-[#0f2421] px-4 py-3 print:bg-[#eef7f4] print:border-[#94d3bf]">
        <div className="text-[11px] font-semibold text-[#6cc9ac] uppercase tracking-wider mb-1 print:text-[#11644d]">
          Ecuación estimada
        </div>
        <div className="font-mono text-sm sm:text-base text-[#e9fbf5] break-words print:text-[#0d141e]">
          {model.formulaFitted}
        </div>
      </div>

      {/* Anatomía en bloques (estilo PDF) */}
      <div className="rounded-xl border border-[#243549] bg-[#0d1520] p-4 sm:p-5 space-y-4 print:bg-white print:border-[#cbd5e1]">
        <div className="border-b border-[#1c2b3d] pb-2 print:border-[#e2e8f0]">
          <div className="text-[10px] font-semibold tracking-widest uppercase text-[#7fa0be]">
            Reporte · Anatomía en bloques
          </div>
          <h4 className="text-base font-semibold text-[#e4edf5] mt-0.5 print:text-[#0f172a]">
            Regresión {model.kind.toUpperCase()} de {model.yCol} sobre {model.xCols.join(', ')}
          </h4>
        </div>

        {/* 1. Pregunta y datos */}
        <section className="rounded-lg border border-[#1f3145] bg-[#111b28] p-3.5 space-y-2.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <h5 className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">1 · Pregunta y datos</h5>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <div className="rounded-md border border-[#1f3145] bg-[#0d1520] p-2.5 print:bg-white print:border-[#e2e8f0]">
              <div className="text-[11px] text-[#8fa8c1]">Respuesta (y)</div>
              <div className="text-sm font-semibold font-mono text-[#e4edf5] truncate print:text-[#0f172a]">
                {model.yCol}
              </div>
            </div>
            <div className="rounded-md border border-[#1f3145] bg-[#0d1520] p-2.5 print:bg-white print:border-[#e2e8f0]">
              <div className="text-[11px] text-[#8fa8c1]">
                {isMultiple ? `Regresores (${model.xCols.length})` : 'Regresor (x)'}
              </div>
              <div
                className="text-sm font-semibold font-mono text-[#e4edf5] truncate print:text-[#0f172a]"
                title={model.xCols.join(', ')}
              >
                {model.xCols.join(', ')}
              </div>
            </div>
            <div className="rounded-md border border-[#1f3145] bg-[#0d1520] p-2.5 print:bg-white print:border-[#e2e8f0]">
              <div className="text-[11px] text-[#8fa8c1]">Observaciones</div>
              <div className="text-sm font-semibold font-mono tabular-nums text-[#e4edf5] print:text-[#0f172a]">
                {model.n}
              </div>
            </div>
            <div className="rounded-md border border-[#1f3145] bg-[#0d1520] p-2.5 print:bg-white print:border-[#e2e8f0]">
              <div className="text-[11px] text-[#8fa8c1]">Filas excluidas</div>
              <div className="text-sm font-semibold font-mono tabular-nums text-[#e4edf5] print:text-[#0f172a]">
                {droppedRows}
              </div>
            </div>
          </div>
        </section>

        {/* 2. Método */}
        <section className="rounded-lg border border-[#1f3145] bg-[#111b28] p-3.5 space-y-2.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <h5 className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">2 · Método</h5>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            <div className="rounded-md border border-[#1f3145] bg-[#0d1520] p-3 space-y-1 print:bg-white print:border-[#e2e8f0]">
              <div className="font-mono text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
                {model.formulaPopulation}
              </div>
              <div className="text-[10px] uppercase tracking-wider text-[#6e88a1]">Qué encontramos</div>
              <p className="text-xs text-[#b8cce1] leading-relaxed print:text-[#334155]">
                Estimador que minimiza la suma de residuos al cuadrado con los {model.n} casos completos.
              </p>
            </div>
            <div className="rounded-md border border-[#1f3145] bg-[#0d1520] p-3 space-y-1 print:bg-white print:border-[#e2e8f0]">
              <div className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
                Errores estándar {isHC ? `robustos ${model.covariance}` : model.covariance}
              </div>
              <div className="text-[10px] uppercase tracking-wider text-[#6e88a1]">Qué significa</div>
              <p className="text-xs text-[#b8cce1] leading-relaxed print:text-[#334155]">
                {isHC
                  ? 'Calculados con matriz robusta HC3: la inferencia no depende de la homocedasticidad.'
                  : 'Válidos bajo el supuesto clásico de varianza constante del error (homocedasticidad).'}
              </p>
            </div>
          </div>
        </section>

        {/* 3. Resultados principales */}
        <section className="rounded-lg border border-[#1f3145] bg-[#111b28] p-3.5 space-y-4 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <h5 className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">3 · Resultados principales</h5>

          <div className="overflow-x-auto rounded-md border border-[#1f3145] bg-[#0d1520] print:bg-white print:border-[#cbd5e1]">
            <table className="w-full text-[11px] font-mono tabular-nums">
              <thead className="bg-[#121e2e] text-[#8fa8c1] border-b border-[#1f3145] print:bg-[#f1f5f9] print:text-[#334155]">
                <tr>
                  <th className="text-left px-2.5 py-2 font-sans font-medium">Término</th>
                  <th className="text-right px-2.5 py-2 font-sans font-medium">Coeficiente</th>
                  <th className="text-right px-2.5 py-2 font-sans font-medium">Error estándar</th>
                  <th className="text-right px-2.5 py-2 font-sans font-medium">
                    {model.kind === 'logit' ? 'Estadístico z' : 'Estadístico t'}
                  </th>
                  <th className="text-right px-2.5 py-2 font-sans font-medium">p-valor</th>
                  <th className="text-right px-2.5 py-2 font-sans font-medium">IC95 inf.</th>
                  <th className="text-right px-2.5 py-2 font-sans font-medium">IC95 sup.</th>
                  {isMultiple && (
                    <th className="text-right px-2.5 py-2 font-sans font-medium">VIF</th>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1a2838] print:divide-[#e2e8f0]">
                {model.coefficients.map((c) => (
                  <tr key={c.term}>
                    <td className="px-2.5 py-2 text-[#e4edf5] font-semibold print:text-[#0f172a]">{c.term}</td>
                    <td className="px-2.5 py-2 text-right text-[#6cc9ac] print:text-[#0f766e]">{fmtNum(c.estimate, 5)}</td>
                    <td className="px-2.5 py-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmtNum(c.stdError, 5)}</td>
                    <td className="px-2.5 py-2 text-right text-[#cbd5e1] print:text-[#334155]">{c.tStat.toFixed(4)}</td>
                    <td className="px-2.5 py-2 text-right text-[#cbd5e1] print:text-[#334155]">
                      {c.pValue < 0.001 ? c.pValue.toExponential(3) : c.pValue.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2 text-right text-[#98b0c7] print:text-[#475569]">{fmtNum(c.ciLow, 5)}</td>
                    <td className="px-2.5 py-2 text-right text-[#98b0c7] print:text-[#475569]">{fmtNum(c.ciHigh, 5)}</td>
                    {isMultiple && (
                      <td className="px-2.5 py-2 text-right text-[#98b0c7] print:text-[#475569]">
                        {c.vif !== undefined ? c.vif.toFixed(2) : '—'}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Signo esperado, Interpretación matemática & económica y Elasticidad */}
          <div className="space-y-3">
            <div className="text-[11px] font-semibold text-[#cbd5e1] uppercase tracking-wider print:text-[#334155]">
              Signo esperado, interpretación matemática y económica, y elasticidad
            </div>
            <div className="space-y-2.5">
              {econList.map((item) => {
                const sb = signBadge(item.expectedSign.status);
                const SignIcon = sb.Icon;
                return (
                  <div
                    key={item.term}
                    className="rounded-lg border border-[#22354b] bg-[#0d1520] p-3.5 space-y-2.5 print:bg-white print:border-[#cbd5e1]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1b2b3d] pb-2 print:border-[#e2e8f0]">
                      <div className="flex items-center gap-2 min-w-0">
                        {item.estimate >= 0 ? (
                          <TrendingUp className="w-4 h-4 text-[#6cc9ac] shrink-0" />
                        ) : (
                          <TrendingDown className="w-4 h-4 text-[#f59e0b] shrink-0" />
                        )}
                        <span className="font-mono text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
                          Pendiente de {item.term} = {fmtNum(item.estimate)}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-medium ${sb.cls}`}>
                          <SignIcon className="w-3 h-3" />
                          Esperado: {item.expectedSign.expected} · Obs: {item.expectedSign.observed} · {sb.text}
                        </span>
                        <span className={`inline-flex items-center px-2 py-0.5 rounded border text-[10px] font-medium ${elasticityBadgeClass(item.elasticity.classification)}`}>
                          {item.elasticity.classification}
                          {item.elasticity.value !== null && item.elasticity.form !== 'logit'
                            ? ` (ε = ${fmtNum(item.elasticity.value, 3)})`
                            : ''}
                        </span>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs leading-relaxed">
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7fa0be]">
                          Signo esperado según teoría
                        </div>
                        <p className="text-[#b8cce1] print:text-[#334155]">{item.expectedSign.rationale}</p>
                      </div>
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7fa0be]">
                          Interpretación matemática ({item.elasticity.formLabel})
                        </div>
                        <p className="font-mono text-[11px] text-[#d5e4f3] bg-[#121e2e] border border-[#1f3145] rounded px-2.5 py-1.5 print:bg-[#f1f5f9] print:text-[#0f172a] print:border-[#cbd5e1]">
                          {item.mathInterpretation}
                        </p>
                      </div>
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7fa0be]">
                          Interpretación económica
                        </div>
                        <p className="text-[#b8cce1] print:text-[#334155]">{item.economicInterpretation}</p>
                      </div>
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7fa0be]">
                          Elasticidad
                        </div>
                        <p className="font-mono text-[10px] text-[#6cc9ac] print:text-[#0f766e]">
                          {item.elasticity.formula}
                        </p>
                        <p className="text-[#b8cce1] print:text-[#334155]">{item.elasticity.explanation}</p>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Contraste formal de hipótesis en 8 pasos */}
          {primaryCoef && hypSteps.length > 0 && (
            <div className="rounded-lg border border-[#22354b] bg-[#0d1520] p-3.5 space-y-3 print:bg-white print:border-[#cbd5e1]">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                    primaryCoef.pValue < 0.05
                      ? 'bg-[#362c14] text-[#facc15] border-[#78611e]'
                      : 'bg-[#1c2838] text-[#98b0c7] border-[#354c66]'
                  }`}
                >
                  {primaryCoef.pValue < 0.05 ? 'Se rechaza H₀' : 'No se rechaza H₀'}
                </span>
                <span className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
                  Contraste de la pendiente de {primaryCoef.term} (H₀: β = 0)
                </span>
              </div>
              <ol className="space-y-1.5 text-xs leading-relaxed text-[#b8cce1] print:text-[#334155]">
                {hypSteps.map((hs) => (
                  <li key={hs.num}>
                    <strong className="text-[#e4edf5] print:text-[#0f172a]">
                      {hs.num}. {hs.title}.
                    </strong>{' '}
                    {hs.text}
                  </li>
                ))}
              </ol>
            </div>
          )}

          {/* Gráfico OLS con IC 95%, residuos vs y^ y distribución */}
          <div data-report-charts className="rounded-lg border border-[#1f3145] bg-[#0d1520] p-3 print:bg-white print:border-[#cbd5e1]">
            <RegressionChart data={model} />
          </div>

          {/* Métricas de ajuste */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            {(model.kind === 'logit'
              ? [
                  ['Pseudo R² (McFadden)', model.r2.toFixed(6)],
                  ['Exactitud (ajuste)', model.accuracy !== undefined ? `${(model.accuracy * 100).toFixed(1)}%` : '—'],
                  ['AIC', model.aic.toFixed(3)],
                  ['BIC', model.bic.toFixed(3)],
                ]
              : [
                  ['R²', model.r2.toFixed(6)],
                  ['R² ajustado', model.adjR2.toFixed(6)],
                  ['AIC', model.aic.toFixed(3)],
                  ['BIC', model.bic.toFixed(3)],
                ]
            ).map(([label, val]) => (
              <div
                key={label}
                className="rounded-md border border-[#1f3145] bg-[#0d1520] p-2.5 print:bg-white print:border-[#cbd5e1]"
              >
                <div className="text-[11px] text-[#8fa8c1]">{label}</div>
                <div className="text-sm font-semibold font-mono tabular-nums text-[#e4edf5] print:text-[#0f172a]">
                  {val}
                </div>
              </div>
            ))}
          </div>

          {model.showGoodnessOfFit && <GoodnessOfFitCard model={model} />}
        </section>

        {/* 4. Diagnóstico & 5. Síntesis */}
        <section className="rounded-lg border border-[#1f3145] bg-[#111b28] p-3.5 space-y-2.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <h5 className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">4 · Diagnóstico</h5>
          <div className="flex items-start gap-2.5">
            <span
              className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border shrink-0 ${
                outlier.ok
                  ? 'bg-[#12332c] text-[#6cc9ac] border-[#266152]'
                  : 'bg-[#36201a] text-[#fca5a5] border-[#7a372a]'
              }`}
            >
              {outlier.ok ? 'Éxito' : 'Alerta'}
            </span>
            <div className="space-y-0.5 text-xs">
              <div className="font-semibold text-[#e4edf5] print:text-[#0f172a]">
                Residuos atípicos (|r| &gt; 2)
              </div>
              <p className="text-[#b8cce1] print:text-[#334155]">
                {outlier.outliers} de {outlier.total} observaciones ({outlier.pct.toFixed(1)}%). {outlier.label}
              </p>
            </div>
          </div>
        </section>

        {/* 6. Conclusión */}
        <section className="rounded-lg border border-[#1f3145] bg-[#111b28] p-3.5 space-y-1.5 print:bg-[#f8fafc] print:border-[#cbd5e1]">
          <h5 className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">5 · Conclusión y siguiente paso</h5>
          <p className="text-xs text-[#b8cce1] leading-relaxed print:text-[#334155]">
            {step.summaryLine}
            {model.durbinWatson !== null ? ` Durbin–Watson = ${model.durbinWatson.toFixed(3)}.` : ''}
          </p>
        </section>
      </div>
    </div>
  );
}

export function ReportView({
  project,
  run,
  isRunning,
  onRunAll,
  onBackToCanvas,
}: ReportViewProps) {
  const steps = useMemo(() => getOrderedReportSteps(project, run), [project, run]);
  const fingerprint = useMemo(() => buildWorkflowFingerprint(project, run), [project, run]);
  const succeededCount = steps.filter((s) => s.result?.status === 'succeeded').length;
  const sourceStep = steps.find((s) => Object.keys(s.node.parameters).length >= 0 && ['simulate', 'synthetic', 'random_gen', 'wooldridge', 'worldbank', 'fred', 'yfinance', 'csv'].includes(s.node.type));
  const dateLabel = useMemo(
    () =>
      (run ? new Date(run.timestamp) : new Date()).toLocaleString('es-MX', {
        dateStyle: 'long',
        timeStyle: 'short',
      }),
    [run]
  );

  const [saving, setSaving] = useState(false);
  const [pdfStatus, setPdfStatus] = useState('');
  const savePDF = async () => {
    const bridge = (window as Window & {webkit?: {messageHandlers?: {
      saveReport?: {postMessage(title:string): Promise<boolean>}
    }}}).webkit?.messageHandlers?.saveReport;
    if (!bridge) return window.print();
    setSaving(true);
    setPdfStatus('');
    try {
      if (await bridge.postMessage(project.title || 'Informe')) setPdfStatus('PDF guardado');
    } catch (error) {
      setPdfStatus(error instanceof Error ? error.message : 'No se pudo guardar el PDF.');
    } finally {
      setSaving(false);
    }
  };

  const handleExportMd = () => {
    const md = generateMarkdownReport(project, run);
    const slug = (project.title || 'reporte')
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_|_$/g, '');
    downloadText(`${slug || 'reporte'}.md`, md, 'text/markdown;charset=utf-8');
  };

  return (
    <div className="report-page h-full overflow-y-auto bg-[#0b111a] text-[#e4edf5] print:bg-white print:text-[#0f172a]">
      <div className="max-w-5xl mx-auto p-5 sm:p-8 space-y-8 print:p-2 print:max-w-none">
        {/* Toolbar (hidden when printing) */}
        <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-[#243549] print:hidden">
          <button
            type="button"
            onClick={onBackToCanvas}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#2b3f57] bg-[#121c2a] text-xs text-[#cbd5e1] hover:border-[#6cc9ac] hover:text-white transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Volver al flujo
          </button>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={isRunning || project.nodes.length === 0}
              onClick={onRunAll}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#6cc9ac] text-[#0d141e] text-xs font-semibold hover:bg-[#7dd6ba] disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              {isRunning ? 'Calculando...' : succeededCount < steps.length ? 'Ejecutar todo' : 'Recalcular'}
            </button>
            <button
              type="button"
              onClick={handleExportMd}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#354c66] bg-[#141f2e] text-xs text-[#e4edf5] hover:border-[#6cc9ac]"
            >
              <Download className="w-3.5 h-3.5" />
              Exportar .md
            </button>
            <button
              type="button"
              disabled={saving || isRunning}
              onClick={savePDF}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#354c66] bg-[#141f2e] text-xs text-[#e4edf5] hover:border-[#6cc9ac]"
            >
              <Printer className="w-3.5 h-3.5" />
              {saving ? 'Guardando…' : 'Guardar PDF'}
            </button>
          </div>
        </div>

        {pdfStatus && <p role="status" className="print:hidden text-sm">{pdfStatus}</p>}
        {/* Portada / Cabecera del reporte (como PDF pág. 1) */}
        <header data-has-objective={project.lesson?.objective ? "true" : undefined} className="space-y-4 pb-5 border-b-2 border-[#e4edf5]/80 print:border-[#0f172a]">
          {project.lesson?.module && (
            <div className="text-xs font-semibold tracking-widest uppercase text-[#6cc9ac] print:text-[#0f766e]">
              {project.lesson.module}
            </div>
          )}
          <div className="space-y-1.5">
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#f1f5f9] print:text-[#0f172a]">
              {project.title}
            </h1>
            <p className="text-sm text-[#98b0c7] print:text-[#475569]">
              {project.lesson?.objective ??
                'Desglose completo paso a paso del flujo econométrico, verificando fórmulas, signos esperados, interpretaciones, elasticidades y diagnósticos.'}
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-2 text-xs">
            <div>
              <span className="text-[#6e88a1] block">Fecha</span>
              <span className="font-medium text-[#e4edf5] print:text-[#0f172a]">{dateLabel}</span>
            </div>
            <div>
              <span className="text-[#6e88a1] block">Datos</span>
              <span className="font-medium text-[#e4edf5] print:text-[#0f172a]">
                {sourceStep?.toolLabel ?? 'Sin fuente definida'}
              </span>
            </div>
            <div>
              <span className="text-[#6e88a1] block">Pasos calculados</span>
              <span className="font-mono font-semibold text-[#6cc9ac] print:text-[#0f766e]">
                {succeededCount} de {steps.length}
              </span>
            </div>
            <div>
              <span className="text-[#6e88a1] block">Ejecución</span>
              <span className="font-mono text-[#e4edf5] print:text-[#0f172a]">
                {run ? `${run.runId.slice(0, 7)} · ` : ''}huella {fingerprint}
              </span>
            </div>
          </div>
        </header>

        {/* Resumen del flujo */}
        <section className="space-y-3">
          <h2 className="text-base font-semibold text-[#e4edf5] print:text-[#0f172a]">Resumen del flujo</h2>
          <div className="overflow-x-auto rounded-lg border border-[#243549] bg-[#101824] print:bg-white print:border-[#cbd5e1]">
            <table className="w-full text-xs">
              <thead className="bg-[#142030] text-[#8fa8c1] border-b border-[#243549] print:bg-[#f1f5f9] print:text-[#334155]">
                <tr>
                  <th className="text-left px-3 py-2.5 w-14">Paso</th>
                  <th className="text-left px-3 py-2.5 w-52">Herramienta</th>
                  <th className="text-left px-3 py-2.5">Resultado principal</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1b293b] print:divide-[#e2e8f0]">
                {steps.map((s, idx) => {
                  const prevSection = idx > 0 ? steps[idx - 1].section : undefined;
                  const showSection = s.section && s.section !== prevSection;
                  return (
                    <Fragment key={s.node.id}>
                      {showSection && (
                        <tr className="bg-[#162334] print:bg-[#e2e8f0]">
                          <td colSpan={3} className="px-3 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#facc15] print:text-[#0f172a]">
                            {s.section}
                          </td>
                        </tr>
                      )}
                      <tr>
                        <td className="px-3 py-2.5 font-mono font-semibold text-[#6cc9ac] print:text-[#0f766e]">
                          {s.index}
                        </td>
                        <td className="px-3 py-2.5 text-[#e4edf5] font-medium print:text-[#0f172a]">
                          {s.title}
                          <span className="block text-[10px] font-normal text-[#7fa0be]">{s.toolLabel}</span>
                        </td>
                        <td className="px-3 py-2.5 text-[#b8cce1] leading-snug print:text-[#334155]">
                          {s.summaryLine}
                        </td>
                      </tr>
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {!run && (
          <div className="rounded-lg border border-dashed border-[#35516d] bg-[#101a28] p-6 text-center space-y-2.5 print:hidden">
            <FileText className="w-6 h-6 text-[#6cc9ac] mx-auto" />
            <p className="text-sm text-[#e4edf5] font-medium">Aún no se ha ejecutado el flujo</p>
            <p className="text-xs text-[#98b0c7] max-w-md mx-auto">
              Pulsa &ldquo;Ejecutar todo&rdquo; para calcular las tablas, regresiones, interpretaciones económicas, elasticidades y gráficos de cada paso.
            </p>
          </div>
        )}

        {/* Desglose paso a paso */}
        <div className="space-y-10">
          {steps.map((step, idx) => {
            const out = step.result?.output;
            const prevSection = idx > 0 ? steps[idx - 1].section : undefined;
            const showSection = step.section && step.section !== prevSection;
            const evalSteps =
              showSection && step.section?.startsWith('3 ·')
                ? steps.filter((s) => s.result?.evalResult)
                : [];
            return (
              <div key={step.node.id} className="space-y-6">
                {showSection && (
                  <div className="pt-4">
                    <div className="inline-flex items-center gap-2 px-3 py-1 rounded-md border border-[#3a4f69] bg-[#162334] text-xs font-semibold uppercase tracking-wider text-[#facc15] print:bg-[#f1f5f9] print:text-[#0f172a] print:border-[#cbd5e1]">
                      {step.section}
                    </div>
                  </div>
                )}

                {evalSteps.length >= 2 && (() => {
                  const isCls = evalSteps.some((es) => es.result!.evalResult!.isClassification);
                  if (isCls) {
                    const nnEval = evalSteps.find((es) => es.result!.evalResult!.trainLossHistory?.length)?.result?.evalResult;
                    const logitEval = evalSteps.find((es) => es.result!.evalResult!.coefficients?.length)?.result?.evalResult;
                    const isLogisticTrueDgp = project.nodes.some(
                      (n) => n.type === 'synthetic' && n.parameters.scenario === 'logistic'
                    );
                    const noteText = String(step.node.parameters.note ?? '').trim();
                    const w = 520;
                    const h = 165;
                    const pad = { top: 14, right: 16, bottom: 26, left: 46 };
                    const innerW = w - pad.left - pad.right;
                    const innerH = h - pad.top - pad.bottom;

                    return (
                      <section className="rounded-xl border border-[#245a4c] bg-[#0f1f22] p-4 space-y-4 print:bg-[#eef7f4] print:border-[#94d3bf]">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h4 className="text-sm font-semibold text-[#e9fbf5] print:text-[#0f172a]">
                            Comparativa directa fuera de muestra: Logit vs. Red Multicapa
                          </h4>
                          <span className="text-xs font-mono text-[#6cc9ac] print:text-[#0f766e]">
                            {evalSteps.map((e) => `${e.result!.evalResult!.paramCount ?? '—'} parám.`).join(' vs. ')}
                          </span>
                        </div>

                        {/* Tabla comparativa lado a lado */}
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs font-mono tabular-nums">
                            <thead className="border-b border-[#244c49] text-[#98b0c7] print:text-[#334155]">
                              <tr>
                                <th className="py-2 pr-3 text-left font-sans">Modelo</th>
                                <th className="py-2 px-2 text-left font-sans">Tipo</th>
                                <th className="py-2 px-2 text-right">Parám.</th>
                                <th className="py-2 px-2 text-right">Exactitud</th>
                                <th className="py-2 px-2 text-right">RMSE (√Brier)</th>
                                <th className="py-2 px-2 text-right">Brier</th>
                                <th className="py-2 pl-2 text-right">Log-Loss</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[#1a3435] print:divide-[#cbd5e1]">
                              {evalSteps.map((es) => {
                                const ev = es.result!.evalResult!;
                                return (
                                  <tr key={es.node.id}>
                                    <td className="py-2 pr-3 text-left font-sans font-semibold text-[#e4edf5] print:text-[#0f172a]">
                                      {ev.modelLabel}
                                    </td>
                                    <td className="py-2 px-2 text-left font-sans text-[#98b0c7] print:text-[#475569]">
                                      {ev.modelKind}
                                    </td>
                                    <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">
                                      {ev.paramCount ?? '—'}
                                    </td>
                                    <td className="py-2 px-2 text-right font-semibold text-[#6cc9ac] print:text-[#0f766e]">
                                      {ev.accuracy !== undefined ? `${(ev.accuracy * 100).toFixed(1)}%` : '—'}
                                    </td>
                                    <td className="py-2 px-2 text-right font-semibold text-[#facc15] print:text-[#0f172a]">
                                      {fmtNum(ev.rmse, 5)}
                                    </td>
                                    <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">
                                      {fmtNum(ev.brierScore ?? ev.rmse * ev.rmse, 5)}
                                    </td>
                                    <td className="py-2 pl-2 text-right text-[#60a5fa] print:text-[#0f172a]">
                                      {fmtNum(ev.logLoss ?? 0, 5)}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>

                        {/* Curvas de pérdida + Tabla de coeficientes Logit */}
                        {(nnEval?.trainLossHistory?.length || logitEval?.coefficients?.length) && (
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                            {nnEval?.trainLossHistory && nnEval.valLossHistory && (() => {
                              const tr = nnEval.trainLossHistory;
                              const va = nnEval.valLossHistory;
                              const maxY = Math.max(1e-4, ...tr, ...va) * 1.08;
                              const maxX = Math.max(2, tr.length);
                              const sx = (i: number) => pad.left + (i / Math.max(1, maxX - 1)) * innerW;
                              const sy = (v: number) => pad.top + innerH - (v / maxY) * innerH;
                              const bestX = sx(Math.max(0, (nnEval.bestEpoch ?? 1) - 1));
                              return (
                                <div className="rounded-lg border border-[#244c49] bg-[#0d1520] p-3 print:bg-white print:border-[#cbd5e1]">
                                  <div className="flex items-center justify-between text-[11px] text-[#98b0c7] mb-1.5">
                                    <span>Curvas de pérdida de la red (entropía cruzada)</span>
                                    <span className="font-mono text-[10px]">
                                      <span className="text-[#60a5fa]">— train</span>{' '}
                                      <span className="text-[#6cc9ac]">— val</span>
                                    </span>
                                  </div>
                                  <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
                                    {[0, 0.5, 1].map((t) => (
                                      <g key={t}>
                                        <line x1={pad.left} y1={pad.top + innerH * (1 - t)} x2={w - pad.right} y2={pad.top + innerH * (1 - t)} stroke="#1e2d42" strokeWidth="1" />
                                        <text x={pad.left - 6} y={pad.top + innerH * (1 - t) + 3} fill="#8fa8c1" fontSize="9" textAnchor="end" fontFamily="monospace">
                                          {(maxY * t).toFixed(2)}
                                        </text>
                                      </g>
                                    ))}
                                    <line x1={bestX} y1={pad.top} x2={bestX} y2={pad.top + innerH} stroke="#facc15" strokeWidth="1.2" strokeDasharray="3 3" />
                                    <path d={tr.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ')} fill="none" stroke="#60a5fa" strokeWidth="2" />
                                    <path d={va.map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ')} fill="none" stroke="#6cc9ac" strokeWidth="2" />
                                    <text x={pad.left + innerW / 2} y={h - 6} fill="#98b0c7" fontSize="9" textAnchor="middle">
                                      Época (mejor: {nnEval.bestEpoch} de {nnEval.epochsRun})
                                    </text>
                                  </svg>
                                </div>
                              );
                            })()}

                            {logitEval?.coefficients && (
                              <div className="rounded-lg border border-[#244c49] bg-[#0d1520] p-3 space-y-2 print:bg-white print:border-[#cbd5e1]">
                                <div className="text-[11px] text-[#98b0c7]">
                                  Coeficientes Logit MLE{isLogisticTrueDgp ? ' vs. parámetros verdaderos' : ''}
                                </div>
                                <table className="w-full text-[11px] font-mono tabular-nums">
                                  <thead className="border-b border-[#1c2b3d] text-[#98b0c7]">
                                    <tr>
                                      <th className="py-1.5 pr-2 text-left font-sans">Término</th>
                                      <th className="py-1.5 px-2 text-right">Estimado</th>
                                      {isLogisticTrueDgp && <th className="py-1.5 px-2 text-right">Verdadero</th>}
                                      <th className="py-1.5 px-2 text-right">EE</th>
                                      <th className="py-1.5 pl-2 text-right">p-valor</th>
                                    </tr>
                                  </thead>
                                  <tbody className="divide-y divide-[#1a2838]">
                                    {logitEval.coefficients.map((c) => {
                                      const trueVal = isLogisticTrueDgp
                                        ? c.term === 'Intercepto' || c.term === 'const'
                                          ? '−0.4000'
                                          : c.term === 'x'
                                            ? '+1.2000'
                                            : '—'
                                        : '—';
                                      return (
                                        <tr key={c.term}>
                                          <td className="py-1.5 pr-2 text-left text-[#e4edf5] font-semibold print:text-[#0f172a]">{c.term}</td>
                                          <td className="py-1.5 px-2 text-right text-[#6cc9ac] print:text-[#0f766e]">{fmtNum(c.estimate, 4)}</td>
                                          {isLogisticTrueDgp && (
                                            <td className="py-1.5 px-2 text-right text-[#facc15] print:text-[#854d0e]">{trueVal}</td>
                                          )}
                                          <td className="py-1.5 px-2 text-right text-[#cbd5e1] print:text-[#334155]">{fmtNum(c.stdError, 4)}</td>
                                          <td className="py-1.5 pl-2 text-right text-[#cbd5e1] print:text-[#334155]">
                                            {c.pValue < 0.001 ? '<0.001' : c.pValue.toFixed(4)}
                                          </td>
                                        </tr>
                                      );
                                    })}
                                  </tbody>
                                </table>
                              </div>
                            )}
                          </div>
                        )}

                        {noteText && (
                          <div className="rounded-md border border-[#244c49] bg-[#102725] px-3 py-2 text-xs text-[#d5e4f3] leading-relaxed print:bg-white print:text-[#1e293b] print:border-[#cbd5e1]">
                            <strong className="text-[#6cc9ac] print:text-[#0f766e]">Principio de parsimonia:</strong>{' '}
                            {noteText}
                          </div>
                        )}
                      </section>
                    );
                  }

                  const sortedEvals = [...evalSteps].sort(
                    (a, b) => (a.result!.evalResult!.rmse) - (b.result!.evalResult!.rmse)
                  );
                  const best = sortedEvals[0].result!.evalResult!;
                  const worst = sortedEvals[sortedEvals.length - 1].result!.evalResult!;
                  const improvementPct = worst.rmse > 0 ? ((worst.rmse - best.rmse) / worst.rmse) * 100 : 0;
                  const factor = best.rmse > 0 ? worst.rmse / best.rmse : 0;
                  return (
                    <section className="rounded-xl border border-[#245a4c] bg-[#0f1f22] p-4 space-y-3 print:bg-[#eef7f4] print:border-[#94d3bf]">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h4 className="text-sm font-semibold text-[#e9fbf5] print:text-[#0f172a]">
                          Comparativa directa fuera de muestra (MCO vs. Deep Learning)
                        </h4>
                        <span className="text-xs font-mono font-semibold text-[#6cc9ac] print:text-[#0f766e]">
                          {best.modelLabel} reduce RMSE {improvementPct.toFixed(1)}% ({factor.toFixed(2)}×)
                        </span>
                      </div>
                      <div className="overflow-x-auto">
                        <table className="w-full text-xs font-mono tabular-nums">
                          <thead className="border-b border-[#244c49] text-[#98b0c7] print:text-[#334155]">
                            <tr>
                              <th className="py-2 pr-3 text-left font-sans">Modelo</th>
                              <th className="py-2 px-2 text-left font-sans">Tipo</th>
                              <th className="py-2 px-2 text-right">n prueba</th>
                              <th className="py-2 px-2 text-right">RMSE prueba</th>
                              <th className="py-2 px-2 text-right">MAE prueba</th>
                              <th className="py-2 pl-2 text-right">R² prueba</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#1a3435] print:divide-[#cbd5e1]">
                            {evalSteps.map((es) => {
                              const ev = es.result!.evalResult!;
                              const isBest = ev === best;
                              return (
                                <tr key={es.node.id} className={isBest ? 'bg-[#12332c]/60 print:bg-[#d1fae5]' : ''}>
                                  <td className="py-2 pr-3 text-left font-sans font-semibold text-[#e4edf5] print:text-[#0f172a]">
                                    {ev.modelLabel}
                                    {isBest && <span className="ml-2 text-[10px] font-normal text-[#6cc9ac] print:text-[#0f766e]">Mejor</span>}
                                  </td>
                                  <td className="py-2 px-2 text-left font-sans text-[#98b0c7] print:text-[#475569]">{ev.modelKind}</td>
                                  <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">{ev.n}</td>
                                  <td className="py-2 px-2 text-right font-semibold text-[#facc15] print:text-[#0f172a]">{fmtNum(ev.rmse, 5)}</td>
                                  <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">{fmtNum(ev.mae, 5)}</td>
                                  <td className="py-2 pl-2 text-right font-semibold text-[#6cc9ac] print:text-[#0f766e]">{fmtNum(ev.r2Oos, 4)}</td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  );
                })()}

                {showSection && step.section?.startsWith('2 · Comparativa RL') && (() => {
                  const rlSteps = steps.filter((s) => s.result?.rlTabular);
                  if (rlSteps.length === 0) return null;
                  const bh = rlSteps[0].result!.rlTabular!;
                  return (
                    <section className="rounded-xl border border-[#245a4c] bg-[#0f1f22] p-4 space-y-3 print:bg-[#eef7f4] print:border-[#94d3bf]">
                      <h4 className="text-sm font-semibold text-[#e9fbf5] print:text-[#0f172a]">
                        Comparativa fuera de muestra: Agentes RL vs. Comprar y mantener
                      </h4>
                      <div className="overflow-x-auto">
                        <table className="w-full text-xs font-mono tabular-nums">
                          <thead className="border-b border-[#244c49] text-[#98b0c7] print:text-[#334155]">
                            <tr>
                              <th className="py-2 pr-3 text-left font-sans">Agente</th>
                              <th className="py-2 px-2 text-left font-sans">Algoritmo</th>
                              <th className="py-2 px-2 text-right">Costo (pb)</th>
                              <th className="py-2 px-2 text-right">Retorno prueba</th>
                              <th className="py-2 px-2 text-right">Sharpe</th>
                              <th className="py-2 px-2 text-right">Max DD</th>
                              <th className="py-2 pl-2 text-right">Cambios</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#1a3435] print:divide-[#cbd5e1]">
                            <tr className="bg-[#12202d]/50 print:bg-[#f1f5f9]">
                              <td className="py-2 pr-3 text-left font-sans text-[#94a3b8] print:text-[#475569]">Comprar y mantener (ref.)</td>
                              <td className="py-2 px-2 text-left font-sans text-[#94a3b8]">Buy &amp; Hold</td>
                              <td className="py-2 px-2 text-right text-[#94a3b8]">0</td>
                              <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">{bh.bhTotalReturnPct >= 0 ? '+' : ''}{bh.bhTotalReturnPct.toFixed(1)}%</td>
                              <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">{bh.bhSharpe.toFixed(2)}</td>
                              <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">{bh.bhMaxDdPct.toFixed(1)}%</td>
                              <td className="py-2 pl-2 text-right text-[#94a3b8]">0</td>
                            </tr>
                            {rlSteps.map((rs) => {
                              const r = rs.result!.rlTabular!;
                              return (
                                <tr key={rs.node.id}>
                                  <td className="py-2 pr-3 text-left font-sans font-semibold text-[#e4edf5] print:text-[#0f172a]">{rs.title}</td>
                                  <td className="py-2 px-2 text-left font-sans text-[#98b0c7] print:text-[#475569]">{r.methodLabel}</td>
                                  <td className="py-2 px-2 text-right text-[#cbd5e1] print:text-[#0f172a]">{r.costBps}</td>
                                  <td className={`py-2 px-2 text-right font-semibold ${r.agentTotalReturnPct >= 0 ? 'text-[#6cc9ac]' : 'text-[#fca5a5]'}`}>{r.agentTotalReturnPct >= 0 ? '+' : ''}{r.agentTotalReturnPct.toFixed(1)}%</td>
                                  <td className="py-2 px-2 text-right text-[#facc15] print:text-[#0f172a]">{r.agentSharpe.toFixed(2)}</td>
                                  <td className="py-2 px-2 text-right text-[#fca5a5] print:text-[#0f172a]">{r.agentMaxDdPct.toFixed(1)}%</td>
                                  <td className="py-2 pl-2 text-right text-[#e4edf5] print:text-[#0f172a]">{r.positionChanges}</td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  );
                })()}

              <article
                className="space-y-4 pt-4 border-t border-[#1c2b3d] break-inside-avoid-page print:border-[#cbd5e1]"
              >
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="px-2.5 py-0.5 rounded bg-[#184a3d] text-[#7df0cd] text-xs font-semibold border border-[#2a7360] print:bg-[#e6f5f0] print:text-[#0f766e]">
                    Paso {step.index}
                  </span>
                  <h3 className="text-lg font-bold text-[#f1f5f9] print:text-[#0f172a]">{step.title}</h3>
                  {step.title !== step.toolLabel && (
                    <span className="text-xs text-[#7fa0be]">{step.toolLabel}</span>
                  )}
                </div>

                <div className="space-y-1 text-xs leading-relaxed text-[#b8cce1] print:text-[#334155]">
                  <p>
                    <strong className="text-[#e4edf5] print:text-[#0f172a]">Qué hace.</strong> {step.whatItDoes}
                  </p>
                  {step.inputLabels.length > 0 && (
                    <p>
                      <strong className="text-[#e4edf5] print:text-[#0f172a]">Datos de entrada.</strong>{' '}
                      {step.inputLabels.join(', ')}.
                    </p>
                  )}
                  <p>
                    <strong className="text-[#e4edf5] print:text-[#0f172a]">Qué observar.</strong> {step.whatToObserve}
                  </p>
                </div>

                {step.formulas.length > 0 && (
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-[#e4edf5] print:text-[#0f172a]">
                      Fórmulas utilizadas
                    </div>
                    <ul className="list-disc pl-5 space-y-0.5 text-xs font-mono text-[#b8cce1] print:text-[#334155]">
                      {step.formulas.map((f, i) => (
                        <li key={i}>{f}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {step.result?.status === 'failed' && (
                  <div className="rounded-md border border-[#6e2f36] bg-[#261418] p-3 text-xs text-[#fca5a5]">
                    <strong>Error en este paso:</strong> {step.result.error}
                  </div>
                )}

                {out?.type === 'dataset_preview' && (
                  <div className="space-y-3">
                    <div className="overflow-x-auto rounded-lg border border-[#243549] bg-[#101824] print:bg-white print:border-[#cbd5e1]">
                      <div className="px-3 py-2 text-xs font-semibold text-[#e4edf5] border-b border-[#1c2b3d] print:text-[#0f172a]">
                        Primeras 6 filas de los datos ({out.dataset.rows.length} totales)
                      </div>
                      <table data-preview className="w-full text-[11px] font-mono tabular-nums">
                        <thead className="bg-[#142030] text-[#8fa8c1] print:bg-[#f1f5f9] print:text-[#334155]">
                          <tr>
                            {out.dataset.columns.map((c) => (
                              <th key={c} className="text-right first:text-left px-3 py-1.5 font-medium">
                                {c}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#1b293b] print:divide-[#e2e8f0]">
                          {out.dataset.rows.slice(0, 6).map((row, rIdx) => (
                            <tr key={rIdx}>
                              {out.dataset.columns.map((c) => (
                                <td key={c} className="text-right first:text-left px-3 py-1.5 text-[#cbd5e1] print:text-[#0f172a]">
                                  {row[c] === null || row[c] === undefined
                                    ? '—'
                                    : typeof row[c] === 'number'
                                      ? fmtNum(row[c] as number, 5)
                                      : String(row[c])}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <div className="space-y-1 text-xs text-[#b8cce1] print:text-[#334155]">
                      <div className="font-semibold text-[#e4edf5] print:text-[#0f172a]">
                        Lectura de los resultados
                      </div>
                      {describeDatasetQuick(out.dataset).map((line, idx) => (
                        <p key={idx}>{line}</p>
                      ))}
                    </div>
                  </div>
                )}

                {out?.type === 'describe' && (
                  <div className="rounded-xl border border-[#243549] bg-[#0d1520] p-4 space-y-3 print:bg-white print:border-[#cbd5e1]">
                    <div className="overflow-x-auto rounded-md border border-[#1f3145] print:border-[#cbd5e1]">
                      <table className="w-full text-[11px] font-mono tabular-nums">
                        <thead className="bg-[#121e2e] text-[#8fa8c1] print:bg-[#f1f5f9] print:text-[#334155]">
                          <tr>
                            <th className="text-left px-2.5 py-2 font-sans">Variable</th>
                            <th className="text-right px-2 py-2">n</th>
                            <th className="text-right px-2 py-2">Falt.</th>
                            <th className="text-right px-2 py-2">Media</th>
                            <th className="text-right px-2 py-2">Mediana</th>
                            <th className="text-right px-2 py-2">Desv.</th>
                            <th className="text-right px-2 py-2">Mín</th>
                            <th className="text-right px-2 py-2">Q1</th>
                            <th className="text-right px-2 py-2">Q3</th>
                            <th className="text-right px-2 py-2">Máx</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#1a2838] print:divide-[#e2e8f0]">
                          {out.stats.map((st) => (
                            <tr key={st.column}>
                              <td className="px-2.5 py-1.5 text-[#e4edf5] font-semibold print:text-[#0f172a]">{st.column}</td>
                              <td className="px-2 py-1.5 text-right">{st.n}</td>
                              <td className="px-2 py-1.5 text-right">{st.missing}</td>
                              <td className="px-2 py-1.5 text-right text-[#6cc9ac] print:text-[#0f766e]">{fmtNum(st.mean)}</td>
                              <td className="px-2 py-1.5 text-right">{fmtNum(st.median)}</td>
                              <td className="px-2 py-1.5 text-right">{fmtNum(st.std)}</td>
                              <td className="px-2 py-1.5 text-right">{fmtNum(st.min)}</td>
                              <td className="px-2 py-1.5 text-right">{fmtNum(st.q1)}</td>
                              <td className="px-2 py-1.5 text-right">{fmtNum(st.q3)}</td>
                              <td className="px-2 py-1.5 text-right">{fmtNum(st.max)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <div className="space-y-1 text-xs text-[#b8cce1] print:text-[#334155]">
                      {out.stats.map((st) => {
                        const cv = Math.abs(st.mean) > 1e-9 ? `${((st.std / Math.abs(st.mean)) * 100).toFixed(1)} %` : 'indefinido';
                        return (
                          <p key={st.column}>
                            <strong>{st.column}:</strong> media {fmtNum(st.mean)}, mediana {fmtNum(st.median)}, coeficiente de variación {cv}.
                          </p>
                        );
                      })}
                    </div>
                  </div>
                )}

                {out?.type === 'regression' && (
                  <RegressionStepReport step={step} model={out.data} />
                )}

                {out?.type === 'matrix_ols' && (
                  <div className="space-y-5">
                    <div className="rounded-xl border border-[#243549] bg-[#0d1520] p-4 print:bg-white print:border-[#cbd5e1]">
                      <MatrixOLSView data={out.data} compact />
                    </div>
                    <RegressionStepReport step={step} model={out.data.model} />
                  </div>
                )}

                {out &&
                  out.type !== 'dataset_preview' &&
                  out.type !== 'describe' &&
                  out.type !== 'regression' &&
                  out.type !== 'matrix_ols' && (
                    <div className="rounded-lg border border-[#243549] bg-[#101824] p-4 print:bg-white print:border-[#cbd5e1]">
                      <ResultView output={out} />
                    </div>
                  )}

                {step.question && (
                  <div className="rounded-md border border-[#354c66] bg-[#132030] p-3 text-xs text-[#d5e4f3] print:bg-[#f8fafc] print:text-[#1e293b] print:border-[#cbd5e1]">
                    <strong className="text-[#facc15] print:text-[#854d0e]">Pregunta de interpretación:</strong>{' '}
                    {step.question}
                  </div>
                )}
              </article>
              </div>
            );
          })}
        </div>

        {/* Cautelas y siguientes pasos */}
        <section className="space-y-2.5 pt-6 border-t border-[#243549] print:border-[#cbd5e1]">
          <h2 className="text-base font-semibold text-[#e4edf5] print:text-[#0f172a]">
            Cautelas y siguientes pasos
          </h2>
          <ul className="list-disc pl-5 space-y-1 text-xs text-[#b8cce1] leading-relaxed print:text-[#334155]">
            <li>Una pendiente significativa mide asociación condicional en la muestra; interpretarla como efecto causal requiere exogeneidad (ausencia de variables omitidas relevantes, simultaneidad y error de medición).</li>
            <li>Contrasta el signo estimado con el signo teórico esperado: un signo opuesto suele alertar sobre colinealidad, variables omitidas o sesgo de especificación.</li>
            <li>En modelos lineales, la elasticidad se evalúa en las medias muestrales; cuando las variables están centradas o con media cercana a cero, interpreta directamente la pendiente βⱼ.</li>
            <li>Conecta «Supuestos de Gauss-Markov» y «Normalidad de residuos» a la salida del modelo para revisar homocedasticidad, autocorrelación, multicolinealidad y forma funcional.</li>
          </ul>
        </section>

        {/* Cómo leer las tablas (glosario igual al PDF) */}
        <section className="space-y-3 pt-6 border-t border-[#243549] print:border-[#cbd5e1]">
          <h2 className="text-base font-semibold text-[#e4edf5] print:text-[#0f172a]">
            Cómo leer las tablas
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-4">
            {REPORT_GLOSSARY.map((g) => (
              <div key={g.term} className="space-y-0.5 text-xs leading-relaxed">
                <div className="font-semibold text-[#e4edf5] print:text-[#0f172a]">{g.term}</div>
                <p className="text-[#98b0c7] print:text-[#475569]">{g.definition}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Pie de página */}
        <footer className="pt-4 border-t border-[#243549] text-[11px] text-[#6e88a1] print:border-[#cbd5e1] print:text-[#64748b]">
          QL-ECNMetrics v{APP_VERSION} · huella {fingerprint} · Los resultados describen la muestra conectada; una asociación no demuestra causalidad.
        </footer>
      </div>
    </div>
  );
}
