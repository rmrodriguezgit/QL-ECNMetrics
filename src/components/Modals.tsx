import { useState } from 'react';
import { CircleAlert, Send, Sparkles, X } from 'lucide-react';
import { isCloudAIEnabled } from '../engine/aiStatus';
import { buildRuleInterpretation } from '../engine/interpret';
import { AIInterpretResponse, OutputPayload, RegressionResult } from '../engine/types';

export function EquationDialog({
  model,
  label,
  onClose,
}: {
  model: RegressionResult;
  label: string;
  onClose: () => void;
}) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="equation-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl rounded-xl border border-[#354c66] bg-[#121c2a] p-6 space-y-5 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="text-xs text-[#98b0c7]">Especificación del modelo · Covarianza: {model.covariance}</div>
            <h2 id="equation-title" className="text-lg font-semibold text-[#e4edf5] mt-0.5">
              {label}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar ventana de ecuación"
            className="p-1.5 rounded-md text-[#98b0c7] hover:text-white hover:bg-[#1e2d42]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="space-y-4 border-y border-[#243549] py-5">
          <div>
            <div className="text-xs text-[#98b0c7] mb-1.5">Ecuación poblacional</div>
            <div className="text-xl md:text-2xl font-mono text-[#e4edf5] break-words">
              {model.formulaPopulation}
            </div>
          </div>
          <div>
            <div className="text-xs text-[#98b0c7] mb-1.5">Ecuación estimada</div>
            <div className="text-xl md:text-2xl font-mono text-[#facc15] break-words">
              {model.formulaFitted}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono tabular-nums">
          <div>
            <span className="block text-[#98b0c7] font-sans mb-0.5">Muestra efectiva</span>
            <span className="text-sm text-[#e4edf5]">n = {model.n}</span>
          </div>
          <div>
            <span className="block text-[#98b0c7] font-sans mb-0.5">Ajuste (R²)</span>
            <span className="text-sm text-[#6cc9ac]">{model.r2.toFixed(4)}</span>
          </div>
          <div>
            <span className="block text-[#98b0c7] font-sans mb-0.5">R² ajustado</span>
            <span className="text-sm text-[#e4edf5]">{model.adjR2.toFixed(4)}</span>
          </div>
          <div>
            <span className="block text-[#98b0c7] font-sans mb-0.5">RMSE</span>
            <span className="text-sm text-[#e4edf5]">{model.rmse.toFixed(4)}</span>
          </div>
        </div>

        <div className="flex justify-end">
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 rounded-md bg-[#1e2d42] text-xs font-medium text-[#e4edf5] hover:bg-[#2a3d56] transition-colors"
          >
            Cerrar
          </button>
        </div>
      </div>
    </div>
  );
}

function sanitizeContextForAI(output: OutputPayload): unknown {
  if (output.type === 'regression') {
    const d = output.data;
    return {
      type: 'regression',
      kind: d.kind,
      yCol: d.yCol,
      xCols: d.xCols,
      covariance: d.covariance,
      n: d.n,
      r2: d.r2,
      adjR2: d.adjR2,
      rmse: d.rmse,
      fStat: d.fStat,
      fPValue: d.fPValue,
      aic: d.aic,
      bic: d.bic,
      durbinWatson: d.durbinWatson,
      firstStageF: d.firstStageF,
      formulaFitted: d.formulaFitted,
      coefficients: d.coefficients,
    };
  }
  if (output.type === 'dataset_preview') {
    return {
      type: 'dataset_preview',
      name: output.dataset.name,
      columns: output.dataset.columns,
      rowCount: output.dataset.rows.length,
      sampleRows: output.dataset.rows.slice(0, 8),
    };
  }
  if (output.type === 'normality') {
    return {
      type: 'normality',
      sourceName: output.sourceName,
      columns: output.columns.map(({ qq, ...rest }) => {
        void qq;
        return rest;
      }),
    };
  }
  if (output.type === 'scatter') {
    const { points, ...rest } = output.data;
    return { type: 'scatter', ...rest, pointCount: points.length };
  }
  if (output.type === 'time_plot') {
    const { series, ...rest } = output.data;
    return { type: 'time_plot', ...rest, first: series[0], last: series[series.length - 1] };
  }
  return output;
}

export function AIAnalystDrawer({
  nodeLabel,
  output,
  onClose,
}: {
  nodeLabel: string;
  output: OutputPayload;
  onClose: () => void;
}) {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AIInterpretResponse | null>(null);

  const runAnalysis = async (customQ?: string) => {
    const q = (customQ ?? question).trim();
    setLoading(true);
    setError(null);
    try {
      const cloudEnabled = await isCloudAIEnabled();
      if (!cloudEnabled) {
        setAnalysis(buildRuleInterpretation(nodeLabel, output, q, null));
        return;
      }
      const res = await fetch('/api/interpret', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          nodeLabel,
          context: sanitizeContextForAI(output),
          question: q,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data?.summary) {
        setAnalysis({
          ...(data as AIInterpretResponse),
          engine: data.engine || 'gemini',
          model: data.model || 'gemini-helium',
          fallbackReason: null,
        });
      } else {
        // Seamless fallback matching Cerebro Tutor & Cerebro Constructor
        setAnalysis(
          buildRuleInterpretation(
            nodeLabel,
            output,
            q,
            data.error || 'Motor IA no disponible; se usó interpretación local con las cifras calculadas.'
          )
        );
      }
    } catch {
      setAnalysis(
        buildRuleInterpretation(
          nodeLabel,
          output,
          q,
          'Sin conexión con el servidor IA; se usó interpretación local con las cifras calculadas.'
        )
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/55" onClick={onClose}>
      <aside
        className="w-full max-w-md h-full bg-[#101824] border-l border-[#354c66] flex flex-col shadow-2xl"
        aria-label="Analista econométrico IA"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="p-4 border-b border-[#243549] flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="text-[11px] text-[#a78bfa]">Analista econométrico IA</div>
            <h2 className="text-sm font-semibold text-[#e4edf5] truncate">{nodeLabel}</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar panel de IA"
            className="p-1.5 rounded-md text-[#98b0c7] hover:text-white hover:bg-[#1e2d42]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {!analysis && !loading && !error && (
            <div className="space-y-3 py-6 text-center">
              <Sparkles className="w-7 h-7 text-[#a78bfa] mx-auto" />
              <p className="text-xs text-[#98b0c7] leading-relaxed max-w-xs mx-auto">
                Envía los coeficientes, errores estándar y diagnósticos calculados de <strong className="text-[#e4edf5]">{nodeLabel}</strong> para obtener una lectura econométrica rigurosa.
              </p>
              <button
                type="button"
                onClick={() => runAnalysis('')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-[#a78bfa] text-[#0d141e] text-xs font-semibold hover:bg-[#b89eff] transition-colors"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Interpretar resultados
              </button>
            </div>
          )}

          {loading && (
            <div className="py-10 text-center space-y-2 text-xs text-[#98b0c7]">
              <div className="w-5 h-5 border-2 border-[#a78bfa] border-t-transparent rounded-full animate-spin mx-auto" />
              <p>Analizando coeficientes, p-valores y supuestos...</p>
            </div>
          )}

          {error && (
            <div className="p-3.5 rounded-lg border border-[#6e2f36] bg-[#261418] text-xs text-[#fca5a5] leading-relaxed space-y-2">
              <strong className="block font-medium">No se pudo generar la interpretación</strong>
              <p>{error}</p>
            </div>
          )}

          {analysis && !loading && (
            <div className="space-y-4 text-xs leading-relaxed">
              {analysis.fallbackReason && (
                <div className="flex items-start gap-2 rounded-md border border-[#574a32] bg-[#2a251b] px-3 py-2 text-[11px] text-[#e6cb94]">
                  <CircleAlert className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{analysis.fallbackReason}</span>
                </div>
              )}
              <div className="pb-3 border-b border-[#243549]">
                <h3 className="text-[#6cc9ac] font-semibold mb-1.5">Síntesis ejecutiva</h3>
                <p className="text-[#e4edf5]">{analysis.summary}</p>
              </div>
              <div className="pb-3 border-b border-[#243549]">
                <h3 className="text-[#e4edf5] font-semibold mb-1.5">Hallazgos cuantitativos</h3>
                <ul className="list-disc pl-4 space-y-1 text-[#cbd5e1]">
                  {analysis.findings.map((f, i) => <li key={i}>{f}</li>)}
                </ul>
              </div>
              <div className="pb-3 border-b border-[#243549]">
                <h3 className="text-[#e4edf5] font-semibold mb-1.5">Evaluación de supuestos</h3>
                <ul className="list-disc pl-4 space-y-1 text-[#cbd5e1]">
                  {analysis.assumptions.map((a, i) => <li key={i}>{a}</li>)}
                </ul>
              </div>
              <div className="pb-3 border-b border-[#243549]">
                <h3 className="text-[#f59e0b] font-semibold mb-1.5">Riesgos y limitaciones</h3>
                <ul className="list-disc pl-4 space-y-1 text-[#cbd5e1]">
                  {analysis.risks.map((r, i) => <li key={i}>{r}</li>)}
                </ul>
              </div>
              <div>
                <h3 className="text-[#60a5fa] font-semibold mb-1.5">Próximos pasos sugeridos</h3>
                <ul className="list-disc pl-4 space-y-1 text-[#cbd5e1]">
                  {analysis.nextSteps.map((n, i) => <li key={i}>{n}</li>)}
                </ul>
              </div>
              <div className="pt-2 border-t border-[#1c2b3d] text-[10px] text-[#6e88a1]">
                {analysis.engine === 'gemini'
                  ? `Redactado por ${analysis.model || 'Gemini IA'} a partir de los resultados calculados`
                  : 'Compuesto localmente con las cifras reales calculadas en el navegador'}
              </div>
            </div>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            runAnalysis(question);
          }}
          className="p-3 border-t border-[#243549] flex items-center gap-2 shrink-0"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Pregunta específica sobre el modelo..."
            aria-label="Pregunta para el analista IA"
            className="flex-1 px-3 py-2 rounded-md border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#a78bfa] focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            aria-label="Enviar consulta al analista IA"
            className="p-2 rounded-md bg-[#a78bfa] text-[#0d141e] hover:bg-[#b89eff] disabled:opacity-50"
          >
            <Send className="w-4 h-4" />
          </button>
        </form>
      </aside>
    </div>
  );
}
