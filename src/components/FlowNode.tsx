import { useEffect, useRef, useState } from 'react';
import { Handle, Position, NodeProps } from '@xyflow/react';
import { Eye, EyeOff, Pencil, SlidersHorizontal } from 'lucide-react';
import { ACCENT_COLORS, NODE_CATALOG } from '../engine/catalog';
import { NodeExecutionResult, NodeKind } from '../engine/types';

export interface FlowNodeData {
  kind: NodeKind;
  label: string;
  visible: boolean;
  result?: NodeExecutionResult;
  onToggleVisibility: (id: string) => void;
  onPortDoubleClick: (id: string, port: string, x: number, y: number) => void;
  onRename?: (id: string, label: string) => void;
  onInspect?: (id: string) => void;
  isActiveStep?: boolean;
  [key: string]: unknown;
}

function summarizeNodeResult(res?: NodeExecutionResult): string {
  if (!res) return 'Sin ejecutar';
  if (res.status === 'failed') return 'Error en cálculo';
  if (res.status === 'skipped') return 'Omitido';
  const out = res.output;
  if (!out) return 'Listo';
  switch (out.type) {
    case 'dataset_preview':
      return `${out.dataset.rows.length} filas · ${out.dataset.columns.length} cols`;
    case 'describe':
      return `${out.stats.length} variables · n=${out.n}`;
    case 'regression':
      return `R²=${out.data.r2.toFixed(3)} · n=${out.data.n}`;
    case 'matrix_ols':
      return `β̂ (${out.data.n}×${out.data.k}) · R²=${out.data.model.r2.toFixed(3)}`;
    case 'scatter':
      return `r=${out.data.corr.toFixed(3)} · R²=${out.data.r2.toFixed(3)}`;
    case 'histogram':
      return `${out.data.bins.length} bins · n=${out.data.n}`;
    case 'boxplot':
      return `${out.data.outliers.length} atípicos`;
    case 'time_plot':
      return `${out.data.n} períodos`;
    case 'matrix':
      return `${out.data.columns.length}×${out.data.columns.length} · n=${out.data.n}`;
    case 'normality':
      return `${out.columns.length} prueba${out.columns.length === 1 ? '' : 's'} Q–Q`;
    case 'diagnostics':
      return `${out.data.flags.length} chequeos`;
    case 'kmeans':
      return `k=${out.data.k} · sil=${out.data.silhouette.toFixed(2)}`;
    case 'pca':
      return `PC1 ${(out.data.components[0]?.varianceRatio * 100 || 0).toFixed(0)}%`;
    case 'arima':
      return `AR(${out.data.p}) · +${out.data.horizon}`;
    case 'acf':
      return `${out.data.maxLag} rezagos`;
    case 'adf':
      return out.data.kpss
        ? `ADF=${out.data.tauStat.toFixed(2)} · KPSS=${out.data.kpss.stat.toFixed(2)}`
        : `τ=${out.data.tauStat.toFixed(2)}`;
    case 'mean_ci':
      return `μ=${out.data.mean.toFixed(2)}`;
    case 'paired_test':
      return `p=${out.data.pValue.toFixed(3)}`;
    case 'wald_test':
      return `W=${out.data.waldChi2.toFixed(2)} · F=${out.data.fStat.toFixed(2)}`;
    case 'predict':
      return `ŷ₀=${out.data.yHat.toFixed(2)}`;
    case 'compare_models':
      return `${out.data.models.length} modelos`;
    case 'game_theory': {
      const gt = out.data;
      if (gt.model === 'nash_2x2') return `Nash 2×2 · ${gt.pureEquilibria.length} puros`;
      if (gt.model === 'cournot') return `Cournot · Q*=${gt.qTotal.toFixed(1)}`;
      if (gt.model === 'stackelberg') return `Stackelberg · π₁=${gt.pi1.toFixed(0)}`;
      if (gt.model === 'bertrand') return `Bertrand · P*=${gt.p1.toFixed(1)}`;
      if (gt.model === 'zero_sum') return `Minimax · v*=${gt.value.toFixed(2)}`;
      if (gt.model === 'repeated_pd') return `Repetido · δ=${gt.delta.toFixed(2)}`;
      if (gt.model === 'auction') return `Subasta · E[R]=${gt.expectedRevenueSPSB.toFixed(1)}`;
      if (gt.model === 'replicator') return `ESS · x(T)=${(gt.finalX * 100).toFixed(0)}%`;
      return `Shapley · v(N)=${gt.grandValue.toFixed(1)}`;
    }
    case 'technical_analysis': {
      const ta = out.data;
      return `${ta.generatedColumns.length} cols · n=${ta.dataset.rows.length}${ta.antiLeakageApplied ? ' · shift(1)' : ''}`;
    }
    case 'ml_pipeline': {
      const mp = out.data;
      const p = mp.pipeline;
      if (p.diagnostic) {
        const tag =
          p.diagnostic.status === 'overfitting'
            ? 'Sobreajuste'
            : p.diagnostic.status === 'underfitting'
              ? 'Subajuste'
              : 'Buen ajuste';
        return `${p.modelName ?? mp.stage} · ${tag}`;
      }
      if (mp.layerInspection) {
        return `${mp.layerInspection.layerType}(${mp.layerInspection.units}) · ${mp.layerInspection.activation}`;
      }
      return mp.summaryCards[0] ? `${mp.summaryCards[0].label}: ${mp.summaryCards[0].value}` : mp.title;
    }
    case 'multi_ticker':
      return `${out.data.tickers.length} tickers · ${out.data.dates.length} ses.`;
    case 'portfolio_opt': {
      const ms = out.data.portfolios.find((p) => p.id === 'max_sharpe');
      return `Max Sharpe ${ms ? ms.sharpe.toFixed(2) : '—'} · ${out.data.tickers.length} act.`;
    }
    case 'sarimax_model':
      return `${out.data.specLabel} · AIC ${out.data.aic.toFixed(1)}`;
    case 'garch_model':
      return `${out.data.variant}(${out.data.dist}) · AIC ${out.data.aic.toFixed(1)}`;
    case 'var_coint':
      return `VAR(${out.data.lags}) · ${out.data.cols.length} series`;
    case 'risk_metrics':
      return `${out.data.rows.length} activos/carteras`;
    case 'stat_tests':
      return `${out.data.items.length} serie(s) auditada(s)`;
    case 'monte_carlo':
      return `${out.data.method.toUpperCase()} · P(gan.) ${out.data.probGainPct.toFixed(0)}%`;
    case 'nn_architecture':
      return `${out.data.network.hiddenCount} ocultas · ${out.data.network.totalParams} params${out.data.network.complete ? ' · lista' : ''}`;
    case 'nn_train':
      if (out.data.architecture.task === 'clasificacion' && out.data.valAcc !== undefined) {
        return `Ép. ${out.data.bestEpoch}/${out.data.epochsRun} · Acc ${(out.data.valAcc * 100).toFixed(1)}%`;
      }
      return `Ép. ${out.data.bestEpoch}/${out.data.epochsRun} · R²v=${out.data.valR2.toFixed(3)}`;
    case 'evaluate':
      if (out.data.isClassification && out.data.accuracy !== undefined) {
        return `Acc ${(out.data.accuracy * 100).toFixed(1)}% · √Brier=${out.data.rmse.toFixed(4)}`;
      }
      return `RMSE=${out.data.rmse.toFixed(4)} · n=${out.data.n}`;
    case 'rl_tabular':
      return `${out.data.methodLabel} (${out.data.costBps}pb) · ${out.data.agentTotalReturnPct >= 0 ? '+' : ''}${out.data.agentTotalReturnPct.toFixed(1)}%`;
    case 'bv_series':
      return `${out.data.ticker} · ${out.data.resampleRule} · ${out.data.shape}`;
    case 'bv_array':
      return `X[${out.data.rangeMin},${out.data.rangeMax}] · ${out.data.shape}`;
    case 'bv_split':
      return `${out.data.xTr.length}/${out.data.xVa.length}/${out.data.xTe.length}${out.data.zeroLeakageApplied ? ' · sin fuga' : ''}`;
    case 'bv_model':
      return `MSE=${out.data.metricsTr.mse.toFixed(4)} · ${out.data.totalParams} p.`;
    case 'bv_eval':
      return `${out.data.rows.length} modelos · Guardia 1D OK`;
    case 'bv_viz':
      return `${out.data.models.length} curva${out.data.models.length === 1 ? '' : 's'} · n=${out.data.xAll.length}`;
    case 'report':
      return 'Resumen listo';
  }
}

function portColor(portType: string): string {
  if (portType === 'FittedModel' || portType === 'BVModel') return '#a78bfa';
  if (portType === 'MLPipeline' || portType === 'Network') return '#f59e0b';
  if (portType === 'MultiTicker' || portType === 'BVSplit') return '#38bdf8';
  if (portType === 'Portfolio') return '#f472b6';
  if (portType === 'Result') return '#60a5fa';
  return '#6cc9ac';
}

export function FlowNode({ id, data, selected }: NodeProps) {
  const nd = data as FlowNodeData;
  const def = NODE_CATALOG[nd.kind];
  const accent = def ? ACCENT_COLORS[def.accent] : '#94a3b8';
  const inputs = def ? Object.entries(def.inputs) : [];
  const outputs = def ? Object.entries(def.outputs) : [];
  const failed = nd.result?.status === 'failed';
  const succeeded = nd.result?.status === 'succeeded';
  const isCustomName = Boolean(def && nd.label && nd.label !== def.label);

  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(nd.label);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (editing) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [editing]);

  const commitRename = () => {
    const trimmed = draft.trim();
    if (nd.onRename) {
      nd.onRename(id, trimmed || def?.label || nd.label);
    }
    setEditing(false);
  };

  return (
    <div
      className={`group relative min-w-[205px] max-w-[235px] rounded-lg bg-[#141f2e] border transition-colors ${
        selected
          ? 'border-[#6cc9ac] shadow-[0_0_0_1px_rgba(108,201,172,0.35)]'
          : failed
            ? 'border-[#f87171]'
            : nd.isActiveStep
              ? 'border-[#facc15]'
              : 'border-[#2b3f57] hover:border-[#3e5877]'
      }`}
    >
      {/* Subtle 2px top accent hairline */}
      <div className="h-[2px] w-full rounded-t-lg" style={{ backgroundColor: failed ? '#f87171' : accent }} />

      <div className="px-3 py-2.5 space-y-1.5">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 flex-1">
            <div className="text-[11px] text-[#8fa8c1] leading-tight truncate">
              {isCustomName ? def.label : (def?.category ?? 'Nodo')}
            </div>
            {editing ? (
              <input
                ref={inputRef}
                type="text"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onBlur={commitRename}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === 'Enter') commitRename();
                  if (e.key === 'Escape') {
                    setDraft(nd.label);
                    setEditing(false);
                  }
                }}
                onMouseDown={(e) => e.stopPropagation()}
                onClick={(e) => e.stopPropagation()}
                aria-label={`Renombrar ${nd.label}`}
                className="nodrag nopan mt-0.5 w-full rounded border border-[#6cc9ac] bg-[#0f1722] px-1.5 py-0.5 text-[12px] font-semibold text-[#e4edf5] focus:outline-none"
              />
            ) : (
              <div
                onDoubleClick={(e) => {
                  if (!nd.onRename) return;
                  e.stopPropagation();
                  setDraft(nd.label);
                  setEditing(true);
                }}
                title="Doble clic para renombrar esta herramienta"
                className="flex items-center gap-1 group/title cursor-text"
              >
                <span className="text-[13px] font-semibold text-[#e4edf5] leading-snug truncate">{nd.label}</span>
                {nd.onRename && (
                  <Pencil className="w-2.5 h-2.5 shrink-0 text-[#6e88a1] opacity-0 group-hover/title:opacity-100 transition-opacity" />
                )}
              </div>
            )}
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {nd.onInspect && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  nd.onInspect!(id);
                }}
                aria-label={`Inspeccionar ${nd.label}`}
                title="Inspeccionar parámetros y métricas"
                className="shrink-0 p-1 rounded border border-[#243549] bg-[#0f1722] text-[#8fa8c1] hover:text-[#6cc9ac] hover:border-[#3b6f5e] transition-colors"
              >
                <SlidersHorizontal className="w-3.5 h-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                nd.onToggleVisibility(id);
              }}
              aria-label={nd.visible ? `Ocultar salida de ${nd.label}` : `Mostrar salida de ${nd.label}`}
              title={nd.visible ? 'Visible en Resultados' : 'Oculto en Resultados'}
              className={`shrink-0 p-1 rounded border transition-colors ${
                nd.visible
                  ? 'border-[#3b6f5e] bg-[#1a352c] text-[#6cc9ac]'
                  : 'border-[#243549] bg-[#0f1722] text-[#6e88a1] hover:text-[#cbd5e1]'
              }`}
            >
              {nd.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            </button>
          </div>
        </div>

        <div
          className={`text-[11px] font-mono tabular-nums pt-1 border-t border-[#1e2d42] truncate ${
            failed ? 'text-[#f87171]' : succeeded ? 'text-[#9bdcc6]' : 'text-[#6e88a1]'
          }`}
        >
          {summarizeNodeResult(nd.result)}
        </div>
        {(nd.result?.durationMs !== undefined || nd.result?.shape) && (
          <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-[#6e88a1]">
            <span className="truncate">{nd.result?.shape ?? ''}</span>
            {nd.result?.durationMs !== undefined && (
              <span className="shrink-0 tabular-nums">{nd.result.durationMs} ms</span>
            )}
          </div>
        )}
      </div>

      {/* Input handles */}
      {inputs.map(([port, portType], idx) => (
        <Handle
          key={`in-${port}`}
          id={port}
          type="target"
          position={Position.Left}
          style={{
            top: inputs.length === 1 ? '50%' : `${Math.round(((idx + 1) / (inputs.length + 1)) * 100)}%`,
            backgroundColor: portColor(portType),
          }}
          title={`Entrada: ${port} (${portType})`}
        />
      ))}

      {/* Output handles */}
      {outputs.map(([port, portType], idx) => (
        <Handle
          key={`out-${port}`}
          id={port}
          type="source"
          position={Position.Right}
          onDoubleClick={(e) => {
            e.stopPropagation();
            nd.onPortDoubleClick(id, port, e.clientX, e.clientY);
          }}
          style={{
            top: outputs.length === 1 ? '50%' : `${Math.round(((idx + 1) / (outputs.length + 1)) * 100)}%`,
            backgroundColor: portColor(portType),
          }}
          title={`Salida: ${port} (${portType}) · Doble clic para sugerencias`}
        />
      ))}
    </div>
  );
}
