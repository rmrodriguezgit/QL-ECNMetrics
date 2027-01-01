import { AIInterpretResponse, OutputPayload } from './types';

function fmt(n: number | null | undefined, digits = 4): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  return n.toFixed(digits);
}

function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return '—';
  return p < 0.0001 ? '<0.0001' : p.toFixed(4);
}

function fold(text: string): string {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

/**
 * Deterministic rule-based econometric interpreter mirroring QL-EconometricsIA's
 * engine/quantlabs/brain/interpret.py fallback. Reads ONLY real computed numbers
 * from OutputPayload and never invents figures or p-values.
 */
export function buildRuleInterpretation(
  nodeLabel: string,
  output: OutputPayload,
  question?: string,
  fallbackReason: string | null = null
): AIInterpretResponse {
  const q = fold(question ?? '');
  const withMeta = (base: Omit<AIInterpretResponse, 'engine' | 'model' | 'fallbackReason'>): AIInterpretResponse => ({
    ...base,
    engine: 'rules',
    model: null,
    fallbackReason,
  });

  switch (output.type) {
    case 'matrix_ols': {
      const base = buildRuleInterpretation(
        nodeLabel,
        { type: 'regression', data: output.data.model },
        question,
        fallbackReason
      );
      return {
        ...base,
        findings: [
          `Solución matricial β̂ = (X′X)⁻¹X′Y con Y (${output.data.n}×1) y X (${output.data.n}×${output.data.k}); det(X′X) = ${output.data.detXTX.toExponential(3)}, max|X′û| = ${output.data.orthogonalityMax.toExponential(2)}.`,
          ...base.findings,
        ],
      };
    }
    case 'wald_test': {
      const w = output.data;
      return withMeta({
        summary: w.interpretation,
        findings: [
          `Restricciones evaluadas (m = ${w.m}): ${w.restrictionsRaw.join('; ')}.`,
          `W = ${fmt(w.waldChi2, 4)} (χ² crítico = ${fmt(w.chi2Crit, 4)}, p = ${fmtP(w.chi2PValue)}).`,
          `F = W/m = ${fmt(w.fStat, 4)} (F crítico = ${fmt(w.fCrit, 4)}, p = ${fmtP(w.fPValue)}).`,
        ],
        assumptions: [`Covarianza empleada: ${w.covariance}.`, `En muestras finitas, F(${w.m}, ${w.dfResid}) suele ser más conservador que χ²(${w.m}).`],
        risks: w.rejectF
          ? ['Rechazar H₀ indica que al menos una restricción lineal no se cumple en los datos.']
          : ['No rechazar H₀ no prueba que las restricciones sean exactamente ciertas, solo falta evidencia en contra.'],
        nextSteps: ['Verifica los supuestos de Gauss–Markov y el tamaño muestral antes de imponer restricciones permanentes.'],
      });
    }
    case 'predict': {
      const pr = output.data;
      const pct = Math.round(pr.level * 100);
      return withMeta({
        summary: pr.interpretation,
        findings: [
          pr.formulaEvaluated,
          `IC ${pct}% media E[Y|x₀]: [${fmt(pr.ciLow, 4)}, ${fmt(pr.ciHigh, 4)}] (EE = ${fmt(pr.seMean, 4)}).`,
          `IP ${pct}% individual Y₀: [${fmt(pr.piLow, 4)}, ${fmt(pr.piHigh, 4)}] (EE = ${fmt(pr.sePred, 4)}).`,
        ],
        assumptions: ['Se asume estabilidad estructural del modelo en el punto x₀ evaluado.'],
        risks: pr.hasExtrapolation
          ? ['Advertencia de extrapolación: el escenario x₀ sale del soporte observado o tiene apalancamiento elevado.']
          : ['El escenario x₀ está dentro del rango observado de la muestra (interpolación).'],
        nextSteps: ['Compara escenarios alternativos modificando x₀ o revisa la normalidad de residuos si usas intervalos individuales.'],
      });
    }
    case 'game_theory': {
      const gt = output.data;
      return withMeta({
        summary: gt.interpretation,
        findings: gt.formulas.slice(0, 4),
        assumptions: [
          'Se asume racionalidad estratégica y conocimiento común de los pagos y reglas del juego.',
        ],
        risks: [
          'Cambios en costos, información o horizonte temporal pueden alterar el equilibrio de Nash o su estabilidad.',
        ],
        nextSteps: [
          'Explora los otros modelos matemáticos de Teoría de Juegos en el selector del panel derecho o modifica los pagos.',
        ],
      });
    }
    case 'technical_analysis': {
      const ta = output.data;
      return withMeta({
        summary: `${ta.title}: ${ta.subtitle} (${ta.dataset.rows.length} observaciones, warmup=${ta.warmupPeriod}, política NaN=${ta.nanPolicy}${ta.antiLeakageApplied ? ', shift(1) activo' : ''}).`,
        findings: [
          ...ta.summaryMetrics.map((m) => `${m.label}: ${m.value}.`),
          `Columnas generadas: ${ta.generatedColumns.join(', ')}.`,
        ],
        assumptions: [
          'Las señales técnicas resumen patrones históricos de precio y volumen; no implican rentabilidad futura garantizada.',
          ta.antiLeakageApplied
            ? 'Desplazamiento causal shift(1) activo: Xₜ utiliza solo información disponible hasta t−1.'
            : 'Sin desplazamiento shift(1): útil para inspección visual, pero activa shift(1) antes de entrenar modelos predictivos.',
        ],
        risks: [
          `Las primeras ${ta.warmupPeriod} observaciones corresponden al período de calentamiento (warmup); filas afectadas: ${ta.droppedWarmupRows}.`,
        ],
        nextSteps: [
          'Combina con indicadores de confirmación (RSI, Volumen o VWAP) y divide cronológicamente (TR/TE) antes de modelar con OLS/Logit.',
        ],
      });
    }
    case 'ml_pipeline': {
      const mp = output.data;
      const p = mp.pipeline;
      const diag = p.diagnostic;
      return withMeta({
        summary: `${mp.title}: ${mp.subtitle}${diag ? ` Diagnóstico: ${diag.label} (${diag.rationale}).` : ''}`,
        findings: [
          ...mp.summaryCards.map((c) => `${c.label}: ${c.value}.`),
          ...(mp.layerInspection
            ? [
                `Capa ${mp.layerInspection.layerType}(${mp.layerInspection.units}, ${mp.layerInspection.activation}): ||W||=${fmt(mp.layerInspection.weightNorm, 3)}, neuronas muertas=${mp.layerInspection.deadPct.toFixed(1)}%.`,
              ]
            : []),
        ],
        assumptions: [
          ...mp.leakageCheck.details,
          'Las particiones TR, VA y TE respetan estrictamente el orden cronológico para evitar fuga de información futura.',
        ],
        risks: diag
          ? [
              diag.status === 'good_fit'
                ? 'Aunque el ajuste TR/VA/TE es equilibrado, los cambios de régimen de mercado pueden degradar el desempeño futuro.'
                : `${diag.label}: ${diag.rationale}`,
            ]
          : ['Inspecciona el desempeño fuera de muestra (VA y TE) antes de extraer conclusiones de trading o pronóstico.'],
        nextSteps: diag
          ? diag.recommendations
          : ['Conecta una capa oculta adicional, un optimizador o el nodo Evaluador para revisar TR / VA / TE y el semáforo de ajuste.'],
      });
    }
    case 'multi_ticker': {
      const mt = output.data;
      return withMeta({
        summary: `${mt.title}: ${mt.tickers.join(', ')} (${mt.dates.length} sesiones, alineación ${mt.align}).`,
        findings: mt.summaries.slice(0, 5).map((s) => `${s.ticker}: ret. anual ${(s.annualizedReturn * 100).toFixed(1)}%, vol. ${(s.annualizedVol * 100).toFixed(1)}%, RSI=${s.rsi14.toFixed(1)}, EMA/SMA=${s.maRegime}.`),
        assumptions: [`Fuente: ${mt.sourceNote}.`],
        risks: ['Alta correlación entre activos del mismo sector reduce el beneficio de diversificación.'],
        nextSteps: ['Conecta "Optimización de Portafolio (Markowitz)" o "Matriz de Riesgo y Desempeño" al puerto multi.'],
      });
    }
    case 'portfolio_opt': {
      const po = output.data;
      return withMeta({
        summary: `${po.title}: comparativa de GMVP, Max Sharpe, Risk Parity, 1/N y Black-Litterman con backtest OOS TR→TE.`,
        findings: po.portfolios.map((p) => `${p.label}: ret. ${(p.expectedReturn * 100).toFixed(1)}%, vol. ${(p.volatility * 100).toFixed(1)}%, Sharpe=${p.sharpe.toFixed(2)}, OOS=${p.outOfSampleReturnPct.toFixed(1)}%.`),
        assumptions: po.notes,
        risks: ['El error de estimación en retornos esperados μ afecta especialmente al portafolio Max Sharpe; compara con GMVP y Risk Parity.'],
        nextSteps: ['Conecta "Matriz de Riesgo y Desempeño" para revisar VaR, CVaR, rVaR, Alfa de Jensen y Beta.'],
      });
    }
    case 'sarimax_model': {
      const sr = output.data;
      return withMeta({
        summary: `${sr.title}: AIC=${sr.aic.toFixed(2)}, BIC=${sr.bic.toFixed(2)}, RMSE=${sr.rmse.toFixed(4)}.`,
        findings: sr.notes,
        assumptions: ['Las variables exógenas se desplazan automáticamente shift(1) para evitar look-ahead bias.'],
        risks: [sr.diagnostics.archLMP < 0.05 ? 'Efecto ARCH detectado: añade un nodo GARCH para modelar volatilidad condicional.' : 'Los parámetros lineales pueden variar ante cambios de régimen.'],
        nextSteps: ['Valida el pronóstico fuera de muestra y complementa con la familia GARCH si hay colas pesadas.'],
      });
    }
    case 'garch_model': {
      const gr = output.data;
      return withMeta({
        summary: `${gr.title}: persistencia=${gr.persistence.toFixed(3)}, AIC=${gr.aic.toFixed(1)}, BIC=${gr.bic.toFixed(1)}.`,
        findings: gr.notes,
        assumptions: ['La varianza condicional captura clustering de volatilidad y colas pesadas según la distribución elegida.'],
        risks: ['Si la persistencia es cercana a 1, los choques de volatilidad tardan muchas sesiones en disiparse.'],
        nextSteps: ['Compara AIC/BIC entre GARCH, EGARCH y GJR-GARCH y monitorea el VaR dinámico al 95% y 99%.'],
      });
    }
    case 'var_coint': {
      const vc = output.data;
      return withMeta({
        summary: vc.title,
        findings: vc.notes,
        assumptions: ['La cointegración evalúa si una combinación lineal de series no estacionarias produce un residuo estacionario.'],
        risks: ['La relación de equilibrio (β hedge) puede romperse ante cambios estructurales de mercado.'],
        nextSteps: ['Si hay cointegración, evalúa el z-score del spread para reglas de reversión a la media.'],
      });
    }
    case 'risk_metrics': {
      const rm = output.data;
      return withMeta({
        summary: `${rm.title}: ${rm.rows.length} activos y portafolios evaluados.`,
        findings: rm.rows.slice(0, 5).map((r) => `${r.label}: Sharpe=${r.sharpe.toFixed(2)}, Sortino=${r.sortino.toFixed(2)}, VaR95=${(r.var95Hist * 100).toFixed(2)}%, CVaR95=${(r.cvar95 * 100).toFixed(2)}%.`),
        assumptions: rm.notes,
        risks: ['En colas pesadas, el VaR Gaussiano subestima pérdidas extremas frente a Cornish–Fisher y CVaR.'],
        nextSteps: ['Contrasta MDD y Down-Capture para evaluar resiliencia en caídas.'],
      });
    }
    case 'stat_tests': {
      const st = output.data;
      return withMeta({
        summary: st.title,
        findings: st.items.map((i) => `${i.column}: ${i.recommendation}`),
        assumptions: st.notes,
        risks: ['Las pruebas tienen menor potencia en muestras cortas.'],
        nextSteps: ['Aplica diferenciación si ADF/KPSS/PP indican raíz unitaria y usa GARCH si ARCH-LM es significativo.'],
      });
    }
    case 'monte_carlo': {
      const mc = output.data;
      return withMeta({
        summary: `${mc.title}: probabilidad de ganancia=${mc.probGainPct.toFixed(1)}%, VaR95=${mc.var95Price.toFixed(2)}.`,
        findings: mc.notes,
        assumptions: ['Los escenarios futuros proyectan propiedades estadísticas históricas bajo estacionariedad de parámetros.'],
        risks: ['Eventos extremos no vistos en la muestra pueden exceder la banda P5–P95.'],
        nextSteps: ['Compara GBM frente a Bootstrap Histórico para medir el impacto de las colas pesadas.'],
      });
    }
    case 'bv_series': {
      const s = output.data;
      return withMeta({
        summary: `Serie ${s.ticker} (${s.period}) remuestreada a ${s.resampleRule}/${s.agg} con dimensión ${s.shape}.`,
        findings: [`Observaciones finales: ${s.values.length} (base: ${s.rawCount}).`, s.source],
        assumptions: ['Los valores se exponen como vector estrictamente 1D para evitar errores de broadcasting.'],
        risks: s.live ? ['Verifica valores atípicos o días festivos del par financiero.'] : ['Datos de referencia offline activos; al conectar red se actualizará con Yahoo Finance.'],
        nextSteps: ['Conecta Feature_Synthetic_Grid_&_Center para construir la rejilla X y preparar la partición.'],
      });
    }
    case 'bv_array': {
      const a = output.data;
      return withMeta({
        summary: `Rejilla X [${a.rangeMin}, ${a.rangeMax}] con ${a.shape} observaciones${a.centered ? ` (offset=${fmt(a.meanOffset, 5)})` : ' (sin centrado previo)'}.`,
        findings: [`Centrado en TR exclusivo: ${a.centeredOnTrOnly ? 'Sí' : 'No'}.`],
        assumptions: ['La rejilla sintética sirve para estudiar capacidad e interpolación de curvas.'],
        risks: a.centered && !a.centeredOnTrOnly ? ['Si planeas dividir en TR/VA/TE, desactiva center_target aquí y delega el centrado a Split_TR_VA_TE para evitar fuga de datos.'] : ['Ninguno crítico en esta etapa.'],
        nextSteps: ['Conecta Split_TR_VA_TE para separar entrenamiento, validación y prueba sin fuga.'],
      });
    }
    case 'bv_split': {
      const sp = output.data;
      return withMeta({
        summary: `Partición ${sp.mode}: TR=${sp.xTr.length}, VA=${sp.xVa.length}, TE=${sp.xTe.length}.`,
        findings: [`Cero fuga de datos: ${sp.zeroLeakageApplied ? `Sí (mean_tr=${fmt(sp.meanOffset, 5)})` : 'No'}.`],
        assumptions: ['La media de centrado se calcula estrictamente sobre TR y se aplica a VA y TE.'],
        risks: sp.mode === 'random_sorted' ? ['El modo random_sorted evalúa interpolación; para pronóstico temporal real cambia a chronological.'] : ['Muestras pequeñas en VA/TE aumentan la varianza de la estimación de error.'],
        nextSteps: ['Conecta modelos OLS, Ridge o DNN en paralelo y compáralos en Eval_Bias_Variance_Diagnostics.'],
      });
    }
    case 'bv_model': {
      const m = output.data;
      return withMeta({
        summary: `${m.label}: diagnóstico ${m.diagnosis}. MSE TR=${fmt(m.metricsTr.mse, 5)}${m.metricsVa ? `, MSE VA=${fmt(m.metricsVa.mse, 5)}` : ''}${m.metricsTe ? `, MSE TE=${fmt(m.metricsTe.mse, 5)}` : ''}.`,
        findings: m.notes,
        assumptions: ['Todas las métricas se calculan sobre vectores estrictamente 1D (Guardia 1D activa).'],
        risks: [m.diagnosisReason],
        nextSteps: ['Contrasta este modelo en Eval_Bias_Variance_Diagnostics junto a alternativas con distinta capacidad o regularización L2.'],
      });
    }
    case 'bv_eval': {
      const ev = output.data;
      return withMeta({
        summary: ev.summary,
        findings: ev.rows.map((r) => `${r.label} (${r.complexityLabel}): MSE TR=${fmt(r.mseTr, 5)}, VA=${r.mseVa !== null ? fmt(r.mseVa, 5) : '—'}, TE=${r.mseTe !== null ? fmt(r.mseTe, 5) : '—'} → ${r.diagnosis}.`),
        assumptions: [ev.decompositionFormula, ev.zeroLeakageVerified ? 'Centrado calculado exclusivamente en TR.' : 'Evaluación en muestra sin partición TR/VA/TE.'],
        risks: ['Elegir el modelo únicamente por MSE de entrenamiento favorece el sobreajuste.'],
        nextSteps: ['Visualiza las curvas superpuestas en Viz_Econometric_Canvas.'],
      });
    }
    case 'bv_viz': {
      const vz = output.data;
      return withMeta({
        summary: `${vz.title}: ${vz.models.length} curva(s) comparada(s) sobre ${vz.xAll.length} observaciones.`,
        findings: vz.models.map((m) => `${m.label}: MSE=${fmt(m.metricsVa?.mse ?? m.metricsTr.mse, 5)}, ||w||₂=${fmt(m.coefNormL2, 3)}.`),
        assumptions: ['Los puntos reales se colorean según TR (azul), VA (amarillo) y TE (rosa).'],
        risks: ['En extrapolaciones fuera del rango TR las curvas polinómicas de alto grado pueden divergir rápidamente.'],
        nextSteps: ['Usa los botones de leyenda para aislar curvas o inspeccionar el tooltip punto por punto.'],
      });
    }
    case 'regression': {
      const m = output.data;
      const nonIntercept = m.coefficients.filter((c) => c.term !== 'Intercepto' && c.term !== '(Intercepto)');
      const sig = nonIntercept.filter((c) => c.pValue < 0.05);
      const maxVif = nonIntercept.reduce<number | null>(
        (acc, c) => (c.vif !== undefined ? Math.max(acc ?? 0, c.vif) : acc),
        null
      );

      const sigVerb = sig.length === 1 ? 'muestra' : 'muestran';
      const summary =
        m.kind === 'logit'
          ? `El modelo Logit para "${m.yCol}" se estimó con n = ${m.n} observaciones (${m.covariance}), alcanzando un pseudo-R² de ${fmt(m.r2)}${m.accuracy !== undefined ? ` y una exactitud de ${(m.accuracy * 100).toFixed(1)}%` : ''}. ${sig.length} de ${nonIntercept.length} regresor${nonIntercept.length === 1 ? '' : 'es'} ${sig.length === 1 ? 'resulta' : 'resultan'} estadísticamente significativo${sig.length === 1 ? '' : 's'} al 5%.`
          : `El modelo "${nodeLabel}" explica el ${(m.r2 * 100).toFixed(1)}% de la varianza de "${m.yCol}" (R² = ${fmt(m.r2)}, R² ajustado = ${fmt(m.adjR2)}, RMSE = ${fmt(m.rmse)}) con n = ${m.n} observaciones y errores estándar ${m.covariance}. ${sig.length} de ${nonIntercept.length} pendiente${nonIntercept.length === 1 ? '' : 's'} ${sigVerb} significancia al 5%.`;

      const findings: string[] = [`Ecuación estimada: ${m.formulaFitted}.`];
      for (const c of nonIntercept.slice(0, 4)) {
        const dir = c.estimate >= 0 ? 'aumento' : 'reducción';
        const level = c.pValue < 0.01 ? 'p < 0.01' : c.pValue < 0.05 ? 'p < 0.05' : c.pValue < 0.1 ? 'p < 0.1' : `p = ${fmtP(c.pValue)}`;
        findings.push(
          `${c.term}: coef. = ${fmt(c.estimate)} (EE = ${fmt(c.stdError)}, ${level}, IC 95% [${fmt(c.ciLow, 2)}, ${fmt(c.ciHigh, 2)}]) — asociado a ${dir} en "${m.yCol}".`
        );
      }
      if (m.fStat !== null) {
        findings.push(`Prueba conjunta F = ${fmt(m.fStat, 2)} (p = ${fmtP(m.fPValue)}); AIC = ${fmt(m.aic, 2)}, BIC = ${fmt(m.bic, 2)}.`);
      }
      if (m.firstStageF !== null && m.firstStageF !== undefined) {
        findings.push(
          `Primera etapa (2SLS): F = ${fmt(m.firstStageF, 2)} (${m.firstStageF >= 10 ? 'instrumento fuerte según regla F ≥ 10' : 'posible instrumento débil, F < 10'}).`
        );
      }

      const assumptions: string[] = [
        m.covariance.toUpperCase().includes('HC')
          ? `Se emplea covarianza robusta ${m.covariance}, protegiendo la inferencia frente a heterocedasticidad sin modificar los coeficientes.`
          : `Se emplea covarianza clásica (homocedástica). Conviene comparar con HC3 o ejecutar Breusch–Pagan para validar los errores estándar.`,
      ];
      if (m.durbinWatson !== null) {
        const dwMsg =
          m.durbinWatson >= 1.5 && m.durbinWatson <= 2.5
            ? `Durbin–Watson = ${fmt(m.durbinWatson, 3)} (sin evidencia fuerte de autocorrelación de primer orden).`
            : `Durbin–Watson = ${fmt(m.durbinWatson, 3)} (posible autocorrelación serial; relevante si los datos están ordenados en el tiempo).`;
        assumptions.push(dwMsg);
      }
      if (maxVif !== null) {
        assumptions.push(
          maxVif >= 10
            ? `Multicolinealidad elevada detectada (VIF máximo = ${fmt(maxVif, 2)} ≥ 10), lo que infla varianzas de los coeficientes.`
            : `VIF máximo = ${fmt(maxVif, 2)} (< 10), sin señales graves de colinealidad lineal.`
        );
      }

      const risks: string[] = [
        'Asociación estadística no implica causalidad por sí sola; variables omitidas o endogeneidad pueden sesgar las estimaciones.',
      ];
      if (m.n < 40) {
        risks.push(`Tamaño muestral reducido (n = ${m.n}); la precisión y las pruebas asintóticas deben leerse con cautela.`);
      }
      if (m.r2 < 0.25) {
        risks.push(`Poder explicativo bajo (R² = ${fmt(m.r2)}); considera añadir controles relevantes o probar transformaciones logarítmicas.`);
      }

      const nextSteps: string[] = [
        'Conecta "Diagnóstico del modelo" para auditar Breusch–Pagan, Durbin–Watson, VIF y apalancamiento.',
        'Conecta "Normalidad de residuos" para verificar Jarque–Bera y el gráfico Q–Q.',
        'Compara especificaciones alternativas (p. ej. log-log o Huber) usando "Comparar modelos".',
      ];

      if (q.includes('vif') || q.includes('colineal')) {
        findings.unshift(
          maxVif !== null
            ? `Respuesta sobre colinealidad: el VIF máximo observado es ${fmt(maxVif, 2)}.`
            : 'Este modelo simple no incluye VIF (solo aplica con dos o más regresores).'
        );
      } else if (q.includes('r2') || q.includes('r²') || q.includes('ajuste')) {
        findings.unshift(
          `Respuesta sobre ajuste: R² = ${fmt(m.r2)} y R² ajustado = ${fmt(m.adjR2)} (RMSE = ${fmt(m.rmse)}).`
        );
      } else if (q.includes('p-valor') || q.includes('signific')) {
        findings.unshift(
          `Respuesta sobre significancia: ${sig.length} de ${nonIntercept.length} regresores tienen p < 0.05 (${sig.map((s) => s.term).join(', ') || 'ninguno'}).`
        );
      }

      return withMeta({ summary, findings, assumptions, risks, nextSteps });
    }

    case 'diagnostics': {
      const d = output.data;
      const alerts = d.flags.filter((f) => f.severity === 'alert');
      const warns = d.flags.filter((f) => f.severity === 'warn');
      return withMeta({
        summary: `Auditoría de supuestos para "${d.modelLabel}" (n = ${d.n}): ${alerts.length} alerta${alerts.length === 1 ? '' : 's'}, ${warns.length} advertencia${warns.length === 1 ? '' : 's'} y ${d.flags.length - alerts.length - warns.length} chequeos correctos.`,
        findings: [
          d.breuschPaganLM !== null ? `Breusch–Pagan LM = ${fmt(d.breuschPaganLM, 2)} (p = ${fmtP(d.breuschPaganP)}).` : 'Breusch–Pagan no disponible para este modelo.',
          `Jarque–Bera residual = ${fmt(d.jarqueBera, 2)} (p = ${fmtP(d.jarqueBeraP)}).`,
          d.durbinWatson !== null ? `Durbin–Watson = ${fmt(d.durbinWatson, 3)} (referencia ≈ 2.000).` : 'Durbin–Watson no disponible.',
          ...(d.maxVIF !== null ? [`VIF máximo = ${fmt(d.maxVIF, 2)}.`] : []),
        ],
        assumptions: d.flags.map((f) => `${f.title}: ${f.detail}`),
        risks: alerts.length
          ? ['Existen violaciones de supuestos que pueden afectar errores estándar o validez de pruebas t/F si no se corrigen.']
          : ['Sin alertas críticas detectadas, aunque conviene revisar la forma funcional y la especificación económica.'],
        nextSteps: [
          'Si Breusch–Pagan es significativo, mantén errores estándar robustos HC3.',
          'Si hay apalancamiento alto o atípicos, contrasta con "Regresión Huber".',
          'Si Jarque–Bera rechaza normalidad, inspecciona el gráfico Q–Q en "Normalidad de residuos".',
        ],
      });
    }

    case 'normality': {
      const cols = output.columns;
      const nonNormal = cols.filter((c) => !c.isNormal5pct);
      return withMeta({
        summary: `Pruebas de normalidad sobre "${output.sourceName}": ${cols.length - nonNormal.length} de ${cols.length} serie${cols.length === 1 ? '' : 's'} no rechazan normalidad al 5% según Jarque–Bera.`,
        findings: cols.slice(0, 5).map(
          (c) =>
            `${c.column} (n = ${c.n}): JB = ${fmt(c.jarqueBera, 2)} (p = ${fmtP(c.jbPValue)}), asimetría = ${fmt(c.skewness, 2)}, exceso de curtosis = ${fmt(c.excessKurtosis, 2)}, Shapiro W ≈ ${fmt(c.shapiroW, 3)}.`
        ),
        assumptions: [
          'La normalidad exacta es especialmente relevante en muestras pequeñas; en muestras grandes el TLC suaviza las pruebas t/F.',
        ],
        risks: nonNormal.length
          ? [`Colas pesadas o asimetría en: ${nonNormal.map((c) => c.column).join(', ')}.`]
          : ['No se detecta desviación severa frente a una distribución normal al 5%.'],
        nextSteps: [
          'Visualiza la distribución con "Histograma" o "Boxplot" para detectar valores extremos.',
          'Si la variable es positiva y asimétrica a la derecha, prueba la transformación "Logaritmo".',
        ],
      });
    }

    case 'arima': {
      const a = output.data;
      const lastFc = a.forecast[a.forecast.length - 1];
      return withMeta({
        summary: `Modelo AR(${a.p}) para "${a.column}" (n = ${a.n}): ${a.isStationary ? 'dinámica estacionaria' : 'raíces cercanas o fuera del círculo unitario (revisar estacionariedad)'}. Horizonte proyectado: ${a.horizon} período${a.horizon === 1 ? '' : 's'}.`,
        findings: [
          `Intercepto c = ${fmt(a.intercept)} · Coeficientes φ: ${a.phi.map((v, i) => `φ${i + 1}=${fmt(v, 3)}`).join(', ')}.`,
          `Error estándar residual σ = ${fmt(a.sigma)} · AIC = ${fmt(a.aic, 2)} · BIC = ${fmt(a.bic, 2)}.`,
          ...(lastFc
            ? [`Pronóstico a h=${lastFc.step}: ${fmt(lastFc.value, 3)} (banda 95%: [${fmt(lastFc.low95, 3)}, ${fmt(lastFc.high95, 3)}]).`]
            : []),
        ],
        assumptions: [
          a.isStationary
            ? 'La suma de coeficientes autorregresivos sugiere reversión a la media.'
            : 'La serie exhibe persistencia elevada; considera aplicar "Diferencia" antes de modelar.',
        ],
        risks: ['La incertidumbre de pronóstico crece con el horizonte y no captura choques estructurales imprevistos.'],
        nextSteps: [
          'Contrasta estacionariedad formal con "Raíz unitaria (ADF)".',
          'Revisa la dependencia residual con "Autocorrelación (ACF)".',
        ],
      });
    }

    case 'adf': {
      const a = output.data;
      return withMeta({
        summary: a.jointDiagnosis
          ? `ADF/KPSS para "${a.column}" (n = ${a.n}): ${a.jointDiagnosis}`
          : `Prueba Dickey–Fuller (ADF) para "${a.column}" (n = ${a.n}): τ = ${fmt(a.tauStat, 3)} frente a valor crítico 5% (${fmt(a.critical5pct, 2)}).`,
        findings: [
          `ADF τ = ${fmt(a.tauStat, 3)} (crítico 5% = ${fmt(a.critical5pct, 2)}, p aprox. = ${fmtP(a.pValueApprox)}).`,
          ...(a.kpss
            ? [`KPSS = ${fmt(a.kpss.stat, 4)} (crítico 5% = ${fmt(a.kpss.critical5pct, 3)}, lags=${a.kpss.lags}, ${a.kpss.stationary5pct ? 'no rechaza estacionariedad' : 'rechaza estacionariedad'}).`]
            : []),
          `Coeficiente γ sobre yₜ₋₁ = ${fmt(a.gamma)}.`,
        ],
        assumptions: [
          'ADF contrasta H₀: raíz unitaria (no estacionaria). KPSS contrasta H₀: estacionariedad en nivel.',
        ],
        risks: [
          a.stationary5pct && (a.kpss?.stationary5pct ?? true)
            ? 'Las pruebas tienen menor potencia ante cambios de régimen o quiebres estructurales.'
            : 'Estimar regresiones en niveles con series no estacionarias puede producir relaciones espurias.',
        ],
        nextSteps: [
          a.stationary5pct && (a.kpss?.stationary5pct ?? true)
            ? 'Puedes estimar modelos AR(p), OLS o ML directamente sobre la serie.'
            : 'Aplica "Diferencia" o "Rendimiento logarítmico" y vuelve a ejecutar ADF/KPSS.',
        ],
      });
    }

    case 'scatter': {
      const s = output.data;
      return withMeta({
        summary: `Gráfico de dispersión "${s.yCol}" frente a "${s.xCol}" (n = ${s.n}): correlación r = ${fmt(s.corr, 3)}, pendiente OLS = ${fmt(s.slope)} y R² = ${fmt(s.r2)}.`,
        findings: [
          `Recta ajustada: ${s.yCol}̂ = ${fmt(s.intercept, 3)} + ${fmt(s.slope, 3)}·${s.xCol}.`,
          `Asociación lineal ${Math.abs(s.corr) >= 0.7 ? 'fuerte' : Math.abs(s.corr) >= 0.4 ? 'moderada' : 'débil'} y ${s.corr >= 0 ? 'positiva' : 'negativa'}.`,
        ],
        assumptions: ['La recta OLS resume únicamente la relación lineal; relaciones curvas o atípicos influyen en la pendiente.'],
        risks: ['Observaciones faltantes omitidas: ' + s.missing + '. Correlación no implica causalidad.'],
        nextSteps: [
          'Conecta "Regresión OLS" para obtener errores estándar HC3, p-valores y prueba F.',
          'Revisa atípicos con "Boxplot" o estima "Regresión Huber" si notas puntos extremos.',
        ],
      });
    }

    case 'describe': {
      const stats = output.stats;
      const missingTotal = stats.reduce((acc, s) => acc + s.missing, 0);
      return withMeta({
        summary: `Resumen descriptivo de ${stats.length} variable${stats.length === 1 ? '' : 's'} numérica${stats.length === 1 ? '' : 's'} (n = ${output.n} filas, ${missingTotal} valores faltantes en total).`,
        findings: stats.slice(0, 5).map(
          (s) => `${s.column}: media = ${fmt(s.mean, 2)}, DE = ${fmt(s.std, 2)}, rango [${fmt(s.min, 2)}, ${fmt(s.max, 2)}], asimetría = ${fmt(s.skewness, 2)}.`
        ),
        assumptions: ['Explorar dispersión, escala y valores extremos antes de estimar evita errores de especificación.'],
        risks: missingTotal > 0 ? [`Se detectan ${missingTotal} celdas faltantes; considera "Imputar media" o revisar la fuente.`] : ['No hay valores faltantes en las columnas numéricas analizadas.'],
        nextSteps: ['Conecta "Correlación", "Histograma" o "Boxplot" para profundizar en distribuciones y relaciones.'],
      });
    }

    case 'kmeans': {
      const k = output.data;
      return withMeta({
        summary: `Segmentación K-means en k = ${k.k} grupos (${k.xCol}, ${k.yCol}, n = ${k.n}) con índice de silueta = ${fmt(k.silhouette, 3)}.`,
        findings: [
          `Inercia total = ${fmt(k.inertia, 2)}.`,
          `Tamaños por grupo: ${k.counts.map((c, i) => `G${i + 1}: ${c}`).join(', ')}.`,
        ],
        assumptions: ['K-means asume grupos aproximadamente esféricos y sensibles a la escala de las variables.'],
        risks: [k.silhouette < 0.35 ? 'Silueta baja (< 0.35): los grupos pueden estar solapados.' : 'La elección de k debe contrastarse con interpretabilidad sustantiva.'],
        nextSteps: ['Prueba "Estandarizar" antes de agrupar o contrasta distintos valores de k y "PCA".'],
      });
    }

    case 'pca': {
      const p = output.data;
      const pc1 = p.components[0];
      return withMeta({
        summary: `Análisis de componentes principales sobre ${p.columns.length} variables (n = ${p.n}). El primer componente explica el ${pc1 ? (pc1.varianceRatio * 100).toFixed(1) : '0'}% de la varianza.`,
        findings: p.components.slice(0, 4).map(
          (c) => `${c.name}: autovalor = ${fmt(c.eigenvalue, 3)}, varianza = ${(c.varianceRatio * 100).toFixed(1)}% (acumulada ${(c.cumulativeRatio * 100).toFixed(1)}%).`
        ),
        assumptions: ['Las variables se estandarizan internamente para evitar que las de mayor escala dominen el primer eje.'],
        risks: ['PCA captura únicamente estructura lineal y pierde interpretabilidad directa de los coeficientes originales.'],
        nextSteps: ['Combina PCA con "K-means" o revisa la matriz de "Correlación".'],
      });
    }

    case 'time_plot': {
      const t = output.data;
      const first = t.series[0];
      const last = t.series[t.series.length - 1];
      const delta = first && last ? last.y - first.y : null;
      return withMeta({
        summary: `Serie temporal "${t.title || t.valueCol}" con ${t.n} observaciones (${first ? first.label : '—'} a ${last ? last.label : '—'}).${delta !== null ? ` Variación punta a punta: ${delta >= 0 ? '+' : ''}${fmt(delta, 3)}.` : ''}`,
        findings: [
          `Primer dato: ${first ? `${first.label} = ${fmt(first.y, 3)}` : '—'} · Último dato: ${last ? `${last.label} = ${fmt(last.y, 3)}` : '—'}.`,
          `Valores faltantes omitidos: ${t.missing}.`,
        ],
        assumptions: ['Inspecciona visualmente tendencias, estacionalidad y posibles quiebres antes de ajustar modelos dinámicos.'],
        risks: ['Las series macro y financieras suelen ser no estacionarias en niveles.'],
        nextSteps: ['Evalúa "Raíz unitaria (ADF)", "Autocorrelación (ACF)" o ajusta "AR(p) / Pronóstico".'],
      });
    }

    case 'matrix': {
      const m = output.data;
      let bestPair = '';
      let bestAbs = -1;
      for (let i = 0; i < m.columns.length; i++) {
        for (let j = i + 1; j < m.columns.length; j++) {
          const val = m.values[i][j];
          if (Math.abs(val) > bestAbs) {
            bestAbs = Math.abs(val);
            bestPair = `${m.columns[i]} ↔ ${m.columns[j]} (${fmt(val, 3)})`;
          }
        }
      }
      return withMeta({
        summary: `Matriz de ${m.kind === 'correlation' ? 'correlación de Pearson' : 'covarianzas muestrales'} entre ${m.columns.length} variables (n = ${m.n}).`,
        findings: [
          bestPair ? `Par con mayor asociación absoluta: ${bestPair}.` : 'Se necesitan al menos 2 columnas para comparar pares.',
        ],
        assumptions: ['Mide exclusivamente dependencia lineal; no detecta asociaciones curvilíneas.'],
        risks: ['Correlaciones altas entre explicativas anticipan multicolinealidad (VIF alto) en regresión múltiple.'],
        nextSteps: ['Conecta "OLS múltiple" y revisa el VIF en "Diagnóstico del modelo".'],
      });
    }

    case 'compare_models': {
      const models = output.data.models;
      const bestAIC = [...models].sort((a, b) => a.aic - b.aic)[0];
      return withMeta({
        summary: `Comparación entre ${models.length} modelos: "${bestAIC?.label ?? '—'}" presenta el menor AIC (${fmt(bestAIC?.aic, 2)}) y BIC = ${fmt(bestAIC?.bic, 2)}.`,
        findings: models.map(
          (m) => `${m.label}: n=${m.n}, k=${m.k}, R²=${fmt(m.r2)}, R² aj.=${fmt(m.adjR2)}, RMSE=${fmt(m.rmse)}, AIC=${fmt(m.aic, 2)}.`
        ),
        assumptions: ['AIC y BIC solo son estrictamente comparables cuando ambos modelos usan la misma muestra y variable dependiente.'],
        risks: ['Preferir siempre el mayor R² sin penalizar complejidad puede conducir a sobreajuste.'],
        nextSteps: ['Audita los supuestos del modelo preferido mediante "Diagnóstico del modelo".'],
      });
    }

    case 'acf': {
      const a = output.data;
      const sigLags = a.lags.filter((l) => Math.abs(l.value) > l.ci);
      return withMeta({
        summary: `Correlograma ACF de "${a.column}" (n = ${a.n}, ${a.maxLag} rezagos): ${sigLags.length} rezago${sigLags.length === 1 ? '' : 's'} superan las bandas ±1.96/√n.`,
        findings: [
          sigLags.length
            ? `Rezagos significativos: ${sigLags.slice(0, 6).map((l) => `lag ${l.lag} (${fmt(l.value, 3)})`).join(', ')}.`
            : 'Ningún rezago excede significativamente las bandas de ruido blanco al 95%.',
        ],
        assumptions: ['La banda de Bartlett asume independencia bajo la hipótesis nula de ruido blanco.'],
        risks: ['Un decaimiento muy lento sugiere no estacionariedad (tendencia o raíz unitaria).'],
        nextSteps: ['Verifica estacionariedad con "Raíz unitaria (ADF)" o ajusta un modelo "AR(p)".'],
      });
    }

    case 'boxplot': {
      const b = output.data;
      return withMeta({
        summary: `Boxplot de "${b.column}" (n = ${b.n}): mediana = ${fmt(b.median, 2)}, RIC = ${fmt(b.iqr, 2)} (Q1 = ${fmt(b.q1, 2)}, Q3 = ${fmt(b.q3, 2)}), ${b.outliers.length} valor${b.outliers.length === 1 ? '' : 'es'} atípico${b.outliers.length === 1 ? '' : 's'} detectado${b.outliers.length === 1 ? '' : 's'}.`,
        findings: [
          `Bigotes de Tukey: [${fmt(b.lowerWhisker, 2)}, ${fmt(b.upperWhisker, 2)}].`,
          ...(b.replacement
            ? [`Reemplazo condicional activo (${b.replacement.operator} ${b.replacement.threshold}): ${b.replacement.replacedCount} observaciones sustituidas por media original ${fmt(b.replacement.originalMean, 2)}.`]
            : []),
        ],
        assumptions: ['Regla de Tukey basada en 1.5 × RIC por encima de Q3 o debajo de Q1.'],
        risks: ['Eliminar o imputar atípicos sin sustento económico puede ocultar eventos reales relevantes.'],
        nextSteps: ['Compara OLS con "Regresión Huber" si los extremos afectan la estimación.'],
      });
    }

    case 'histogram': {
      const h = output.data;
      return withMeta({
        summary: `Histograma de "${h.column}" (n = ${h.n}, faltantes = ${h.missing}): media = ${fmt(h.mean, 2)}, desviación estándar = ${fmt(h.std, 2)}.`,
        findings: [`Distribución agrupada en ${h.bins.length} intervalos de frecuencia.`],
        assumptions: ['La forma visual depende del número de intervalos elegido.'],
        risks: ['Multimodalidad o colas pesadas pueden invalidar supuestos de normalidad simétrica.'],
        nextSteps: ['Conecta "Normalidad de variables" para contrastar Jarque–Bera y revisar el gráfico Q–Q.'],
      });
    }

    case 'mean_ci': {
      const m = output.data;
      return withMeta({
        summary: `Intervalo de confianza al ${(m.level * 100).toFixed(0)}% para la media de "${m.column}" (n = ${m.n}): ${fmt(m.mean, 3)} ∈ [${fmt(m.low, 3)}, ${fmt(m.high, 3)}].`,
        findings: [`Error estándar = ${fmt(m.stdError, 3)}, valor crítico t = ${fmt(m.tCrit, 3)}.`],
        assumptions: ['Supone observaciones independientes y aproximadamente normales (o n suficientemente grande).'],
        risks: ['Valores atípicos pueden desplazar tanto la media como la amplitud del intervalo.'],
        nextSteps: ['Explora simetría y atípicos con "Boxplot" o "Histograma".'],
      });
    }

    case 'paired_test': {
      const p = output.data;
      return withMeta({
        summary: `Prueba t pareada entre "${p.colA}" y "${p.colB}" (n = ${p.n}): diferencia media = ${fmt(p.meanDiff, 3)}, t = ${fmt(p.tStat, 3)}, p = ${fmtP(p.pValue)}.`,
        findings: [`IC 95% para la diferencia: [${fmt(p.ciLow, 3)}, ${fmt(p.ciHigh, 3)}].`],
        assumptions: ['Evalúa H₀: E[A − B] = 0 sobre diferencias pareadas.'],
        risks: ['Rechazar H₀ muestra diferencia estadística; valida si la magnitud tiene relevancia económica.'],
        nextSteps: ['Visualiza ambas series o sus diferencias con "Descriptivos" e "Histograma".'],
      });
    }

    case 'nn_architecture': {
      const a = output.data;
      return withMeta({
        summary: a.summary,
        findings: [
          `Capas ocultas: ${a.network.hiddenCount}, parámetros totales: ${a.network.totalParams}.`,
          `Red completa: ${a.network.complete ? 'sí, lista para entrenar' : 'no, falta capa de salida'}.`,
        ],
        assumptions: ['Las entradas se estandarizan exclusivamente con media y DE del bloque de ajuste si está activado.'],
        risks: ['Demasiadas neuronas o capas sin regularización aumentan el riesgo de sobreajuste en muestras pequeñas.'],
        nextSteps: [a.network.complete ? 'Conecta a "Entrenar red multicapa" junto con la tabla de entrenamiento.' : 'Continúa encadenando capas intermedias o cierra con "Capa de salida".'],
      });
    }

    case 'nn_train': {
      const tr = output.data;
      const isCls = tr.architecture.task === 'clasificacion';
      return withMeta({
        summary: tr.verdict,
        findings: isCls
          ? [
              `Exactitud ajuste = ${((tr.trainAcc ?? 0) * 100).toFixed(1)}% · Exactitud validación = ${((tr.valAcc ?? 0) * 100).toFixed(1)}%.`,
              `Entropía cruzada validación = ${fmt(tr.valLoss, 5)} · RMSE val. (√Brier) = ${fmt(tr.valRMSE, 5)}.`,
            ]
          : [
              `R² ajuste = ${fmt(tr.trainR2, 4)} · R² validación = ${fmt(tr.valR2, 4)} (brecha = ${fmt(tr.diagnostic.r2Gap, 4)}).`,
              `RMSE ajuste = ${fmt(tr.trainRMSE, 5)} · RMSE validación = ${fmt(tr.valRMSE, 5)}.`,
            ],
        assumptions: [`Parada temprana con paciencia ${tr.patience} sobre el ${Math.round(tr.validationRatio * 100)}% final del entrenamiento.`],
        risks: ['Los pesos dependen de la semilla aleatoria; verifica sensibilidad probando otra semilla.'],
        nextSteps: [isCls ? 'Conecta la salida "model" a "Evaluar predicciones" junto con la muestra de prueba y compárala contra Logit.' : 'Conecta la salida "model" a "Evaluar predicciones" junto con la muestra de prueba y compárala contra MCO.'],
      });
    }

    case 'evaluate': {
      const ev = output.data;
      if (ev.isClassification) {
        return withMeta({
          summary: ev.summary,
          findings: [
            `Modelo: ${ev.modelLabel} (${ev.modelKind}) · n = ${ev.n} · Parámetros: ${ev.paramCount ?? '—'}.`,
            `Exactitud = ${((ev.accuracy ?? 0) * 100).toFixed(1)}% · RMSE (√Brier) = ${fmt(ev.rmse, 5)} · Brier = ${fmt(ev.brierScore ?? ev.rmse * ev.rmse, 5)} · Log-Loss = ${fmt(ev.logLoss ?? 0, 5)}.`,
          ],
          assumptions: ['Evaluación estricta fuera de muestra sin reajustar parámetros ni escaladores.'],
          risks: ['Cuando la relación verdadera es lineal en log-odds, una red con muchos parámetros puede igualar al Logit sin ofrecer ventaja interpretable.'],
          nextSteps: ['Compara Exactitud, RMSE (√Brier), Log-Loss y número de parámetros frente al modelo Logit.'],
        });
      }
      return withMeta({
        summary: ev.summary,
        findings: [
          `Modelo: ${ev.modelLabel} (${ev.modelKind}) · n = ${ev.n}.`,
          `RMSE = ${fmt(ev.rmse, 6)} · MAE = ${fmt(ev.mae, 6)} · R² fuera de muestra = ${fmt(ev.r2Oos, 4)}.`,
        ],
        assumptions: ['Evaluación estricta fuera de muestra sin reajustar parámetros ni escaladores.'],
        risks: ['Un error muy superior al de validación sugiere fuga previa, cambio de régimen o sobreajuste.'],
        nextSteps: ['Compara el RMSE de prueba con un modelo lineal (MCO) evaluado en la misma muestra.'],
      });
    }

    case 'rl_tabular': {
      const rl = output.data;
      return withMeta({
        summary: rl.summary,
        findings: [
          `Exceso sobre Comprar y mantener: ${rl.excessReturnPct >= 0 ? '+' : ''}${rl.excessReturnPct.toFixed(1)} pp (Sharpe ${rl.agentSharpe.toFixed(2)} vs ${rl.bhSharpe.toFixed(2)}).`,
          `Distribución de posiciones: Short ${rl.pctShort.toFixed(1)}% · Efectivo ${rl.pctCash.toFixed(1)}% · Long ${rl.pctLong.toFixed(1)}% (${rl.positionChanges} cambios).`,
        ],
        assumptions: [`Cortes de cuantiles de "${rl.stateCol}" ajustados exclusivamente sobre el ${Math.round(rl.trainFraction * 100)}% inicial (sin fuga).`],
        risks: ['Las recompensas diarias son ruidosas y el desempeño fuera de muestra es sensible a la semilla y a los costos de transacción.'],
        nextSteps: ['Compara Q-learning vs SARSA y prueba subir cost_bps para medir la sensibilidad de la rotación.'],
      });
    }

    case 'report': {
      const r = output.data;
      return withMeta({
        summary: r.summary,
        findings: r.metrics.map((m) => `${m.label}: ${m.value}`),
        assumptions: ['Resumen ejecutivo compilado a partir de las métricas calculadas del modelo conectado.'],
        risks: ['Completa la revisión auditando heterocedasticidad, normalidad y colinealidad.'],
        nextSteps: ['Conecta "Diagnóstico del modelo" o genera un blueprint alternativo en el Cerebro Constructor.'],
      });
    }

    case 'dataset_preview': {
      const ds = output.dataset;
      return withMeta({
        summary: `Tabla "${ds.name}" (${ds.source}): ${ds.rows.length} fila${ds.rows.length === 1 ? '' : 's'} y ${ds.columns.length} columna${ds.columns.length === 1 ? '' : 's'} (${ds.numericColumns.length} numéricas).`,
        findings: [
          `Columnas numéricas disponibles: ${ds.numericColumns.join(', ') || 'ninguna'}.`,
          ...(output.transformNote ? [`Transformación aplicada: ${output.transformNote}.`] : []),
        ],
        assumptions: ['Verifica unidades, período y posibles valores faltantes antes de estimar.'],
        risks: ['Los datos crudos pueden contener estacionalidad, tendencia o atípicos no visibles en la vista previa.'],
        nextSteps: ['Conecta "Descriptivos", "Dispersión", "Serie temporal" o "Regresión OLS".'],
      });
    }
  }
}
