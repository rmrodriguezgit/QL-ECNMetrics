import { NODE_CATALOG } from './catalog';
import { executeProject } from './runner';
import { ExecutionRun, ParamValue, Project, RepairChange, RepairResult, RepairUnresolved } from './types';

function cloneProject(project: Project): Project {
  return JSON.parse(JSON.stringify(project)) as Project;
}

function getUpstreamNumericColumns(project: Project, run: ExecutionRun, nodeId: string): string[] {
  const edge = project.edges.find((e) => e.target === nodeId && e.target_port === 'data');
  if (!edge) return [];
  return run.nodes[edge.source]?.datasets?.[edge.source_port]?.numericColumns ?? [];
}

/**
 * Pure DAG repair helper inspired by QL-EconometricsIA's "Reparar con el Constructor".
 * Works on a copy of the project, diagnoses failing nodes, applies safe parameter fixes,
 * and re-runs to verify whether errors are resolved.
 */
export async function repairProject(
  project: Project,
  executor: (p: Project) => Promise<ExecutionRun> = (p) => executeProject(p)
): Promise<RepairResult> {
  const working = cloneProject(project);
  const changes: RepairChange[] = [];
  const unresolved: RepairUnresolved[] = [];

  if (working.nodes.length === 0) {
    return {
      project: working,
      changes,
      unresolved: [{ nodeId: null, label: 'Lienzo', message: 'El canvas está vacío. Añade al menos una fuente de datos.' }],
      status: 'failed',
      nodes: {},
      executed: false,
    };
  }

  let run: ExecutionRun;
  try {
    run = await executor(working);
  } catch (err) {
    return {
      project: working,
      changes,
      unresolved: [{ nodeId: null, label: 'Grafo DAG', message: err instanceof Error ? err.message : String(err) }],
      status: 'failed',
      nodes: {},
      executed: false,
    };
  }

  // Pass 1: apply deterministic repairs to failing nodes
  for (const node of working.nodes) {
    const res = run.nodes[node.id];
    if (!res || res.status !== 'failed') continue;
    const def = NODE_CATALOG[node.type];
    if (!def) {
      unresolved.push({
        nodeId: node.id,
        label: node.label ?? String(node.type),
        message: `La herramienta "${String(node.type)}" no está registrada en el catálogo.`,
      });
      continue;
    }
    const label = node.label ?? def.label;
    const p = node.parameters;
    const cols = getUpstreamNumericColumns(working, run, node.id);

    let repaired = false;

    // Numeric parameter bounds clamping
    for (const schema of def.params) {
      if (schema.type !== 'number') continue;
      const cur = Number(p[schema.key]);
      if (!Number.isFinite(cur)) {
        const fallback = def.defaults[schema.key];
        if (fallback !== undefined) {
          changes.push({
            nodeId: node.id,
            label,
            field: schema.key,
            before: p[schema.key],
            after: fallback,
            reason: 'Valor numérico inválido; restaurado al valor predeterminado.',
          });
          p[schema.key] = fallback;
          repaired = true;
        }
      } else if (schema.min !== undefined && cur < schema.min) {
        changes.push({
          nodeId: node.id,
          label,
          field: schema.key,
          before: cur,
          after: schema.min,
          reason: `Por debajo del mínimo permitido (${schema.min}).`,
        });
        p[schema.key] = schema.min;
        repaired = true;
      } else if (schema.max !== undefined && cur > schema.max) {
        changes.push({
          nodeId: node.id,
          label,
          field: schema.key,
          before: cur,
          after: schema.max,
          reason: `Por encima del máximo permitido (${schema.max}).`,
        });
        p[schema.key] = schema.max;
        repaired = true;
      }
    }

    // Column fixes when upstream dataset is available
    if (cols.length > 0) {
      for (const schema of def.params) {
        if (schema.type === 'column') {
          const cur = String(p[schema.key] ?? '');
          if (!cols.includes(cur)) {
            const pick =
              schema.key === 'y'
                ? cols[cols.length - 1]
                : schema.key === 'x' && cols.length > 1
                  ? cols[cols.length - 2]
                  : cols[0];
            changes.push({
              nodeId: node.id,
              label,
              field: schema.key,
              before: cur || '(vacío)',
              after: pick,
              reason: `La columna "${cur}" no existe en la tabla conectada.`,
            });
            p[schema.key] = pick;
            repaired = true;
          }
        } else if (schema.type === 'columns') {
          const raw = String(p[schema.key] ?? '');
          const chosen = raw
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean);
          const validChosen = chosen.filter((c) => cols.includes(c));
          if (chosen.length > 0 && validChosen.length === 0) {
            const yCol = String(p.y ?? '');
            const fallbackCols = cols.filter((c) => c !== yCol).slice(0, 3);
            if (fallbackCols.length > 0) {
              const after: ParamValue = fallbackCols.join(',');
              changes.push({
                nodeId: node.id,
                label,
                field: schema.key,
                before: raw,
                after,
                reason: 'Ninguna columna seleccionada existe en la muestra conectada.',
              });
              p[schema.key] = after;
              repaired = true;
            }
          }
        }
      }

      // Fix self-referencing OLS / scatter (x === y)
      if ((node.type === 'ols' || node.type === 'scatter') && p.x === p.y && cols.length >= 2) {
        const altX = cols.find((c) => c !== p.y) ?? cols[0];
        changes.push({
          nodeId: node.id,
          label,
          field: 'x',
          before: p.x,
          after: altX,
          reason: 'Las variables X e Y eran idénticas; se seleccionó una columna distinta.',
        });
        p.x = altX;
        repaired = true;
      }

      // Fix empty x_cols on multiple_ols / matrix_ols / logit / robust
      if ((node.type === 'multiple_ols' || node.type === 'matrix_ols' || node.type === 'logit' || node.type === 'robust') && !String(p.x_cols ?? '').trim()) {
        const candidates = cols.filter((c) => c !== p.y).slice(0, 3);
        if (candidates.length > 0) {
          changes.push({
            nodeId: node.id,
            label,
            field: 'x_cols',
            before: '(vacío)',
            after: candidates.join(','),
            reason: 'Se asignaron variables explicativas disponibles de la entrada.',
          });
          p.x_cols = candidates.join(',');
          repaired = true;
        }
      }
    }

    // Specific FRED / WorldBank empty series fallback
    if (node.type === 'fred' && !String(p.series ?? '').trim()) {
      changes.push({
        nodeId: node.id,
        label,
        field: 'series',
        before: '(vacío)',
        after: 'DGS10',
        reason: 'Clave FRED vacía; se asignó el bono del Tesoro a 10 años (DGS10).',
      });
      p.series = 'DGS10';
      repaired = true;
    }

    if (!repaired) {
      unresolved.push({
        nodeId: node.id,
        label,
        message: res.error || 'Error no reparable automáticamente. Revisa conexiones o datos de entrada.',
      });
    }
  }

  // Re-run only if we made changes
  if (changes.length > 0) {
    try {
      run = await executor(working);
    } catch (err) {
      unresolved.push({
        nodeId: null,
        label: 'Ejecución posterior',
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }

  // Gather any remaining failures after repair
  const nodeStatuses: Record<string, 'succeeded' | 'failed' | 'skipped'> = {};
  for (const n of working.nodes) {
    const status = run.nodes[n.id]?.status ?? 'skipped';
    nodeStatuses[n.id] = status;
    if (status === 'failed' && !unresolved.some((u) => u.nodeId === n.id)) {
      unresolved.push({
        nodeId: n.id,
        label: n.label ?? NODE_CATALOG[n.type]?.label ?? String(n.type),
        message: run.nodes[n.id]?.error || 'El nodo sigue fallando tras el ajuste automático.',
      });
    }
  }

  return {
    project: working,
    changes,
    unresolved,
    status: run.status,
    nodes: nodeStatuses,
    executed: true,
  };
}
