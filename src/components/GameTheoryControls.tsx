import {
  GAME_THEORY_MODELS,
  getGameTheoryModelMeta,
  NASH_2X2_PRESETS,
  REPLICATOR_PRESETS,
  ZERO_SUM_PRESETS,
} from '../engine/gameTheory';
import { ParamValue, ProjectNode } from '../engine/types';

function NumField({
  label,
  value,
  step = 1,
  min,
  max,
  onChange,
}: {
  label: string;
  value: ParamValue | undefined;
  step?: number;
  min?: number;
  max?: number;
  onChange: (n: number) => void;
}) {
  return (
    <label className="block space-y-1">
      <span className="block text-[11px] text-[#98b0c7] truncate">{label}</span>
      <input
        type="number"
        value={value ?? 0}
        step={step}
        min={min}
        max={max}
        onChange={(e) => {
          const v = Number(e.target.value);
          if (Number.isFinite(v)) onChange(v);
        }}
        className="w-full px-2 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs font-mono tabular-nums text-[#e4edf5] focus:border-[#facc15] focus:outline-none"
      />
    </label>
  );
}

function TextField({
  label,
  value,
  onChange,
}: {
  label: string;
  value: ParamValue | undefined;
  onChange: (s: string) => void;
}) {
  return (
    <label className="block space-y-1">
      <span className="block text-[11px] text-[#98b0c7] truncate">{label}</span>
      <input
        type="text"
        value={String(value ?? '')}
        onChange={(e) => onChange(e.target.value)}
        className="w-full px-2 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#facc15] focus:outline-none"
      />
    </label>
  );
}

export function GameTheoryControls({
  node,
  onUpdateParam,
}: {
  node: ProjectNode;
  onUpdateParam: (nodeId: string, key: string, value: ParamValue) => void;
}) {
  const p = node.parameters;
  const activeModel = String(p.model ?? 'nash_2x2');
  const meta = getGameTheoryModelMeta(activeModel);
  const set = (key: string, value: ParamValue) => onUpdateParam(node.id, key, value);

  return (
    <div className="space-y-3.5">
      {/* Model Selector */}
      <label className="block space-y-1">
        <span className="block text-xs font-medium text-[#cbd5e1]">Modelo matemático de Teoría de Juegos</span>
        <select
          value={activeModel}
          onChange={(e) => set('model', e.target.value)}
          className="w-full px-2.5 py-2 rounded-md border border-[#5c481c] bg-[#1a160c] text-xs text-[#facc15] font-medium focus:border-[#facc15] focus:outline-none"
        >
          {GAME_THEORY_MODELS.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name}
            </option>
          ))}
        </select>
      </label>

      <div className="rounded-md border border-[#243549] bg-[#0e1622] px-2.5 py-2 space-y-1 text-[11px]">
        <div className="text-[#8fa8c1]">{meta.family}</div>
        <div className="font-mono text-[#6cc9ac] break-words">{meta.formula}</div>
        <p className="text-[#98b0c7] leading-snug">{meta.summary}</p>
      </div>

      {/* 1. Nash 2x2 */}
      {activeModel === 'nash_2x2' && (
        <div className="space-y-2.5">
          <label className="block space-y-1">
            <span className="block text-[11px] text-[#98b0c7]">Juego clásico (plantilla)</span>
            <select
              value={String(p.nash_preset ?? 'prisoner')}
              onChange={(e) => {
                const pr = NASH_2X2_PRESETS.find((x) => x.id === e.target.value);
                set('nash_preset', e.target.value);
                if (pr) {
                  set('r1_label', pr.r1);
                  set('r2_label', pr.r2);
                  set('c1_label', pr.c1);
                  set('c2_label', pr.c2);
                  set('u1_00', pr.u1[0][0]);
                  set('u2_00', pr.u2[0][0]);
                  set('u1_01', pr.u1[0][1]);
                  set('u2_01', pr.u2[0][1]);
                  set('u1_10', pr.u1[1][0]);
                  set('u2_10', pr.u2[1][0]);
                  set('u1_11', pr.u1[1][1]);
                  set('u2_11', pr.u2[1][1]);
                }
              }}
              className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#facc15] focus:outline-none"
            >
              {NASH_2X2_PRESETS.map((pr) => (
                <option key={pr.id} value={pr.id}>{pr.label}</option>
              ))}
            </select>
          </label>

          <div className="grid grid-cols-2 gap-2">
            <TextField label="J1 · Fila 1" value={p.r1_label} onChange={(s) => set('r1_label', s)} />
            <TextField label="J1 · Fila 2" value={p.r2_label} onChange={(s) => set('r2_label', s)} />
            <TextField label="J2 · Col 1" value={p.c1_label} onChange={(s) => set('c1_label', s)} />
            <TextField label="J2 · Col 2" value={p.c2_label} onChange={(s) => set('c2_label', s)} />
          </div>

          <div className="text-[11px] font-medium text-[#cbd5e1] pt-1">Pagos (u₁, u₂) por celda</div>
          <div className="grid grid-cols-2 gap-2 rounded-md border border-[#1f3145] bg-[#0e1622] p-2">
            <div className="space-y-1">
              <div className="text-[10px] text-[#7fa0be] truncate">{String(p.r1_label ?? 'F1')} / {String(p.c1_label ?? 'C1')}</div>
              <div className="grid grid-cols-2 gap-1">
                <NumField label="u₁" value={p.u1_00} onChange={(n) => set('u1_00', n)} />
                <NumField label="u₂" value={p.u2_00} onChange={(n) => set('u2_00', n)} />
              </div>
            </div>
            <div className="space-y-1">
              <div className="text-[10px] text-[#7fa0be] truncate">{String(p.r1_label ?? 'F1')} / {String(p.c2_label ?? 'C2')}</div>
              <div className="grid grid-cols-2 gap-1">
                <NumField label="u₁" value={p.u1_01} onChange={(n) => set('u1_01', n)} />
                <NumField label="u₂" value={p.u2_01} onChange={(n) => set('u2_01', n)} />
              </div>
            </div>
            <div className="space-y-1">
              <div className="text-[10px] text-[#7fa0be] truncate">{String(p.r2_label ?? 'F2')} / {String(p.c1_label ?? 'C1')}</div>
              <div className="grid grid-cols-2 gap-1">
                <NumField label="u₁" value={p.u1_10} onChange={(n) => set('u1_10', n)} />
                <NumField label="u₂" value={p.u2_10} onChange={(n) => set('u2_10', n)} />
              </div>
            </div>
            <div className="space-y-1">
              <div className="text-[10px] text-[#7fa0be] truncate">{String(p.r2_label ?? 'F2')} / {String(p.c2_label ?? 'C2')}</div>
              <div className="grid grid-cols-2 gap-1">
                <NumField label="u₁" value={p.u1_11} onChange={(n) => set('u1_11', n)} />
                <NumField label="u₂" value={p.u2_11} onChange={(n) => set('u2_11', n)} />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 2 & 3. Cournot / Stackelberg */}
      {(activeModel === 'cournot' || activeModel === 'stackelberg') && (
        <div className="grid grid-cols-2 gap-2">
          <NumField label="Intercepto demanda (a)" value={p.a} min={1} step={5} onChange={(n) => set('a', n)} />
          <NumField label="Pendiente demanda (b)" value={p.b} min={0.1} step={0.1} onChange={(n) => set('b', n)} />
          <NumField label={activeModel === 'stackelberg' ? 'Costo líder (c₁)' : 'Costo marginal c₁'} value={p.c1} min={0} step={1} onChange={(n) => set('c1', n)} />
          <NumField label={activeModel === 'stackelberg' ? 'Costo seguidora (c₂)' : 'Costo marginal c₂'} value={p.c2} min={0} step={1} onChange={(n) => set('c2', n)} />
        </div>
      )}

      {/* 4. Bertrand */}
      {activeModel === 'bertrand' && (
        <div className="space-y-2.5">
          <label className="block space-y-1">
            <span className="block text-[11px] text-[#98b0c7]">Tipo de bienes</span>
            <select
              value={String(p.bertrand_mode ?? 'differentiated')}
              onChange={(e) => set('bertrand_mode', e.target.value)}
              className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#facc15] focus:outline-none"
            >
              <option value="differentiated">Diferenciados (qᵢ = a − b·pᵢ + d·pⱼ)</option>
              <option value="homogeneous">Homogéneos (paradoja de Bertrand)</option>
            </select>
          </label>
          <div className="grid grid-cols-2 gap-2">
            <NumField label="Demanda base (a)" value={p.a} min={1} step={5} onChange={(n) => set('a', n)} />
            <NumField label="Sensib. precio propio (b)" value={p.b} min={0.1} step={0.1} onChange={(n) => set('b', n)} />
            {String(p.bertrand_mode ?? 'differentiated') === 'differentiated' && (
              <NumField label="Sustituibilidad rival (d)" value={p.d} min={0.05} step={0.1} onChange={(n) => set('d', n)} />
            )}
            <NumField label="Costo marginal c₁" value={p.c1} min={0} step={1} onChange={(n) => set('c1', n)} />
            <NumField label="Costo marginal c₂" value={p.c2} min={0} step={1} onChange={(n) => set('c2', n)} />
          </div>
        </div>
      )}

      {/* 5. Zero-Sum / Minimax */}
      {activeModel === 'zero_sum' && (
        <div className="space-y-2.5">
          <label className="block space-y-1">
            <span className="block text-[11px] text-[#98b0c7]">Juego suma cero</span>
            <select
              value={String(p.zs_preset ?? 'penalty')}
              onChange={(e) => {
                set('zs_preset', e.target.value);
                const pr = ZERO_SUM_PRESETS.find((x) => x.id === e.target.value);
                if (pr) set('zs_matrix', pr.matrix.map((r) => r.join(',')).join('\n'));
              }}
              className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#facc15] focus:outline-none"
            >
              {ZERO_SUM_PRESETS.map((pr) => (
                <option key={pr.id} value={pr.id}>{pr.label}</option>
              ))}
              <option value="custom">Matriz personalizada (2×2 o 3×3)</option>
            </select>
          </label>
          {String(p.zs_preset ?? 'penalty') === 'custom' && (
            <label className="block space-y-1">
              <span className="block text-[11px] text-[#98b0c7]">Matriz de pagos J1 (filas separadas por salto de línea)</span>
              <textarea
                rows={3}
                value={String(p.zs_matrix ?? '58,95\n93,70')}
                onChange={(e) => set('zs_matrix', e.target.value)}
                className="w-full px-2 py-1.5 rounded border border-[#2b3f57] bg-[#0d1520] text-xs font-mono text-[#e4edf5] focus:border-[#facc15] focus:outline-none"
              />
            </label>
          )}
        </div>
      )}

      {/* 6. Repeated PD */}
      {activeModel === 'repeated_pd' && (
        <div className="space-y-2.5">
          <div className="grid grid-cols-2 gap-2">
            <label className="block space-y-1">
              <span className="block text-[11px] text-[#98b0c7]">Estrategia J1</span>
              <select value={String(p.pd_strat1 ?? 'tft')} onChange={(e) => set('pd_strat1', e.target.value)} className="w-full px-2 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5]">
                <option value="tft">Tit-for-Tat</option>
                <option value="grim">Grim Trigger</option>
                <option value="pavlov">Pavlov (WSLS)</option>
                <option value="allc">Siempre Cooperar</option>
                <option value="alld">Siempre Delatar</option>
              </select>
            </label>
            <label className="block space-y-1">
              <span className="block text-[11px] text-[#98b0c7]">Estrategia J2</span>
              <select value={String(p.pd_strat2 ?? 'grim')} onChange={(e) => set('pd_strat2', e.target.value)} className="w-full px-2 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5]">
                <option value="tft">Tit-for-Tat</option>
                <option value="grim">Grim Trigger</option>
                <option value="pavlov">Pavlov (WSLS)</option>
                <option value="allc">Siempre Cooperar</option>
                <option value="alld">Siempre Delatar</option>
              </select>
            </label>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <NumField label="Factor descuento (δ)" value={p.pd_delta} min={0.05} max={0.99} step={0.05} onChange={(n) => set('pd_delta', n)} />
            <NumField label="Rondas" value={p.pd_rounds} min={4} max={40} step={1} onChange={(n) => set('pd_rounds', n)} />
            <NumField label="Tentación (T)" value={p.pd_T} step={0.5} onChange={(n) => set('pd_T', n)} />
            <NumField label="Recompensa (R)" value={p.pd_R} step={0.5} onChange={(n) => set('pd_R', n)} />
            <NumField label="Castigo (P)" value={p.pd_P} step={0.5} onChange={(n) => set('pd_P', n)} />
            <NumField label="Engaño (S)" value={p.pd_S} step={0.5} onChange={(n) => set('pd_S', n)} />
          </div>
        </div>
      )}

      {/* 7. Auctions */}
      {activeModel === 'auction' && (
        <div className="grid grid-cols-2 gap-2">
          <NumField label="N.º de postores (n)" value={p.auc_n} min={2} max={20} step={1} onChange={(n) => set('auc_n', n)} />
          <NumField label="Valoración ejemplo (v)" value={p.auc_val} step={5} onChange={(n) => set('auc_val', n)} />
          <NumField label="Valor mín. (v_min)" value={p.auc_vmin} min={0} step={5} onChange={(n) => set('auc_vmin', n)} />
          <NumField label="Valor máx. (v_max)" value={p.auc_vmax} min={10} step={10} onChange={(n) => set('auc_vmax', n)} />
        </div>
      )}

      {/* 8. Replicator Dynamics */}
      {activeModel === 'replicator' && (
        <div className="space-y-2.5">
          <label className="block space-y-1">
            <span className="block text-[11px] text-[#98b0c7]">Juego evolutivo</span>
            <select
              value={String(p.rep_preset ?? 'hawk_dove')}
              onChange={(e) => {
                set('rep_preset', e.target.value);
                const pr = REPLICATOR_PRESETS.find((x) => x.id === e.target.value);
                if (pr) {
                  set('rep_s1', pr.s1);
                  set('rep_s2', pr.s2);
                  set('rep_a', pr.a);
                  set('rep_b', pr.b);
                  set('rep_c', pr.c);
                  set('rep_d', pr.d);
                }
              }}
              className="w-full px-2.5 py-1.5 rounded border border-[#2b3f57] bg-[#141f2e] text-xs text-[#e4edf5] focus:border-[#facc15] focus:outline-none"
            >
              {REPLICATOR_PRESETS.map((pr) => (
                <option key={pr.id} value={pr.id}>{pr.label}</option>
              ))}
            </select>
          </label>
          <div className="grid grid-cols-2 gap-2">
            <NumField label="a = u(s₁, s₁)" value={p.rep_a} step={0.5} onChange={(n) => set('rep_a', n)} />
            <NumField label="b = u(s₁, s₂)" value={p.rep_b} step={0.5} onChange={(n) => set('rep_b', n)} />
            <NumField label="c = u(s₂, s₁)" value={p.rep_c} step={0.5} onChange={(n) => set('rep_c', n)} />
            <NumField label="d = u(s₂, s₂)" value={p.rep_d} step={0.5} onChange={(n) => set('rep_d', n)} />
            <NumField label="Cuota inicial x₀" value={p.rep_x0} min={0.02} max={0.98} step={0.05} onChange={(n) => set('rep_x0', n)} />
            <NumField label="Horizonte T" value={p.rep_T} min={2} max={20} step={1} onChange={(n) => set('rep_T', n)} />
          </div>
        </div>
      )}

      {/* 9. Shapley */}
      {activeModel === 'shapley' && (
        <div className="space-y-2.5">
          <div className="grid grid-cols-3 gap-1.5">
            <TextField label="J1" value={p.sh_p1} onChange={(s) => set('sh_p1', s)} />
            <TextField label="J2" value={p.sh_p2} onChange={(s) => set('sh_p2', s)} />
            <TextField label="J3" value={p.sh_p3} onChange={(s) => set('sh_p3', s)} />
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <NumField label="v({1})" value={p.sh_v1} onChange={(n) => set('sh_v1', n)} />
            <NumField label="v({2})" value={p.sh_v2} onChange={(n) => set('sh_v2', n)} />
            <NumField label="v({3})" value={p.sh_v3} onChange={(n) => set('sh_v3', n)} />
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <NumField label="v({1,2})" value={p.sh_v12} onChange={(n) => set('sh_v12', n)} />
            <NumField label="v({1,3})" value={p.sh_v13} onChange={(n) => set('sh_v13', n)} />
            <NumField label="v({2,3})" value={p.sh_v23} onChange={(n) => set('sh_v23', n)} />
          </div>
          <NumField label="Gran coalición v({1,2,3})" value={p.sh_v123} onChange={(n) => set('sh_v123', n)} />
        </div>
      )}
    </div>
  );
}
