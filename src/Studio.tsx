import {useEffect,useMemo,useState} from 'react';
import {ArrowUpRight, Upload, Database, SlidersHorizontal, ChartScatter, RotateCcw} from 'lucide-react';
import {createStarterProject} from './engine/examples';
import {simulateIngresoConsumo} from './engine/datasets';
import {parseCSV} from './engine/stats';
import type {Dataset,Project} from './engine/types';

type Fit = {slope:number;intercept:number;r2:number;rmse:number;hc3:number|null};
type Pair = [number,number];
const num=(v:number|null,d=3)=>v==null?'—':Math.abs(v)>=1e5 || (v!==0&&Math.abs(v)<.001)?v.toExponential(2):v.toLocaleString('es-ES',{maximumFractionDigits:d,minimumFractionDigits:d});
const demo=simulateIngresoConsumo({});
function Plot({pairs,fit,residual}:{pairs:Pair[],fit:Fit,residual:boolean}){
  const predict=(x:number)=>fit.slope*x+fit.intercept;
  const points=pairs.map(([x,y])=>[x,residual?y-predict(x):y]);
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const lo=Math.min(...xs),hi=Math.max(...xs);
  const start=residual?0:predict(lo),end=residual?0:predict(hi);
  const bottom=Math.min(...ys,start,end),top=Math.max(...ys,start,end);
  const px=(x:number)=>85+640*(x-lo)/(hi-lo);
  const py=(y:number)=>260-234*(y-bottom)/(top-bottom||1);
  const step=Math.ceil(points.length/1800);
  return <svg viewBox="0 0 756 307" className="plot" role="img" aria-label={residual?'Residuos frente a X':'Dispersión y recta de regresión'}>
    {[0,.25,.5,.75,1].map(t=><g key={t}>
      <path d={'M70 '+(260-t*234)+'H742 M'+(85+t*640)+' 12V275'} stroke="#2c3646" strokeDasharray="4 4"/>
      <text x="58" y={264-t*234} textAnchor="end">{num(bottom+t*(top-bottom),1)}</text>
      <text x={85+t*640} y="299" textAnchor="middle">{num(lo+t*(hi-lo),1)}</text>
    </g>)}
    {points.map(([x,y],i)=>i%step===0&&<circle key={i} cx={px(x)} cy={py(y)} r={step>1?2.6:4.3} fill="#62dfca" fillOpacity=".68" stroke="#9af3df" strokeWidth=".6">
      <title>{num(x)} · {num(y)}</title></circle>)}
    <path d={'M85 '+py(start)+' L725 '+py(end)} stroke="#c1a4ff" strokeWidth="3" strokeLinecap="round"/>
  </svg>
}

export function Studio({open}:{open:(p:Project)=>void}){
  const [source,setSource]=useState<{data:Dataset,csv?:string}>({data:demo});
  const {data,csv}=source;
  const [x,setX]=useState('ingreso'),[y,setY]=useState('consumo');
  const [residual,toggle]=useState(false);
  const [fit,setFit]=useState<Fit>();
  const [error,setError]=useState(''),[fileError,setFileError]=useState('');
  const pairs=useMemo(()=>data.rows.flatMap(row=>{
    const a=row[x],b=row[y];
    return typeof a==='number' && typeof b==='number'?[[a,b] as Pair]:[];
  }),[data,x,y]);
  useEffect(()=>{
    const controller=new AbortController();
    setFit(undefined);setError('');
    if(x===y){setError('Elige dos columnas distintas.');return}
    if(pairs.length>50000){setError('Se admiten hasta 50 000 pares numéricos.');return}
    const native=(window as Window & {webkit?:{messageHandlers:{regression?:{postMessage:(text:string)=>Promise<string>}}}}).webkit?.messageHandlers.regression;
    if(native){
      native.postMessage(pairs.map(p=>p.join(' ')).join('\n')).then(text=>{
        if(!controller.signal.aborted)setFit(JSON.parse(text));
      }).catch(e=>{if(!controller.signal.aborted)setError(e.message)});
      return ()=>controller.abort();
    }
    fetch('/api/fit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pairs}),signal:controller.signal})
    .then(async response=>{
      if(response.status===413) throw Error('La muestra supera el límite de 2 MB.');
      const result=await response.json();
      if(!response.ok) throw Error(result.error);
      if(!controller.signal.aborted)setFit(result);
    }).catch(e=>{if(!controller.signal.aborted)setError(e.message)});
    return ()=>controller.abort();
  },[pairs]);
  async function read(file:File){
    try {
      if(file.size>2_000_000)throw Error('El archivo supera los 2 MB.');
      const csv=await file.text(),data=parseCSV(csv,file.name);
      if(data.numericColumns.length<2 || new Set(data.columns).size!==data.columns.length)
        throw Error('Se necesitan dos columnas numéricas y encabezados únicos.');
      setSource({data,csv});setX(data.numericColumns[0]);setY(data.numericColumns[1]);setFileError('');
    }catch(e){setFileError(String(e))}
  }
  function transfer(){
    const project=createStarterProject();
    project.title=data.name;
    for(const n of project.nodes){
      if(n.type==='simulate' && csv){n.type='csv';n.parameters={csv_text:csv,name:data.name};n.label=data.name}
      if(n.type==='ols'||n.type==='scatter') n.parameters={...n.parameters,x,y,...(n.type==='scatter'?{title:y+' frente a '+x}:{})};
    }
    open(project);
  }
  return <div className="studio"><div className="desk">
    <div className="headline"><div><small>ANÁLISIS EXPLORATORIO</small><h1>{data.name}</h1></div>
      <label className="action"><Upload size={16}/>Importar CSV<input hidden type="file" accept=".csv,.tsv,.txt" onChange={e=>{const file=e.target.files?.[0];if(file)void read(file);e.target.value=''}}/></label>
    </div>
    {fileError&&<p role="alert">{fileError}</p>}
    <div className="work">
      <section className="graph">
        <div className="row"><h2><ChartScatter/>Regresión lineal</h2>
          <div className="switch">{['Ajuste','Residuos'].map((s,i)=><button key={s} aria-pressed={residual===!!i} onClick={()=>toggle(!!i)}>{s}</button>)}</div>
        </div>
        <div className="stats">{[['R²',fit?num(fit.r2,4):'—'],['Pendiente',fit?num(fit.slope):'—'],['RMSE',fit?num(fit.rmse):'—'],['Pares válidos',pairs.length]].map(([label,v])=><div key={label}>{label}<strong>{v}</strong></div>)}</div>
        {fit?<Plot pairs={pairs} fit={fit} residual={residual}/>:<p role="alert">{error||'Calculando…'}</p>}
        <div className="legend"><span>●</span>{residual?'Residuos':y} frente a {x} <b>━</b>{residual?'Cero':'Recta MCO'}{pairs.length>1800?' · Vista reducida':''}</div>
      </section>
      <section className="settings">
        <h2><SlidersHorizontal/>Modelo</h2>
        {([['Respuesta · Y',y,setY],['Explicativa · X',x,setX]] as const).map(([label,v,set])=><label key={label}>{label}
          <select value={v} onChange={e=>set(e.target.value)}>{data.numericColumns.map(c=><option key={c}>{c}</option>)}</select></label>)}
        <div className="summary">
          <div>Constante <b>{fit?num(fit.intercept):'—'}</b></div>
          <div title="Error estándar robusto de la pendiente">Error est. HC3 <b>{fit?num(fit.hc3):'—'}</b></div>
          <div>Filas omitidas <b>{data.rows.length-pairs.length}</b></div>
        </div>
        <button className="action primary" disabled={!fit} onClick={transfer}>Crear flujo <ArrowUpRight size={17}/></button>
      </section>
    </div>
    <section className="table">
      <div className="row"><h2><Database/>Datos <em>{data.rows.length} filas</em></h2>
        {csv?<button className="reset" onClick={()=>{setSource({data:demo});setX('ingreso');setY('consumo');setFileError('')}}><RotateCcw size={14}/>Volver al ejemplo</button>:<span>{data.source}</span>}
      </div>
      <div className="scroll"><table><thead><tr>{data.columns.map(c=><th key={c}>{c}</th>)}</tr></thead>
        <tbody>{data.rows.slice(0,100).map((r,i)=><tr key={i}>{data.columns.map(c=><td key={c}>{r[c]??'—'}</td>)}</tr>)}</tbody></table></div>
      {data.rows.length>100&&<p>Vista previa de las primeras 100 filas</p>}
    </section>
  </div></div>
}
