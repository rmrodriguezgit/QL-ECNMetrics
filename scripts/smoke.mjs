import {spawn} from 'node:child_process';
import assert from 'node:assert/strict';
import {once} from 'node:events';
const root='build/macOS/QL-ECNMetrics.app/Contents/';
const child=spawn(root+'MacOS/node',[root+'Resources/server.mjs'],{env:{PORT:'43873',NODE_ENV:'production',ECN_SESSION:'test'},stdio:['pipe','pipe','inherit']});
try{
  await Promise.race([once(child.stdout,'data'),once(child,'exit').then(()=>{throw Error('No se pudo iniciar')})]);
  const url='http://127.0.0.1:43873/api/fit';
  assert.equal((await fetch(url)).status,403);
  const response=await fetch(url,{method:'POST',headers:{'X-ECN-Session':'test','Content-Type':'application/json'},body:JSON.stringify({pairs:[[0,1],[1,3],[2,5]]})});
  const body=await response.text();
  assert.equal(response.status,200,body);
  assert.equal(JSON.parse(body).slope,2);
  console.log('Regresión verificada dentro de la aplicación');
} finally {child.kill()}
