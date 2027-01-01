import test from 'node:test';
import assert from 'node:assert/strict';
import { EXAMPLE_PROJECTS } from './examples';
import { executeProject } from './runner';
for (const ex of EXAMPLE_PROJECTS.filter(e=>e.category==='Quantlabs IA')) {
  test(ex.title, async()=>{
    const run = await executeProject(ex.project);
    for (const n of ex.project.nodes) assert.equal(run.nodes[n.id].status,'succeeded',n.id);
  });
}
