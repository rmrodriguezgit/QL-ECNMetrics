// Runs in the isolated print view. All measurements are CSS pixels.
(() => {
  const report = document.querySelector('.report-page');
  if (!report) return null;
  const rect = el => el.getBoundingClientRect();

  // Repeat the first column on each horizontal group of a wide preview.
  for (const table of report.querySelectorAll('table[data-preview]')) {
    const count = table.rows[0]?.cells.length ?? 0;
    if (count <= 8) continue;
    for (let start = 1; start < count; start += 7) {
      const part = table.cloneNode(true);
      for (const row of part.rows)
        for (let i = count - 1; i > 0; i--)
          if (i < start || i >= start + 7) row.deleteCell(i);
      table.before(part);
    }
    table.remove();
  }

  const width = Math.ceil(Math.max(document.body.scrollWidth, 800));
  const limit = Math.floor(width * printableHeight / printableWidth) - 2;

  // Oversized tables become independent tables. Freeze column widths so that
  // wrapping stays the same when each group has a different set of values.
  for (const table of report.querySelectorAll('table')) {
    if (rect(table).height <= limit || table.tBodies.length !== 1) continue;
    const rows = Array.from(table.tBodies[0].rows);
    if (rows.length < 2) continue;
    const head = table.tHead?.rows[0];
    const widths = head && Array.from(head.cells, c => rect(c).width);
    const template = table.cloneNode(true);
    template.tBodies[0].replaceChildren();
    if (widths && head.cells.length && Array.from(head.cells).every(c => c.colSpan === 1)) {
      template.style.tableLayout = 'fixed';
      Array.from(template.tHead.rows[0].cells).forEach((c,i) => c.style.width = widths[i]+'px');
    }
    // Leave room for the caption on the first group.
    const caption = table.previousElementSibling;
    const captionHeight = caption && rect(caption).height < 90
      ? Math.min(100,Math.max(0,rect(table).top-rect(caption).top)) : 0;
    let capacity = limit - captionHeight;
    let part;
    function newGroup() {
      part = template.cloneNode(true);
      table.before(part);
    }
    newGroup();
    for (const row of rows) {
      part.tBodies[0].append(row);
      if (rect(part).height > capacity && part.tBodies[0].rows.length > 1) {
        capacity = limit;
        newGroup();
        part.tBodies[0].append(row);
      }
    }
    table.remove();
  }

  const hard = [], preferred = [];
  function keep(el, list, last = el) {
    const start = Math.floor(rect(el).top);
    const end = Math.ceil(rect(last).bottom);
    if (end > start && (list === hard || end-start <= limit))
      list.push([start,end]);
  }
  for (const el of report.querySelectorAll('table,svg,img,canvas,figure')) {
    if (!rect(el).height) continue;
    keep(el,hard);
    const wrapper = el.parentElement;
    const heading = el.matches('table') && el.previousElementSibling
      ? el.previousElementSibling : wrapper.previousElementSibling;
    if (heading && rect(heading).height < 85) keep(heading,preferred,el);
    if (wrapper.querySelectorAll('table,svg,img,canvas').length === 1) keep(wrapper,preferred);
  }
  for (const el of report.querySelectorAll('header,footer,p,li,h1,h2,h3,h4,.grid > div,article > div,.rounded-xl,.rounded-lg')) {
    if (rect(el).height < limit * .58) keep(el,preferred);
  }
  for (const article of report.querySelectorAll('article')) {
    if (article.children.length >= 2) keep(article,preferred,article.children[1]);
  }
  for (const el of report.querySelectorAll('[data-report-charts]')) {
    const first = el.querySelector('svg[role="img"]');
    if (first) keep(el,preferred,first);
  }
  for (const el of report.querySelectorAll('h2,h3,h4')) {
    const title = el.closest('article > div:first-child.flex') ?? el;
    if (title.nextElementSibling) keep(title,preferred,title.nextElementSibling);
  }
  const walker = document.createTreeWalker(report,NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  while (walker.nextNode()) {
    range.selectNodeContents(walker.currentNode);
    for (const line of range.getClientRects())
      if (line.height > 0) hard.push([Math.floor(line.top),Math.ceil(line.bottom)]);
  }

  // Merge overlapping protected regions, including parallel columns. If a
  // single object exceeds A4, Swift scales that page instead of clipping it.
  hard.sort((a,b)=>a[0]-b[0]);
  const regions = [];
  for (const interval of hard) {
    const last = regions.at(-1);
    if (last && last[1] > interval[0]) last[1] = Math.max(last[1],interval[1]);
    else regions.push(interval);
  }
  const end = Math.ceil(rect(report).bottom);
  const cuts = [0];
  let top = 0;
  while (top < end) {
    let next = Math.min(end,top+limit);
    while (next < end) {
      const object = regions.find(([a,b]) => a < next && next < b);
      if (object) {
        if (object[0] <= top + 12) {
          next = object[1];
          break;
        }
        next = object[0];
        continue;
      }
      const block = preferred.find(([a,b]) => a < next && next < b && a > top+limit*.52);
      if (!block) break;
      // A preferred break must never split a chart in the adjacent column.
      const overlap = regions.find(([a,b]) => a < block[0] && block[0] < b);
      if (overlap && overlap[0] <= top+limit*.52) break;
      next = block[0];
    }
    if (next <= top) throw Error('No se pudo paginar el informe.');
    if (end-next < 12) next = end;
    // Avoid pages containing only the margin above a full-page table.
    if (next-top < 80 && !regions.some(([a,b]) => a < next && b > top)) {
      const upcoming = regions.find(([a]) => a === next);
      if (upcoming) next = upcoming[1];
    }
    cuts.push(next);
    top = next;
  }
  return [width,...cuts];
})()
