// Runs in the isolated print view. All measurements are CSS pixels.
(() => {
  const report = document.querySelector('.report-page');
  if (!report) return null;
  const rect = el => el.getBoundingClientRect();

  const header = report.querySelector('header');
  if (!header) return null;
  if (header.textContent.length < 650) header.remove();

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
    // Prefer keeping compact steps with their figures and tables.
    if (rect(article).height < limit*.76) keep(article,preferred);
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
  // Append the front matter outside the measured report so it cannot reflow
  // the body. The order in the returned array determines the PDF page order.
  const height = Math.floor(800 * printableHeight / printableWidth);
  const front = [];
  function add(parent, tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text) el.textContent = text;
    parent.append(el);
    return el;
  }
  function frontPage(kind) {
    const page = add(document.body,'section','pdf-front '+kind);
    const y = end + 40 + front.length * (height+10);
    Object.assign(page.style,{top:y+'px',height:height+'px'});
    front.push({top:y,height,width:800,links:[]});
    return page;
  }

  const cover = frontPage('pdf-cover');
  const module = header.querySelector('.uppercase')?.textContent;
  add(cover,'div','eyebrow',module ? 'Módulo '+module : 'Informe de análisis');
  const title = add(cover,'h1','',header.querySelector('h1')?.textContent || 'Informe econométrico');
  const objective = add(cover,'p','',header.querySelector('p')?.textContent);
  if (!module && !header.dataset.hasObjective) {
    const methods = Array.from(report.querySelectorAll('article h3'), h=>h.textContent.trim());
    if (methods.length && methods.length <= 6 && methods.join(' · ').length < 155)
      objective.textContent = methods.join(' · ');
  }
  // Decorative contours, separate from the charts of observed data.
  const art = document.createElementNS('http://www.w3.org/2000/svg','svg');
  art.setAttribute('viewBox','0 0 800 285');
  art.setAttribute('class','contours');
  for (let i=0;i<32;i++) {
    const path = document.createElementNS(art.namespaceURI,'path');
    const t=i/31;
    path.setAttribute('d',`M0 ${118+130*t} C180 ${240-190*t} 250 ${-160+500*t} 435 ${118+93*t} S680 ${320-320*t} 800 ${32+138*t}`);
    path.setAttribute('fill','none');
    path.setAttribute('stroke',i===15?'#ac4b16':i<15?'#007770':'#164e70');
    path.setAttribute('stroke-width',i===15?'2.4':'1.2');
    path.setAttribute('opacity',i===15?'1':'.68');
    art.append(path);
  }
  cover.append(art);
  const details = add(cover,'dl');
  for (const field of header.querySelectorAll('.grid > div')) {
    const group = add(details,'div');
    add(group,'dt','',field.firstElementChild.textContent);
    add(group,'dd','',field.lastElementChild.textContent);
  }
  for (let size=66; size>24 && rect(title).height>260; size-=2)
    title.style.fontSize=(size-2)+'px';
  if (cover.scrollHeight > height) art.style.display='none';
  if (cover.scrollHeight > height) {
    // Full text is retained in the body for unusually long project metadata.
    objective.remove();
    title.style.display='-webkit-box';
    title.style.webkitBoxOrient='vertical';
    title.style.webkitLineClamp='12';
    title.style.overflow='hidden';
  }

  const entries = [];
  let index;
  function newIndex() {
    index = frontPage('pdf-index');
    add(index,'div','eyebrow','Contenido');
    add(index,'h1','',front.length===2?'Índice':'Índice · continuación');
    const headings = add(index,'div','index-head');
    for (const label of ['PASO','SECCIÓN','PÁGINA']) add(headings,'span','',label);
  }
  newIndex();
  for (const heading of report.querySelectorAll('h2,article > div:first-child > h3')) {
    if (!rect(heading).height) continue;
    const step = heading.tagName==='H3';
    const row = add(index,'div',step?'entry':'entry section');
    add(row,'b','',step?heading.previousElementSibling.textContent.replace(/^Paso\s*/,'').padStart(2,'0'):'');
    add(row,'span','',heading.textContent.trim());
    const number = add(row,'strong');
    if (rect(row).bottom > rect(index).bottom-18) {
      newIndex();
      index.append(row);
    }
    const page = cuts.findIndex(y=>y>rect(heading).top+rect(heading).height/2);
    if (page < 1) throw Error('Sección sin página');
    entries.push({row,number,page,index,sheet:front.at(-1)});
  }
  for (const {row,number,page,index,sheet} of entries) {
    const target = page + front.length;
    number.textContent = String(target);
    sheet.links.push({top:rect(row).top-rect(index).top,height:rect(row).height,target});
  }
  return front.concat(cuts.slice(1).map((bottom,i)=>({
    top:cuts[i],height:bottom-cuts[i],width,links:[]
  })));

})()
