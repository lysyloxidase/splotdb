// Headless-Chrome smoke test for tools/quantitative_gold_review_v02.html (DevTools protocol, no npm packages).
// Usage: node [--experimental-websocket] gold_review_v02_e2e.mjs <chrome> <html> <outdir> <port>
import {spawn} from 'node:child_process';
import fs from 'node:fs';
const [,, chromePath, html, out, port] = process.argv;
const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${out}/profile`, '--no-first-run', 'about:blank'], {stdio: 'ignore'});
const sleep = ms => new Promise(r => setTimeout(r, ms));
try {
  let tabs; for (let i = 0; i < 75; i++) { try { tabs = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); if (tabs.some(t => t.type === 'page')) break } catch {} await sleep(200) }
  const ws = new WebSocket(tabs.find(t => t.type === 'page').webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const pend = {}; ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pend[m.id]) { pend[m.id](m); delete pend[m.id] } };
  const cdp = (method, params = {}) => new Promise(r => { const i = ++id; pend[i] = r; ws.send(JSON.stringify({id: i, method, params})) });
  const ev = async expr => { const r = await cdp('Runtime.evaluate', {expression: expr, awaitPromise: true, returnByValue: true});
    if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails)); return r.result.result.value };
  await cdp('Page.enable'); await cdp('Page.navigate', {url: 'file://' + html}); await sleep(1500);
  const res = await ev(`(async()=>{
    window.errs=[];addEventListener('error',e=>errs.push(String(e.message)));window.alerts=[];
    window.confirm=()=>true;window.alert=m=>alerts.push(m);window.prompt=()=>'abstract truncated';
    const wait=ms=>new Promise(r=>setTimeout(r,ms));
    window.sel=(sec,a,b)=>{const box=document.querySelector('.text[data-sec="'+sec+'"]');const w=document.createTreeWalker(box,NodeFilter.SHOW_TEXT);let pos=0,n,rg=document.createRange(),sa=0;
      while(n=w.nextNode()){const L=n.length;if(!sa&&a<=pos+L){rg.setStart(n,a-pos);sa=1}if(b<=pos+L){rg.setEnd(n,b-pos);break}pos+=L}
      getSelection().removeAllRanges();getSelection().addRange(rg);document.dispatchEvent(new MouseEvent('mouseup',{bubbles:true}))};
    window.pick=async k=>{await wait(10);const b=[...document.querySelectorAll('#tool button')].find(x=>x.dataset.kind===k);if(!b)throw new Error('toolbar missing');b.click()};
    window.cur=()=>JSON.parse(localStorage.getItem(KEY)).papers['o'+item().order];
    const res={};
    // Non-ASCII initials on purpose: the export filename must keep Unicode letters.
    document.getElementById('reviewer').value='Łó';document.getElementById('reviewer').dispatchEvent(new Event('input'));
    // Calibration paper 1: stale selection must not leak into another paper.
    sel(0,0,4);await wait(10);const leftOpen=document.getElementById('tool').style.display;
    document.querySelector('#map button[data-k="1"]').click();
    res.toolHiddenAfterNav=document.getElementById('tool').style.display==='none'&&leftOpen==='block';
    document.querySelector('#map button[data-k="0"]').click();document.getElementById('reveal').click();res.noStatsConfirmed=cur().no_stats_confirmed===true;
    document.querySelector('[data-task="RECALL"]').click();
    res.recallSecondLocked=document.querySelector('#map button[data-k="1"]').disabled;
    let k=0;while(!item().extractions.length){k++;if(k>3)break}
    const it=item();const e0=it.extractions[0];
    const grp={P_VALUE:'P_VALUE',CONFIDENCE_INTERVAL:'INTERVAL',CREDIBLE_INTERVAL:'INTERVAL',EFFECT_ESTIMATE:'EFFECT',ASSOCIATION_ESTIMATE:'ASSOCIATION'}[e0&&e0.kind]||'COUNT';
    if(e0){sel(e0.section_index,Math.max(0,e0.start_in_normalized_section-1),e0.end_in_normalized_section);await pick(grp);
      sel(e0.section_index,e0.start_in_normalized_section,e0.end_in_normalized_section);await pick(grp)}
    res.duplicateRefused=!e0||(cur().marks.length===1&&alerts.length===1);
    sel(0,0,3);await pick('P_VALUE');
    document.getElementById('done').click();res.earlyCompleteRefused=cur().status!=='COMPLETED';
    document.getElementById('reveal').click();
    const lastBlind=cur().marks.length-1;document.querySelector('[data-del="'+lastBlind+'"]').click();res.retracted=cur().marks[lastBlind].retracted===true;
    it.extractions.forEach((e,j)=>{document.querySelector('[data-mid="'+CSS.escape(e.mention_id)+'"][data-v="'+(j===0?'CORRECT':'UNSURE')+'"]').click();
      const s=document.querySelector('select[data-role="'+CSS.escape(e.mention_id)+'"]');if(s){s.value='ENROLLED_OR_TOTAL';s.dispatchEvent(new Event('change',{bubbles:true}))}});
    document.getElementById('done').click();res.firstCompleted=cur().status==='COMPLETED';
    res.secondUnlocked=!document.querySelector('#map button[data-k="1"]').disabled;
    document.getElementById('next').click();document.getElementById('skip').click();res.skipped=cur().status==='SKIPPED'&&cur().skip_reason==='abstract truncated';
    // Re-opening paper 1 would drop the later skipped paper: declining the confirm keeps everything closed; re-clicking the same verdict is a no-op.
    document.getElementById('prev').click();
    if(it.extractions.length){window.confirm=()=>false;document.querySelector('[data-mid="'+CSS.escape(it.extractions[0].mention_id)+'"][data-v="WRONG_KIND"]').click();
      res.reopenDeclined=cur().status==='COMPLETED'&&cur().verdicts[it.extractions[0].mention_id]==='CORRECT';
      document.querySelector('[data-mid="'+CSS.escape(it.extractions[0].mention_id)+'"][data-v="CORRECT"]').click();res.sameVerdictNoop=cur().status==='COMPLETED';window.confirm=()=>true}
    else{res.reopenDeclined=true;res.sameVerdictNoop=true}
    // Precision task: judge everything on the first paper.
    document.querySelector('[data-task="PRECISION"]').click();const pit=item();
    pit.extractions.forEach(e=>{document.querySelector('[data-mid="'+CSS.escape(e.mention_id)+'"][data-v="CORRECT"]').click();
      const s=document.querySelector('select[data-role="'+CSS.escape(e.mention_id)+'"]');if(s){s.value='ARM_OR_CONTROL_GROUP';s.dispatchEvent(new Event('change',{bubbles:true}))}});
    document.getElementById('done').click();res.precisionCompleted=cur().status==='COMPLETED';res.precisionTargets=pit.extractions.length;
    // A structurally broken backup is refused without touching state.
    const before=localStorage.getItem(KEY);alerts.length=0;
    await document.getElementById('importFile').onchange({target:{files:[new File([JSON.stringify({v:2,packet:H.packet_sha256,papers:{}})],'b.json')],value:'x'}});
    res.badImportRefused=localStorage.getItem(KEY)===before&&alerts.some(a=>a.includes('incomplete'));
    // Keyboard path: focus calibration paper 2 text and place the caret at the start (CDP sends the keys next).
    document.querySelector('[data-task="CALIBRATION"]').click();document.querySelector('#map button[data-k="1"]').click();
    const box=document.querySelector('.text[data-sec="0"]');box.focus();const r=document.createRange();const tn=document.createTreeWalker(box,NodeFilter.SHOW_TEXT).nextNode();r.setStart(tn,0);r.collapse(true);getSelection().removeAllRanges();getSelection().addRange(r);
    return res})()`);
  for (let i = 0; i < 6; i++) {
    await cdp('Input.dispatchKeyEvent', {type: 'keyDown', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39, modifiers: 8});
    await cdp('Input.dispatchKeyEvent', {type: 'keyUp', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39, modifiers: 8});
  }
  await cdp('Input.insertText', {text: 'XYZ'});
  const res2 = await ev(`(async()=>{const wait=ms=>new Promise(r=>setTimeout(r,ms));const res={};
    const text=item().sections[0].text;res.textUnchanged=document.querySelector('.text[data-sec="0"]').textContent===text;
    document.getElementById('markSel').click();await wait(20);
    const b=[...document.querySelectorAll('#tool button')].find(x=>x.dataset.kind==='COUNT');if(b)b.click();
    const m=cur().marks;res.keyboardMark=m.length===1&&m[0].start===0&&m[0].end>0&&m[0].quote===text.slice(0,m[0].end);
    let csv='',name='';URL.createObjectURL=x=>{x.text().then(t=>csv=t);return 'blob:x'};HTMLAnchorElement.prototype.click=function(){name=this.download};
    document.getElementById('export').click();await wait(300);res.filename=name;const exported=csv;
    // A save from another tab turns this tab read-only, and its exports no longer write storage.
    dispatchEvent(new StorageEvent('storage',{key:KEY}));const stored=localStorage.getItem(KEY);
    res.readOnly=document.getElementById('done').disabled&&document.getElementById('bannerInfo').textContent.length>0;
    document.getElementById('export').disabled=false;document.getElementById('export').click();document.getElementById('backup').click();await wait(200);
    res.readOnlyNoWrite=localStorage.getItem(KEY)===stored;
    res.errs=errs;res.csv=exported;return res})()`);
  const v = {...res, ...res2}; fs.writeFileSync(out + '/export.csv', v.csv); delete v.csv;
  console.log(JSON.stringify(v)); ws.close();
} finally {
  // Wait for Chrome to exit so the caller can delete its profile directory without a race.
  const exited = new Promise(r => chrome.once('exit', r)); chrome.kill(); await Promise.race([exited, sleep(5000)]);
}
process.exit(0);
