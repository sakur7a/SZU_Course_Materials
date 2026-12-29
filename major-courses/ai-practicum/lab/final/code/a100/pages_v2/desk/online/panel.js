let jobBusy=false, seenJob=''
const stages=[['审校导出','snapshot'],['同步','transfer','waiting','prepare'],['YOLO','yolo'],['PP-OCRv5','ocr'],['A100 评估','evaluate','export','review'],['权重核验','gate'],['发布','publish','done']]
const jobLabels={idle:'就绪',running:'进行中',failed:'失败',interrupted:'已中断',rejected:'未通过准入',published:'发布成功',unchanged:'无需更新'}
const pct=v=>(100*v).toFixed(2)+'%'
function verdict(m,b){
 if(m===b)return '基准'
 const misses=[]
 if(m.pages!==30||m.gt!==240)misses.push('验证不完整')
 if(m.map50<b.map50)misses.push('检测下降')
 if(m.ocr_accuracy<b.ocr_accuracy)misses.push('文字下降')
 if(!(m.f1>b.f1))misses.push('F1 未提高')
 if(m.latency_p95_ms>b.latency_p95_ms*1.2)misses.push('时延超限')
 return misses.join(' · ')||'通过'
}
function drawMetric(heading,rows){
 const box=$('measurements'),grid=make('table','')
 box.append(make('h3',heading),grid)
 const tr=grid.insertRow()
 for(const label of ['模型','mAP@0.5','文字准确率','整页 F1','P95 / ms','指标校验'])tr.append(make('th',label))
 for(const [label,m] of rows){
  const t=grid.insertRow()
  for(const v of [label,pct(m.map50),pct(m.ocr_accuracy),pct(m.f1),m.latency_p95_ms.toFixed(1)])t.insertCell().textContent=v
  const cell=t.insertCell();cell.textContent=label==='旧权重仅去重'?'仅作对照':verdict(m,rows[0][1])
  cell.className=cell.textContent==='通过'?'ok':cell.textContent==='基准'?'':'miss'
 }
}
async function readJob(){
 const q=await api('training')
 $('training').hidden=false
 const running=q.state==='running'
 $('train').disabled=running||jobBusy; $('train').textContent='一键训练并自动发布'
 $('jobState').textContent=jobLabels[q.state]||q.state
 $('training').dataset.state=q.state
 $('jobMessage').textContent=q.message
 $('pct').textContent=q.percent+'%'
 $('progress').value=q.percent
 const step=stages.findIndex(a=>a.includes(q.stage))
 $('steps').replaceChildren(...stages.map(([label],i)=>make('span',label,i<step||q.state==='published'?'done':i===step?'current':'')))
 $('jobMeta').textContent=[q.job,q.parent?'起点 '+q.parent:'',q.added?'本轮 '+q.added+' 页 / '+q.boxes+' 题':'',q.pages?'累计 '+q.pages+' 页 / '+q.labels+' 题':'',q.snapshot?'快照 '+q.snapshot.slice(0,12):'',q.peak?'采样峰值 '+q.peak+' MiB':''].filter(Boolean).join('　·　')
 const key=[q.job,q.state,q.snapshot,q.stage,Object.keys(q.scores||{}).length].join('/')
 if(key!==seenJob){
  $('measurements').replaceChildren()

  if(q.scores)drawMetric('labserver · GPU 0 · 30 页验证集',Object.entries(q.scores).map(([k,m])=>[({parent:'本轮基准','parent-nms':'旧权重仅去重',update:'双模型更新','ocr-only':'仅更新识别器','det-only':'仅更新检测器'})[k]+(k===q.best?' ✓':''),m]))
  const releases=await api('releases')
  const prev=active;await health()
  if(prev&&prev!==active)reset()
  if(releases.versions.join()!==Array.from($('versions').options).map(a=>a.value).join()){
    $('versions').replaceChildren(...releases.versions.map(v=>new Option(v,v)));$('versions').value=active
  }
  seenJob=key
 }
}
$('train').onclick=async()=>{
 if(jobBusy)return
 jobBusy=true;$('train').disabled=true
 try{
  const r=await fetch('/training/start',{method:'POST',headers:{'X-Training':'local'}})
  const result=await r.json()
  if(!r.ok)throw Error(result.detail||'任务启动失败')
  seenJob=''
 }catch(e){$('notice').textContent=e.message}
 finally{jobBusy=false;await readJob()}
}
async function pollJob(){
 try{await readJob()}catch(e){if(!$('training').hidden)$('jobMessage').textContent='正在重新连接训练服务…'}
 setTimeout(pollJob,$('training').dataset.state==='running'?2000:7000)
}
pollJob()
