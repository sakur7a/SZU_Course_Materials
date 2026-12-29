let info=null,submitted=false,lastProof='',previous=null
const stages=n=>{for(let j=1;j<=3;j++)$('s'+j).className=j===n?'now':j<n?'past':''}
async function proof(id){
 if(!id)return
 const q=await api('demo/task/'+id)
 $('event').hidden=false
 $('taskid').textContent='任务 #'+q.task+' · '+q.status
 $('item').textContent=q.correction||'已记录错误类型'
 $('trace').textContent='已从 Label Studio 读回并核对　·　原图 '+q.image.slice(0,10)+'　·　预测 '+q.prediction.slice(0,10)+'　·　'+q.boxes+' 个框'
 $('visit').href=$('ls').href+'?task='+q.task
 stages(3);lastProof=id
}
async function refresh(){
 const a=await api('demo');if(info&&info.key!==a.key){location.reload();return}info=a;active=a.active;queue(a.queue)
 $('notice').textContent=''
 $('status').textContent='R3 · 反馈配额版'
 $('device').textContent=a.ready?a.device:'正在加载本机模型…'
 $('run').textContent=a.ready?'开始识别':'模型载入中…'
 $('ls').href='http://127.0.0.1:18191/projects/'+a.project+'/data'
 $('project').textContent='Label Studio · 项目 '+a.project
 const id=a.tasks[0]?.task_id
 if(id&&id!==lastProof)await proof(id)
 $('sync').hidden=!(a.queue.failed+a.queue.pending)
 controls()
}
$('review').onsubmit=e=>{
 e.preventDefault()
 act(async()=>{
 const ok=$('review').judgment.value==='ok',types=ok?[]:new FormData(e.target).getAll('types')
 if(!ok&&!types.length)throw Error('请选择至少一种错误类型')
 let text=$('text').value.trim()
 if(text&&idx>=0&&types.includes('recognition'))text='框 '+String(idx+1).padStart(2,'0')+' · '+pred.regions[idx].text+' → '+text
 const before=info.queue.awaiting_annotation
 msg('正在向 Label Studio 提交…')
 const d=await api('feedback',{prediction_id:pred.prediction_id,correct:ok,error_types:types,corrected_text:ok?'':text})
 submitted=true;queue(d.queue)
 if(ok){msg('已记录整页正确');return}
 if(!d.job?.task_id){msg('已保存，请重试回流',true);$('sync').hidden=false;return}
 await proof(d.job.task_id)
 $('delta').textContent=before===d.queue.awaiting_annotation?'同图合并，待办数量不变':'待标注 '+before+' → '+d.queue.awaiting_annotation
 msg('已确认标注任务 #'+d.job.task_id)
 $('queue').scrollIntoView({behavior:'smooth',block:'nearest'})
 })
}
$('fresh').onclick=()=>{if(confirm('保留现有记录，在新的空队列中演示？'))act(async()=>{await api('fresh',{});location.reload()})}
$('sync').onclick=()=>act(async()=>{await api('queue/sync',{});await refresh()})
async function poll(){
 try{await refresh()}catch(e){$('notice').textContent='正在连接本机服务 · '+e.message}
 setTimeout(poll,info?.ready?4500:1000)
}
sample().then(poll).catch(e=>msg(e.message,true))
