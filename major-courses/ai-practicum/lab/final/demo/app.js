'use strict';
const $ = id => document.getElementById(id);
const repo = 'https://github.com/sakur7a/SZU_Course_Materials/blob/main/major-courses/ai-practicum/lab/final/';
const paths = {
  github:'M9 22v-4c-4 1.2-4-2-6-2.5M15 22v-4a4 4 0 0 0-1-3.1c3.4-.4 6.9-1.7 6.9-7a5.4 5.4 0 0 0-1.5-3.7A5 5 0 0 0 19 1s-1.2-.4-4 1.5a14 14 0 0 0-6 0C6.2.6 5 1 5 1a5 5 0 0 0-.4 3.2A5.4 5.4 0 0 0 3.1 8c0 5.2 3.5 6.5 6.9 6.9A4 4 0 0 0 9 18',
  expand:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  shrink:'M9 4v5H4m16 0h-5V4m0 16v-5h5M4 15h5v5',
  arrow:'M4 12h16m-7-7 7 7-7 7',back:'M20 12H4m7 7-7-7 7-7',next:'m9 6 6 6-6 6',
  up:'M5 19 19 5M6 5h13v13',close:'m6 6 12 12M6 18 18 6',
  play:'m7 4 13 8-13 8Z',pause:'M8 5v14m8-14v14',
  zoom:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6M7 10h6m-3-3v6',
  scan:'M3 8V4h5m8 0h5v4m0 8v4h-5m-8 0H3v-4M2 12h20M8 8h8m-8 8h5',
  edit:'m15 5 4 4M4 20l4-1 13-13a2.8 2.8 0 0 0-4-4L4 15l-1 5Z M13 20h8',
  check:'M15 5h3a2 2 0 0 1 2 2v13a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h3m0-2h6v4H9zM8 14l3 3 5-6',
  layers:'m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  rocket:'M9 15c0-5 5-13 13-13 0 8-8 13-13 13Zm0-6H5L2 13l6 1m7 1v4l-4 3-1-6M6 17l-3 4 4-2M17 7a1 1 0 1 1-2 0 1 1 0 0 1 2 0Z',
  cycle:'M4 10a8 8 0 0 1 14-4l2 3m0-6v6h-6m6 5a8 8 0 0 1-14 4l-2-3m0 6v-6h6',
  tick:'m4 12 5 5L20 6', picture:'M3 4h18v16H3ZM3 17l6-6 5 5 3-3 4 4M17 8a1 1 0 1 1-2 0 1 1 0 0 1 2 0',
  chart:'M4 4v16h16M8 15l4-5 3 2 5-7',
};
function icon(key) {
  return `<svg aria-hidden="true" class="ico" viewBox="0 0 24 24"><path d="${paths[key]}"/></svg>`;
}
document.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
const stages = [
  ['home','项目概览',''],
  ['recognize','整页识别','scan'],
  ['feedback','纠错回流','edit'],
  ['review','标注审校','check'],
  ['quota','反馈选样','layers'],
  ['train','增量训练','chip'],
  ['publish','验证发布','rocket'],
  ['results','实验结果','chart']
];
const shots = {
  recognition:'整页识别与第 05 框纠错',return:'反馈回流与任务回执',studio:'Label Studio 审校记录',
  training:'从 Label Studio 导出已审校数据',published:'验证结果与发布记录'
};
const sources = [
  ['人工智能课程实训 · 课程大作业','README.md'],
  ['公开合成样页与识别记录','samples/样页核对.json'],
  ['识别与反馈截图','demo/media/return.png'],
  ['Label Studio 审校回放','results/审校回放.csv'],
  ['逐轮选样与模型版本记录','results/独立确认_版本链.csv'],
  ['增量训练记录','demo/media/training.png'],
  ['发布前后验证数据','demo/media/validation.csv'],
  ['独立测试配对结果','results/独立确认_配对区间.csv']
];
let page=0, round=0, mix=0, playing=false, deadline, animation;
const pad=n=>String(n).padStart(2,'0');
function paper(i=0,compare=false) {
  const s=compare?{...versions[i],width:768,height:768}:samples[i];
  const file=compare?'numbers.png':i===0?'worksheet.jpg':s.file.slice(0,2)+'.jpg';
  return `<div class="page"><img src="media/${file}" alt="手写作业样页，叠加了模型输出的检测框">
    ${s.regions.map((r,j)=>{
      const [x,y,a,b]=r.xyxy;
      const issue=compare?x<350 && y>240 && y<350:i===0&&j===4;
      const duplicate=j>0 && Math.abs(s.regions[j-1].xyxy[0]-x)<25 && Math.abs(s.regions[j-1].xyxy[1]-y)<25;
      return `<span class="box ${issue?'issue':''}" style="left:${x/s.width*100}%;top:${y/s.height*100}%;width:${(a-x)/s.width*100}%;height:${(b-y)/s.height*100}%"><b style="${duplicate?'left:auto;right:0':''}">${pad(j+1)}</b></span>`;
    }).join('')}</div>`;
}

const stops = [
 ['home',14],['abstract',18],['recognize',24],['feedback',28],['review',21],
 ['quota',32],['train',22],['publish',24],['comparison',26],['results',31]
];
function teaser() {
 const cards=[
  ['整页识别','recognize',`<img class="raw" src="media/worksheet.jpg" alt="手写作业原图">${icon('arrow')}${paper()}`],
  ['纠错回流','feedback',`<div class="fix"><div class="hand"></div><div><code><s>0</s>=2k+b</code>${icon('arrow')}<code><b>D</b>=2k+b</code></div><small>第 05 框 &nbsp; · &nbsp; 置信度 94.0%</small></div>`],
  ['审校与选样','quota',`<div class="sampleView"><img src="media/studio.png" alt="标注平台的作业审校记录"></div>${icon('arrow')}<div class="tinyPool">${[1,2,3,4,5,6].map(n=>`<i>${n<3?'7':'x'}</i>`).join('')}</div>`],
  ['训练与发布','publish',`<div class="before"><small>更新前</small>54.43%</div>${icon('arrow')}<div class="after"><small>发布版</small>58.50%</div><span class="scope">整页 F1 · 30 页验证集</span>`]
 ];
 return `<figure class="overview"><div class="montage">${cards.map(([title,id,body],i)=>`<a href="#${id}"><strong>${'①②③④'[i]} ${title}</strong><div class="mini">${body}</div></a>`).join('')}</div>
 <figcaption><b>图 1　从识别到发布。</b> 上排展示一次错读和修订，下排展示独立的审校、选样与训练记录。点击任一部分查看对应环节。</figcaption></figure>`;
}
function abstract() {
 return `<section id="abstract" class="alt"><div class="container">
 <h2>项目概览</h2>
 <div class="abstract"><p>一张作业有八道题。模型把字母 D 读成数字 0，却给出了 <b>94.0%</b> 的置信度。只检查置信度低的结果，就会漏掉这类错误。</p>
 <p>我们从 <b>30 页、240 题</b> 起步，让用户能指出具体哪一框读错了。审校人员核对整页后，系统根据上一版模型的错误分布，决定下一轮该补多少数字题和含字母题。模型通过验证后接收新的作业与反馈。</p></div>
 <div class="loop">${stages.slice(1,7).map(([id,name,key],i)=>`<a href="#${id}">${icon(key)}${name}</a>${i<5?icon('arrow'):''}`).join('')}
 <span><b>新版继续识别，收集下一轮反馈</b></span></div>
 </div></section>`;
}
function shot(name, cls='') {
 return `<button class="shot ${cls}" data-shot="${name}" aria-label="放大查看${shots[name]}"><img src="media/${name}.png" alt="${shots[name]}"></button>`;
}
const stepText=[
 null,
 ['先用 YOLO26n 在整页作业上框出算式，再让 PP-OCRv5 逐框转写。每个结果都能对应到原图中的位置。','这页检测到 8 个框。看左列第三行，模型把开头的 D 读成了 0。','审校台 · 实测识别结果'],
 ['用户选中第 05 框，标记文字错误，填入正确算式。系统把原图、模型版本、预测快照和修订建议一起送到 Label Studio。','平台返回任务 #75，待标注从 0 变为 1。此时反馈还没有进入训练集。','审校台 · 任务回执'],
 ['审校时要检查整页是否漏框、多框或读错。确认后，检测器得到位置标签，识别器得到算式切图与文字。','图中是另一批审校回放。用公开参考标注模拟修订，真实调用平台接口，三轮共导出 18 页、144 题。','Label Studio · 审校回放'],
 ['每轮普通页和方格页各选 3 张。先看每种版式下报错最多的 3 页，用其中数字题和含字母题的比例定配额。','再按版式和题型随机抽页，既补充薄弱题型，也保留不同难度的笔迹。','独立对照实验 · 每轮新增 6 页'],
 ['在另一次 A100 增量训练验收中，系统从 Label Studio 导出两批共 48 页修订，合并已有样本，得到 96 页、768 题。','这批修订用公开参考标注模拟。系统保存训练快照，分别验证双模型更新、只更新检测器和只更新识别器。','增量训练 · 独立工程验收'],
 ['在同一批 30 页上，检测 mAP 和文字准确率都不能下降，整页 F1 必须提高，P95 耗时不能超过基线的 1.2 倍。','双模型一起更新时，文字准确率下降。最终只更新识别器并启用重复框抑制。新版继续识别、接收反馈，旧版可回滚。','发布记录 · 30 页验证集']
];
function labels(texts) {
  return `<div class="seg">${texts.map((t,i)=>`<button data-tab="${i}">${t}</button>`).join('')}</div>`;
}
function media(n) {
 switch(n) {
 case 1:return `<div class="ocr">${paper()}<div class="scanList"><strong>识别结果 <small>置信度</small></strong>
   ${samples[0].regions.map((r,i)=>`<div><span>${pad(i+1)}</span><code>${r.text.replaceAll('&','&amp;').replaceAll('<','&lt;')}</code><span>${(100*r.ocr_score).toFixed(1)}%</span></div>`).join('')}</div></div>`;
 case 2:return `<div class="proof">
   <div class="compare"><div><small>原图 · 第 05 框</small><div class="hand"></div></div><div><small>模型转写</small><code><s>0</s>=2k+b</code></div>${icon('arrow')}<div><small>用户修正</small><code><b>D</b>=2k+b</code></div></div>
   <div class="receipt"><div class="returnHead">${icon('check')} Label Studio 回执 <span>待标注 &nbsp; 0 → 1</span></div>
   ${shot('return','crop')}</div>
   <div class="trace">原图 <code>7398e5f26b</code> &nbsp; / &nbsp; 预测 <code>062d0dc8be</code> &nbsp; / &nbsp; 任务 <code>#75</code></div></div>`;
 case 3:return shot('studio');
 case 4:return `<div class="quota panel"><div class="panelhead"><strong>选样记录 · 种子 610001</strong>${labels(['第 1 轮','第 2 轮','第 3 轮'])}</div><div id="allocation"></div>
   <div class="legend"><span>数字题</span><span>含字母题</span></div></div>`;
 case 5:return `<div class="train"><div class="trainpath"><b>已审校 48 页</b>${icon('arrow')}<b>累计 96 页</b>${icon('arrow')}<b>768 道题</b></div>${shot('training')}<div class="models"><div>YOLO26n <strong>16 <small>轮</small></strong></div><div>PP-OCRv5 <strong>534 <small>步</small></strong></div></div></div>`;
 case 6:return `<div class="publish"><div class="metric"><span>整页 F1</span>54.43% ${icon('arrow')} <b>58.50%</b></div>${shot('published')}<small>已发布 &nbsp; live-462cfb5ebd3b &nbsp; · &nbsp; P95 耗时 70.7 → 64.9 ms</small></div>`;
 }
}

function step(n) {
 const [desc,aside,cap]=stepText[n];
 const shotName=['','recognition','return','studio','','training','published'][n];
 const [id,name]=stages[n];
 return `<section id="${id}" class="stage ${n%2?'':'alt'}"><div class="container">
   <h2><span>${pad(n)}</span>${name}</h2>
   <p class="lead">${desc}</p>
   <figure><div class="screen">${media(n)}</div>
   <figcaption><b>图 ${n+1}　${cap}。</b> ${aside}</figcaption></figure>
   <div class="links">
   ${n===1?'<button id="gallery">更多样页</button>':''}
   ${n===6?'<a href="#comparison">四版同页对比</a>':''}
   ${shotName?`<button data-shot="${shotName}">${icon('zoom')} 查看实测截图</button>`:''}
   ${sourceLink(n)}</div></div></section>`;
}
function sourceLink(n) {
 const [title,file]=sources[n];
 return `<a target="_blank" rel="noopener" href="${repo+file}">${title} ${icon('up')}</a>`;
}
function comparison(){
 return `<section id="comparison"><div class="container">
 <h2>四版模型，同一张作业</h2>
 <p class="lead">看左列第二题。冷启动模型把括号读成了 1，发布版恢复了括号，也去掉了重复框。右列第三题仍有漏检。</p>
 <div class="versionView"><div class="versions" aria-label="选择模型版本">${['冷启动','直接挑错','反馈配额','最终发布'].map((v,i)=>`<button data-version="${i}">${v}</button>`).join('')}</div><div id="sheet"></div><div id="output"></div></div>
 <figcaption><b>图 8　离线模型包实测。</b> 四版模型使用同一张数字题样页。列表保留每个检测框及原始转写，检测框数量不等于答对题数。</figcaption>
 </div></section>`;
}
function fillRows(container,regions,compare){
 container.replaceChildren();
 regions.forEach((r,j)=>{
  const row=document.createElement('div');
  if(compare&&r.xyxy[0]<350&&r.xyxy[1]>240&&r.xyxy[1]<350)row.className='highlight';
  row.innerHTML=`<span>${pad(j+1)}</span><code></code><span>${(100*r.ocr_score).toFixed(1)}%</span>`;
  row.querySelector('code').textContent=r.text;
  container.append(row);
 });
}
function showVersion(i){
 const result=versions[i];
 $('sheet').innerHTML=paper(i,true);
 $('output').innerHTML=`<strong>${result.version} · ${result.regions.length} 个检测框</strong><div class="rows"></div>`;
 fillRows($('output').lastChild,result.regions,true);
 document.querySelectorAll('[data-version]').forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
}
function allocate() {
 const counts=[[1,2,1],[3,3,3],[4,3,4]];
 $('allocation').innerHTML=counts.map((c,k)=>{
   const num=c[round];
   const items=Array.from({length:6},(_,i)=>`<span style="--i:${i}" class="tile ${i>=6-num?'letter':''}">${i>=6-num?'x':'7'}</span>`).join('');
   return `<div class="strategy"><div>${['同池随机','固定均分','自主反馈配额'][k]}<small>含字母 <b>${num}</b> 页</small></div><div class="tiles">${items}</div></div>`;
 }).join('');
 document.querySelectorAll('#quota .seg button').forEach((b,i)=>b.setAttribute('aria-pressed',i===round));
}

// Independent 48-page evaluation. Each row is R1–R3, averaged over 16 paired seeds.
const experiments=[
 {values:[[31.33077,34.53723,36.73512],[34.5704,39.14663,42.4546],[36.29502,39.77595,41.95799]],
  delta:'+5.22', win:14, ci:'+2.46 至 +8.18', conclusion:'两类题各半时，反馈配额优于随机，略低于固定均分的 42.45%。按原来的 4 ∶ 1 比例加权后，对随机的优势消失。'},
 {values:[[42.79994,45.41453,46.70412],[42.60324,45.99026,48.00593],[42.83581,45.21926,46.6671]],
  delta:'−0.04', win:7, ci:'−2.69 至 +2.59', conclusion:'按候选池的题型比例加权，反馈配额与随机几乎持平。收益取决于目标题型的覆盖需求。'}
];

function result(){
 return `<section id="results" class="alt"><div class="container">
 <h2>同样的标注预算，反馈选样有效吗？</h2>
 <p class="lead">每轮每组新增 6 页，在 48 页独立测试集上比较 16 对种子的平均整页 F1。切换题型权重，查看结论如何变化。</p>
 <div class="findings"><div id="finding" aria-live="polite"></div>
 <div class="screen"><div class="panel chart"><div class="panelhead"><strong>整页 F1</strong>${labels(['两类各半','数字 ∶ 含字母 = 4 ∶ 1'])}</div>
 <div id="bars"></div><div class="legend"><span>同池随机</span><span>固定均分</span><span>反馈配额</span></div></div></div></div>
 <div class="links"><button id="details">评估口径 ${icon('up')}</button>${sourceLink(7)}</div>
 </div></section>`;
}
function chart(){
 const e=experiments[mix];
 $('finding').innerHTML=`<div class="delta"><b>${e.delta}</b> 个百分点 <small>末轮反馈配额相对随机</small></div>
 <p>${e.conclusion}</p><div class="ci">胜出 ${e.win} / 16 对 &nbsp; · &nbsp; 95% 配对区间 ${e.ci} 个百分点</div>`;
 $('bars').innerHTML=[0,1,2].map(i=>`<div class="group"><div class="series">${e.values.map((a,k)=>`<div class="col" style="--h:${a[i]*1.85}%;--i:${i*3+k}"><b>${a[i].toFixed(2)}%</b></div>`).join('')}</div><strong>第 ${i+1} 轮</strong></div>`).join('');
 document.querySelectorAll('#results .seg button').forEach((b,i)=>b.setAttribute('aria-pressed',i===mix));
}

$('scene').innerHTML=teaser()+abstract()+[1,2,3,4,5,6].map(step).join('')+comparison()+result();
allocate();chart();showVersion(0);
const sections=stops.map(([id])=>$(id));
let pending=0;
new ResizeObserver(()=>document.documentElement.style.setProperty('--cover-height', $('home').offsetHeight+'px')).observe($('home'));
function updatePosition(){
 $('prev').disabled=page===0;
 $('next').disabled=page===stops.length-1;
 $('position').textContent=pad(page+1)+' / '+stops.length;
}
function trackScroll(){
 clearTimeout(pending);
 pending=setTimeout(()=>{
  let nearest=0;
  for(let n=1;n<sections.length;n++){
   if(sections[n].getBoundingClientRect().top<=innerHeight*.46)nearest=n;
  }
  if(page!==nearest){page=nearest;updatePosition();if(playing)setAuto(true)}
 },125);
}
function jump(i,smooth=true){
 if(i<0||i>=stops.length)return;
 page=i;
 const el=sections[i];
 const top=i===0?0:el.getBoundingClientRect().top+scrollY-Math.max(0,(innerHeight-el.offsetHeight)/2);
 window.scrollTo({top,behavior:smooth&&!matchMedia('(prefers-reduced-motion: reduce)').matches?'smooth':'instant'});
 updatePosition();
 if(playing)setAuto(true);
}
function go(offset){
 const next=page+offset;
 if(!stops[next])return;
 history.replaceState(null,'','#'+stops[next][0]);
 jump(next);
}
function fromHash(){
 const i=stops.findIndex(([id])=>id===location.hash.slice(1));
 jump(Math.max(i,0),false);
}
$('prev').onclick=()=>go(-1);
$('next').onclick=()=>go(1);
window.addEventListener('scroll',trackScroll,{passive:true});
window.addEventListener('hashchange',fromHash);
window.addEventListener('load',fromHash,{once:true});
updatePosition();
function setAuto(run){
 cancelAnimationFrame(animation);
 playing=run;
 $('auto').innerHTML=playing?icon('pause')+' 暂停演示':icon('play')+' 自动演示';
 $('auto').setAttribute('aria-label',playing?'暂停演示':'自动演示');
 $('auto').title=playing?'暂停自动翻页':'从当前页自动翻页，全程 4 分钟';
 $('timer').style.transform='scaleX(0)';
 if(!playing)return;
 const duration=stops[page][1]*1000;
 let frame=-1;
 deadline=performance.now()+duration;
 function tick(){
   const elapsed=1-(deadline-performance.now())/duration;
   const id=stops[page][0];
   const count=id==='comparison'?4:id==='quota'||id==='results'?3:1;
   const next=Math.min(count-1,Math.floor(elapsed*count));
   if(next!==frame){
     frame=next;
     if(id==='comparison')showVersion(frame);
     if(id==='quota'){round=frame;allocate()}
     if(id==='results'){mix=frame===1?1:0;chart()}
   }
   $('timer').style.transform='scaleX('+Math.min(1,elapsed)+')';
   if(elapsed>=1){
     if(page===stops.length-1)setAuto(false);else go(1);
   }else animation=requestAnimationFrame(tick);
 }
 animation=requestAnimationFrame(tick);
}
function modal(title,html,zoom=false){
 setAuto(false);
 $('viewTitle').textContent=title;
 $('zoom').hidden=!zoom;
 $('viewBody').className='';
 $('viewBody').innerHTML=html;
 $('viewer').showModal();
 $('viewBody').scrollTop=0;
}

function gallery(i=0){
 const titles=['含字母 · 普通','数字 · 普通','数字 · 方格','含字母 · 方格'];
 modal('实测样页 · R3 反馈配额版',`<div class="gallery">
 ${paper(i)}<div><div class="choices">${titles.map((v,k)=>`<button data-example="${k}" aria-pressed="${k===i}">${v}</button>`).join('')}</div>
 <p>模型原始输出 · ${samples[i].regions.length} 个检测框</p><div class="rows" id="rows"></div>
 <small>置信度表示模型对转写的把握程度。重复框和错读按原始预测保留。</small></div></div>`);
 fillRows($('rows'),samples[i].regions,false);
}
setAuto(false);
$('zoom').onclick=()=>$('viewBody').classList.toggle('large');
$('close').onclick=()=>$('viewer').close();
$('viewer').onclick=e=>{if(e.target===$('viewer'))$('viewer').close()};
$('auto').onclick=()=>setAuto(!playing);
if(!document.fullscreenEnabled)$('fullscreen').hidden=true;
$('fullscreen').onclick=async()=>{
 try{
  if(document.fullscreenElement)await document.exitFullscreen();
  else await document.documentElement.requestFullscreen();
 }catch{ $('fullscreen').hidden=true; }
};
document.addEventListener('fullscreenchange',()=>{
 requestAnimationFrame(()=>jump(page,false));
 $('fullscreen').innerHTML=icon(document.fullscreenElement?'shrink':'expand');
 $('fullscreen').setAttribute('aria-label',document.fullscreenElement?'退出全屏':'全屏演示');
});
document.addEventListener('click',e=>{
 const b=e.target.closest('button,a');
 if(!b)return;
 const {shot,tab,example}=b.dataset;
 if(playing&&(tab!==undefined||b.dataset.version!==undefined))setAuto(false);
 if(shot)modal(shots[shot],`<img class="original" src="media/${shot}.png" alt="${shots[shot]}">`,true);
 if(tab!==undefined){
  if(b.closest('#quota')){round=+tab;allocate()}
  if(b.closest('#results')){mix=+tab;chart()}
 }
 if(b.id==='gallery'||example!==undefined)gallery(Number(example||0));
 if(b.dataset.version!==undefined)showVersion(+b.dataset.version);
 if(b.matches('a[href^="#"]')){
  const id=b.hash.slice(1);
  const i=stops.findIndex(s=>s[0]===id);
   if(i>=0){
    e.preventDefault();
    history.pushState(null,'','#'+id);
    jump(i);
    if(b.matches('.primary')&&!document.fullscreenElement&&document.fullscreenEnabled&&innerWidth>820)$('fullscreen').click();
   }
 }
 if(b.id==='details')modal('评估口径',`<article><h2>同一批测试页，两种题型权重</h2>
 <p>用 30 页、240 题冷启动。三种策略分别续训三轮，每轮每组新增 6 页。每轮用同一组 48 张独立测试页评估，数字题与含字母题各 24 页，报告 16 对种子的平均结果。</p>
 <p>只有位置匹配且算式转写正确才记为命中。整页 F1 综合精确率与召回率。配对区间来自对种子和页面的重采样。</p>
 <p>4 ∶ 1 视图按候选池比例重新加权。该实验比较选样策略，和发布环节的 30 页验证成绩分开计算。</p>
 <a href="${repo}results/独立确认_配对区间.csv" target="_blank" rel="noopener">查看原始统计表 ↗</a></article>`);
});
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.altKey||e.metaKey||$('viewer').open)return;
 if(e.key==='ArrowRight'||e.key==='PageDown'){e.preventDefault();go(1)}
 if(e.key==='ArrowLeft'||e.key==='PageUp'){e.preventDefault();go(-1)}
 if(e.key.toLowerCase()==='f'&&!$('fullscreen').hidden)$('fullscreen').click();
 if(e.key==='Home'){e.preventDefault();go(-page)}
 if(e.key==='End'){e.preventDefault();go(stops.length-1-page)}
 if(e.key==='Escape')setAuto(false);
});
