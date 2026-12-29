'use strict';
const $ = id => document.getElementById(id);
const pages = Array.from(document.querySelectorAll('main section'));
const repo = 'https://github.com/sakur7a/SZU_Course_Materials/blob/main/major-courses/ai-practicum/lab/final/';
const pad = n => String(n).padStart(2,'0');
const shots = {
  recognition:'第 05 框的识别与修订', return:'回流队列中的任务 #75',
  studio:'Label Studio 审校记录', training:'导出已审校数据', published:'验证与发布记录'
};
let page = 0, timer = 0, refresh = 0, version = 0, distribution = 0;
function paper(i=0,compare=false) {
  const s=compare?{...versions[i],width:768,height:768}:samples[i];
  const file=compare?'numbers.png':i===0?'worksheet.jpg':s.file.slice(0,2)+'.jpg';
  return `<div class="page"><img src="media/${file}" alt="手写作业原图及实际检测框">
    ${s.regions.map((r,j)=>{
      const [x,y,a,b]=r.xyxy;
      const issue=compare?secondQuestion(r):i===0&&j===4;
      const duplicate=j>0 && Math.abs(s.regions[j-1].xyxy[0]-x)<25 && Math.abs(s.regions[j-1].xyxy[1]-y)<25;
      return `<span class="box ${issue?'issue':''}" style="left:${x/s.width*100}%;top:${y/s.height*100}%;width:${(a-x)/s.width*100}%;height:${(b-y)/s.height*100}%"><b style="${duplicate?'left:auto;right:0':''}">${pad(j+1)}</b></span>`;
    }).join('')}</div>`;
}
function secondQuestion(r) {
  return r.xyxy[0]<350 && r.xyxy[1]>240 && r.xyxy[1]<350;
}
function options(id, names, render, initial=0) {
  const parent=$(id);
  const buttons=names.map((name,i)=>{
    const button=document.createElement('button');
    button.textContent=name;
    button.onclick=()=>{stop();select(i)};
    parent.append(button);
    return button;
  });
  function select(i){
    buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
    render(i);
  }
  select(initial);
  return select;
}
$('sheet').innerHTML=paper();
const methods=['同池随机','固定均分','反馈配额'];
const rounds=['第一轮','第二轮','第三轮'];
const modelNames=['冷启动','直接挑错','反馈配额','最终发布'];
// Seed 610001. Number of letter pages in each six-page batch.
const counts=[[1,2,1],[3,3,3],[4,3,4]];
const setRound=options('rounds',rounds,i=>{
  $('allocation').innerHTML=methods.map((method,k)=>{
    const n=counts[k][i];
    const dots=Array.from({length:6},(_,j)=>j<n?'<span class="letter">●</span>':'<span>○</span>').join('');
    return `<div class="allot"><span>${method}</span><span class="symbols" aria-hidden="true">${dots}</span><small>含字母 ${n} 页</small></div>`;
  }).join('');
  $('quotaNote').textContent=`以种子 610001 为例，${rounds[i]}反馈配额抽到 ${counts[2][i]} 页含字母题，随机抽到 ${counts[0][i]} 页。`;
});
const setVersion=options('versions',modelNames,i=>{
  version=i;
  const matches=versions[i].regions.filter(secondQuestion);
  const output=$('reading');
  output.replaceChildren();
  const label=document.createElement('small');
  label.textContent=matches.length+' 个检测框';
  output.append(label);
  matches.forEach(r=>{
    const row=document.createElement('div');
    row.textContent=r.text;
    output.append(row);
  });
});
// Independent test. Full precision means, displayed to two decimals.
const experiments=[
 {values:[[31.33077,34.53723,36.73512],[34.5704,39.14663,42.4546],[36.29502,39.77595,41.95799]],
  win:14,ci:'+2.46 至 +8.18',conclusion:'两类题各半时，反馈配额末轮比随机高 5.22 个百分点，略低于固定均分。按原来的 4 ∶ 1 比例加权，优势消失。'},
 {values:[[42.79994,45.41453,46.70412],[42.60324,45.99026,48.00593],[42.83581,45.21926,46.6671]],
  win:7,ci:'−2.69 至 +2.59',conclusion:'按候选池中数字题与含字母题的比例加权，反馈配额比随机低 0.04 个百分点，两者几乎持平。'}
];
const setWeights=options('weights',['两类各半','数字题与含字母题 4 ∶ 1'],i=>{
  distribution=i;
  const e=experiments[i];
  $('scores').innerHTML=`<table aria-label="独立测试集整页 F1"><thead><tr><th>整页 F1</th>${rounds.map(r=>'<th>'+r+'</th>').join('')}</tr></thead>
    <tbody>${e.values.map((v,k)=>`<tr><th scope="row">${methods[k]}</th>${v.map(score=>'<td>'+score.toFixed(2)+'%</td>').join('')}</tr>`).join('')}</tbody></table>`;
  $('finding').textContent=e.conclusion;
});
function modal(title,html,zoom=false){
  stop();
  $('viewTitle').textContent=title;
  $('zoom').hidden=!zoom;
  $('zoom').textContent='放大';
  $('viewBody').className='';
  $('viewBody').innerHTML=html;
  $('viewer').showModal();
  $('viewBody').scrollTo(0,0);
}
function gallery(compare){
  const names=compare?modelNames:['含字母 · 普通','数字 · 普通','数字 · 方格','含字母 · 方格'];
  modal(compare?'同页预测记录':'R3 反馈配额版 · 预测记录',`<div class="gallery">
    <div id="sample"></div><div><div id="choices" class="options"></div>
    <p id="summary"></p><div class="rows" id="rows"></div>
    <small>按原始预测保留重复框、漏检和错读。检测框数不等于答对题数。</small>
    </div></div>`);
  options('choices',names,i=>{
    const data=compare?versions[i]:samples[i];
    $('sample').innerHTML=paper(i,compare);
    $('summary').textContent=(data.version||'模型输出')+' · '+data.regions.length+' 个检测框';
    $('rows').replaceChildren();
    data.regions.forEach((r,j)=>{
      const row=document.createElement('div');
      if(compare?secondQuestion(r):i===0&&j===4)row.className='highlight';
      row.innerHTML=`<span>${pad(j+1)}</span><code></code><span>${(100*r.ocr_score).toFixed(1)}%</span>`;
      row.querySelector('code').textContent=r.text;
      $('rows').append(row);
    });
  },compare?version:0);
}
$('gallery').onclick=()=>gallery(false);
$('allVersions').onclick=()=>gallery(true);
document.querySelectorAll('[data-shot]').forEach(b=>{
  const key=b.dataset.shot;
  b.onclick=()=>modal(shots[key],`<img class="original" src="media/${key}.png" alt="${shots[key]}">`,true);
});
$('details').onclick=()=>{
  const e=experiments[distribution];
  modal('实验数据',`<article><p>训练从 30 页、240 题起步。每种策略独立续训三轮，使用相同的候选池和标注预算。测试集包含数字题和含字母题各 24 页。4 ∶ 1 视图对同一批页面重新加权。</p>
  <p>位置匹配且转写正确才算命中。整页 F1 综合精确率和召回率。${distribution?'按 4 ∶ 1 加权':'两类各半'}时，末轮反馈配额在 16 对种子中胜出 ${e.win} 对，差值的 95% 配对区间为 ${e.ci} 个百分点。</p>
  <p>单独的工程验收使用 30 页验证集。检测 mAP 和文字准确率都不能下降，整页 F1 必须提高，P95 耗时不能超过基线的 1.2 倍。</p>
  <p>样页由 HME100K 的公开手写图像合成。回流任务、审校回放与训练验收来自不同批次。</p>
  <p class="guideLinks"><a href="${repo}results/独立确认_版本链.csv" target="_blank" rel="noopener">选样记录</a><a href="${repo}results/独立确认_配对区间.csv" target="_blank" rel="noopener">配对结果</a><a href="media/validation.csv" download>验证数据</a></p></article>`);
};
$('zoom').onclick=()=>{
  const enlarged=$('viewBody').classList.toggle('large');
  $('zoom').textContent=enlarged?'还原':'放大';
};
$('close').onclick=()=>$('viewer').close();
$('viewer').onclick=e=>{if(e.target===$('viewer'))$('viewer').close()};
function guide(){
  modal('演示说明',`<article><p>用 ← 和 → 切换章节，按 F 切换全屏。点击图片查看原始截图。按 ? 可随时打开本页。</p>
  <p>按 A 从当前章节自动播放，再按 A 或 Esc 停止。全程约 4 分钟，使用实测记录，无需连接模型。</p>
  <p class="guideLinks"><button id="play">从头自动播放</button><button id="full">切换全屏</button></p></article>`);
  $('play').onclick=()=>{$('viewer').close();go(0);play()};
  $('full').onclick=()=>{$('viewer').close();fullscreen()};
  $('full').hidden=!document.fullscreenEnabled;
}
$('guide').onclick=guide;
function focusPage(){
  const el=pages[page];
  const margin=page===0?0:Math.max(0,(innerHeight-el.offsetHeight)/2);
  window.scrollTo(0,el.getBoundingClientRect().top+scrollY-margin);
}
function go(i,changeHash=true){
  if(i<0||i>=pages.length)return;
  page=i;
  if(changeHash)history.replaceState(null,'','#'+pages[i].id);
  focusPage();
}
document.querySelectorAll('a[href^="#"]:not(#start)').forEach(link=>{
  link.onclick=e=>{
    const i=pages.findIndex(p=>p.id===link.hash.slice(1));
    if(i>=0){e.preventDefault();stop();go(i)}
  };
});
function fromHash(){
  const i=pages.findIndex(p=>p.id===location.hash.slice(1));
  if(i>=0){stop();go(i,false)}
}
window.addEventListener('load',fromHash);
window.addEventListener('hashchange',fromHash);
window.addEventListener('scroll',()=>{
  clearTimeout(refresh);
  refresh=setTimeout(()=>{
    if(scrollY<2){if(page!==0){page=0;stop()}return}
    const i=pages.findLastIndex(p=>p.getBoundingClientRect().top<=innerHeight*.5);
    if(i>=0&&i!==page){page=i;stop()}
  },90);
},{passive:true});
async function fullscreen(){
  if(!document.fullscreenEnabled)return;
  try{
    if(document.fullscreenElement)await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  }catch{ /* Keep normal scrolling available in embedded browsers. */ }
}
document.addEventListener('fullscreenchange',()=>requestAnimationFrame(focusPage));
$('start').onclick=e=>{
  e.preventDefault();stop();go(1);
  if(!document.fullscreenElement&&innerWidth>820)fullscreen();
};
function stop(){
  cancelAnimationFrame(timer);
  timer=0;
  if(document.body.classList.contains('playing')){
    document.body.classList.remove('playing');
    focusPage();
  }
  document.title='整页手写作业识别与数据闭环';
}
function play(){
  cancelAnimationFrame(timer);
  document.body.classList.add('playing');
  focusPage();
  document.title='▶ 整页手写作业识别与数据闭环';
  const el=pages[page];
  const start=performance.now(), duration=Number(el.dataset.seconds)*1000;
  let frame=-1;
  function tick(now){
    const elapsed=Math.max(0,(now-start)/duration);
    const count=el.id==='comparison'?4:3;
    const next=Math.min(count-1,Math.floor(elapsed*count));
    if(next!==frame){
      frame=next;
      if(el.id==='comparison')setVersion(frame);
      if(el.id==='quota')setRound(frame);
      if(el.id==='results')setWeights(frame===1?1:0);
    }
    if(elapsed>=1){
      if(page===pages.length-1)stop();
      else {go(page+1);play()}
    }else timer=requestAnimationFrame(tick);
  }
  timer=requestAnimationFrame(tick);
}
document.addEventListener('keydown',e=>{
  if(e.altKey||e.metaKey||e.ctrlKey||$('viewer').open)return;
  const k=e.key.toLowerCase();
  if(k==='a'){timer?stop():play();return}
  if(k==='f'){fullscreen();return}
  if(k==='?'){guide();return}
  if(k==='escape'){stop();return}
  const target={arrowright:page+1,pagedown:page+1,arrowleft:page-1,pageup:page-1,home:0,end:pages.length-1}[k];
  if(Number.isInteger(target)){e.preventDefault();stop();go(target)}
});
