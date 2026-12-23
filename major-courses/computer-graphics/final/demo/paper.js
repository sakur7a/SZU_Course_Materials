const select = s => document.querySelector(s)
const studies = [
 ['detail-solid','detail-0','均值色','表面纹理','天人广场 · 石材纹理','固定几何与光照，只替换表面纹理。看池沿与铺地的接缝，以及石板表面明暗的细微变化。'],
 ['bronze-sky','bronze-probe','近似环境色','环境反射','浑天仪 · 金属反射','右图用环境立方体贴图采样周围景物。铜环的弧面映出天空和树木，高光沿着曲面延伸。'],
 ['library-sunset-unshaded','library-sunset','关闭阴影','开启阴影','图书馆北馆 · 夕照投影','观察门廊下的柱脚和铺装。阴影沿地面延伸，显示出立柱、屋檐与地面的距离。'],
 ['lake-no-mirror','lake-night','关闭镜像','开启镜像','文山湖 · 水面倒影','镜像相机绘制水面上方的景物。水波扰动反射方向，岸灯的金色光斑与远楼的银白倒影被分割成短线。']
]
function compare(box){
 const {before,after,left,right,name}=box.dataset
 const lazy=box.closest('.hero')?'eager':'lazy'
 box.innerHTML=`<img src="figures/${after}.webp" loading="${lazy}" alt="${name}，${right}">
 <img class="before" src="figures/${before}.webp" loading="${lazy}" alt="${name}，${left}">
 <span class="tag left">${left}</span><span class="tag right">${right}</span>
 <div class="rule" aria-hidden="true"><svg width="43" height="43" viewBox="0 0 42 42">
 <circle cx="21" cy="21" r="20" fill="#fffdf6"/>
 <path d="m16 14-7 7 7 7m10-14 7 7-7 7" fill="none" stroke="#29312c" stroke-width="2"/></svg></div>
 <input aria-label="${name}，左侧画面占比" type="range" value="50" min="0" max="100">`
 const slider=box.querySelector('input')
 function update(){
  const n=+slider.value
  box.style.setProperty('--pos',n+'%')
  box.querySelector('.left').hidden=n<28
  box.querySelector('.right').hidden=n>72
  slider.setAttribute('aria-valuetext',left+' '+n+'%，'+right+' '+(100-n)+'%')
 }
 slider.oninput=update
 slider.ondblclick=()=>{slider.value=50;update()}
 update()
}
const zoom=document.createElement('dialog')
zoom.setAttribute('aria-labelledby','zoom-title')
zoom.innerHTML='<form method="dialog"><span id="zoom-title"></span><button>关闭 ×</button></form>'
document.body.append(zoom)
zoom.onclick=e=>{if(e.target===zoom)zoom.close()}
for(const [i,[before,after,left,right,name,desc]] of studies.entries()){
 const fig=document.createElement('figure')
 fig.innerHTML=`<div class="split${i===3?' lake':''}"></div><figcaption><b>图 ${i+2}</b>${name}</figcaption><p>${desc}</p>`
 Object.assign(fig.firstChild.dataset,{before,after,left,right,name})
 const expand=document.createElement('button')
 expand.className='enlarge'
 expand.textContent='放大 ↗'
 expand.setAttribute('aria-label','放大'+name)
 expand.onclick=()=>{
  zoom.querySelector('.split')?.remove()
  const copy=fig.firstChild.cloneNode(false)
  zoom.querySelector('span').textContent=name
  zoom.append(copy)
  compare(copy)
  copy.querySelector('input').value=fig.querySelector('input').value
  copy.querySelector('input').dispatchEvent(new Event('input'))
  zoom.showModal()
  copy.querySelector('input').focus()
 }
 fig.querySelector('figcaption').append(expand)
 select('#pairs').append(fig)
}
document.querySelectorAll('.split').forEach(compare)

// 同一视角按十分钟间隔采集。先解码目标帧，慢网络下也不显示错位的时刻。
const gate=select('#gate'), slider=select('#time'), play=select('#play')
const frames=new Map()
let timer,token=0,playing=false
function load(i){
 if(!frames.has(i)){
  const img=new Image()
  img.src='figures/gate-'+i+'.webp'
  frames.set(i,img.decode().then(()=>img.src).catch(()=>{frames.delete(i);return null}))
 }
 return frames.get(i)
}
function stop(){
 clearTimeout(timer);playing=false;play.textContent='▶ 播放'
}
async function show(i){
 const id=++token
 const time=(17+Math.floor(i/6))+':'+(i%6)+'0'
 slider.value=i
 slider.setAttribute('aria-valuetext',time)
 const src=await load(i)
 if(id!==token)return
 if(!src){stop();select('output').textContent='加载失败，请重试';return}
 gate.src=src;select('output').textContent=time
 if(i<24)load(i+1)
 if(i>0)load(i-1)
 if(playing){
  if(i===24)stop()
  else timer=setTimeout(()=>show(i+1),310)
 }
}
slider.oninput=()=>{stop();show(+slider.value)}
play.onclick=()=>{
 if(playing){stop();return}
 playing=true;play.textContent='Ⅱ 暂停'
 show(+slider.value===24?0:+slider.value)
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
slider.setAttribute('aria-valuetext','18:40')
new IntersectionObserver(([entry],observer)=>{
 if(entry.isIntersecting){
  observer.disconnect()
  let i=0
  async function next(){while(i<=24)await load(i++)}
  next();next()
 }
},{rootMargin:'300px'}).observe(gate)

const film = select('#film video')
const chapters = [...document.querySelectorAll('.chapters button')]
for (const chapter of chapters) {
 chapter.addEventListener('click', () => {
  film.currentTime = Number(chapter.dataset.time)
  film.play().catch(() => film.focus())
 })
}
film.addEventListener('timeupdate', () => {
 const current = chapters.filter(button => Number(button.dataset.time) <= film.currentTime).pop()
 for (const button of chapters) button.setAttribute('aria-current', String(button === current))
})
