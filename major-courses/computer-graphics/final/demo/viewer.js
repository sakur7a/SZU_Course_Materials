// Six square OpenGL captures form a view sphere. Image rows run from top to bottom.
const $=s=>document.querySelector(s),canvas=$("canvas"),gl=canvas.getContext("webgl",{alpha:false,antialias:false})
const sites=[
 [129,"天人广场",3,53,0,73.07],
 [135,"文山湖",4,49,1,-148.56],
 [136,"南区校道",7,68,1,-13.37],
 [137,"致理楼",4,26,1,6.49],
 [138,"致远门",6,53,1,-164.3]]
const rad=Math.PI/180,clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
let scene=0,night=0,yaw=0,pitch=3,fov=53,request=0,program,ready=false
function setup(){
 program=gl.createProgram()
 for(const [type,code] of [[gl.VERTEX_SHADER,`
 attribute vec2 xy;varying vec2 screen;
 void main(){gl_Position=vec4(xy,0.,1.);screen=xy;}`],[gl.FRAGMENT_SHADER,`
 precision highp float;
 varying vec2 screen;
 uniform float az,alt,zoom,aspect;
 uniform sampler2D front,east,back,west,topFace,bottomFace;
 void main(){
   vec2 s=screen*vec2(aspect,1.)*zoom;
   float a=cos(alt)-s.y*sin(alt);
   vec3 r=vec3(s.x*cos(az)+a*sin(az),sin(alt)+s.y*cos(alt),a*cos(az)-s.x*sin(az));
   vec3 m=abs(r);
   if(m.y>=max(m.x,m.z)){
     vec2 t=vec2(r.x,sign(r.y)*r.z)*.5/m.y+.5;
     gl_FragColor=r.y>0.?texture2D(topFace,t):texture2D(bottomFace,t);
   }else if(m.x>m.z){
     vec2 t=vec2(-sign(r.x)*r.z,-r.y)*.5/m.x+.5;
     gl_FragColor=r.x>0.?texture2D(east,t):texture2D(west,t);
   }else{
     vec2 t=vec2(sign(r.z)*r.x,-r.y)*.5/m.z+.5;
     gl_FragColor=r.z>0.?texture2D(front,t):texture2D(back,t);
   }
 }`]]){
  const shader=gl.createShader(type);gl.shaderSource(shader,code);gl.compileShader(shader)
  if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader))
  gl.attachShader(program,shader)
 }
 gl.linkProgram(program)
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program))
 gl.useProgram(program)
 const pos=gl.getAttribLocation(program,"xy")
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
 gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW)
 gl.enableVertexAttribArray(pos);gl.vertexAttribPointer(pos,2,gl.FLOAT,false,0,0)
 ;["front","east","back","west","topFace","bottomFace"].forEach((name,i)=>{
  gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,gl.createTexture())
  for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR)
  gl.uniform1i(gl.getUniformLocation(program,name),i)
 })
}
function draw(){
 if(!ready)return
 const ratio=Math.min(devicePixelRatio,2),w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio)
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
 gl.viewport(0,0,w,h)
 for(const [k,v] of Object.entries({az:yaw*rad,alt:pitch*rad,zoom:Math.tan(fov*rad/2),aspect:w/h}))
  gl.uniform1f(gl.getUniformLocation(program,k),v)
 gl.drawArrays(gl.TRIANGLES,0,3)
 $('#reset svg').style.transform='rotate('+(-90-sites[scene][5]-yaw)+'deg)'
}
function reset(){yaw=0;pitch=sites[scene][2];fov=sites[scene][3];draw()}
const face=(i,n,f)=>'views/'+sites[i][0]+'-'+n+'-'+f+'.webp'
async function show(i,n,resetView=true){
 const token=++request
 scene=i;night=n;ready=false
 if(resetView)reset()
 $('h1').textContent=sites[i][1]
 $('#number').textContent='0'+(i+1)
 $('#day').textContent=i===0?'夕照':'日间'
 for(const [k,b] of [...document.querySelectorAll('nav button')].entries())b.setAttribute('aria-pressed',k===i)
 $('#day').setAttribute('aria-pressed',!night);$('#night').setAttribute('aria-pressed',!!night)
 $('#still').src=face(scene,night,0)
 $('#tip').textContent='载入全景…'
 if(!program){canvas.hidden=true;$('#tools').hidden=true;$('#tools').style.display='none';$('#tip').textContent='静态浏览 · 启用 WebGL 可环视';return}
 try{
  const imgs=await Promise.all(Array.from({length:6},async(_,f)=>{
   const img=new Image();img.src=face(i,n,f);await img.decode();return img
  }))
  if(token!==request)return
  imgs.forEach((img,k)=>{
   gl.activeTexture(gl.TEXTURE0+k)
   gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img)
  })
  canvas.hidden=false;ready=true;draw()
  $('#tip').textContent=window===window.top?'360°　拖动环视 · 滚轮或双指缩放':'360°　左右拖动环视 · 点击加减缩放'
 }catch(e){
  if(token!==request)return
  canvas.hidden=true;$('#tip').textContent='当前为静态画面，点击地点重试'
 }
}
sites.forEach(([id,name,p,f,n],i)=>{
 const b=document.createElement('button')
 b.innerHTML='<img alt="" src="'+face(i,n,0)+'"><b>'+name+'</b>'
 b.onclick=()=>show(i,n);$('nav').append(b)
})
$('#day').onclick=()=>show(scene,0,false);$('#night').onclick=()=>show(scene,1,false)
$('#reset').onclick=reset
function scale(d){fov=clamp(fov*d,16,92);draw()}
$('#plus').onclick=()=>scale(.8);$('#minus').onclick=()=>scale(1.25)
const embedded=window!==window.top
if(embedded)canvas.style.touchAction='pan-y'
canvas.onwheel=e=>{if(embedded&&!e.ctrlKey)return;e.preventDefault();scale(Math.exp(e.deltaY*.001))}
const fingers=new Map()
function span(){const [a,b]=fingers.values();return Math.hypot(a.x-b.x,a.y-b.y)}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);fingers.set(e.pointerId,e)}
canvas.onlostpointercapture=e=>fingers.delete(e.pointerId)
canvas.onpointermove=e=>{
 const prev=fingers.get(e.pointerId);if(!prev)return
 const before=fingers.size===2?span():0
 fingers.set(e.pointerId,e)
 if(before)return scale(before/Math.max(1,span()))
 yaw-=(e.x-prev.x)*fov/canvas.clientHeight
 pitch=clamp(pitch+(e.y-prev.y)*fov/canvas.clientHeight,-84,84)
 draw()
}
canvas.onkeydown=e=>{
 if(!e.key.startsWith('Arrow'))return
 e.preventDefault()
 yaw+=e.key==='ArrowRight'?5:e.key==='ArrowLeft'?-5:0
 pitch=clamp(pitch+(e.key==='ArrowUp'?5:e.key==='ArrowDown'?-5:0),-84,84);draw()
}
if(!document.fullscreenEnabled)$('#full').style.display='none'
$('#full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()
$('#film').onclick=()=>{$('dialog').showModal();$('video').play().catch(()=>{})}
$('#close').onclick=()=>$('dialog').close()
$('dialog').onclose=()=>$('video').pause()
window.addEventListener('resize',draw)
canvas.onwebglcontextlost=e=>{e.preventDefault();ready=false;canvas.hidden=true}
canvas.onwebglcontextrestored=()=>{setup();show(scene,night,false)}
canvas.hidden=true
try{if(gl)setup()}catch(e){console.warn(e);program=null}
show(0,0)
