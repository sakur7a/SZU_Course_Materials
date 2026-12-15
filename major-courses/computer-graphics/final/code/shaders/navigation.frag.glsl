#version 330 core
in vec2 uv;
in vec4 ink;
flat in vec3 bounds;
uniform sampler2D atlas;
out vec4 fragmentColor;
// 距离用界面逻辑像素，屏幕导数控制边缘过渡的实际宽度。
float edge(float d){
    float w=max(.55*fwidth(d),.28);
    return 1.-smoothstep(-w,w,d);
}
vec4 compassFace(){
    float r=bounds.y;
    vec2 p=uv*(r+12.), front=vec2(cos(bounds.x),sin(bounds.x));
    float dist=length(p), aperture=r-11.;
    vec2 world=ink.xy+(-p.y*front+p.x*vec2(-front.y,front.x))*ink.z/aperture;
    // 只对底图采样一次。超出校界用暗色网格填充，阻止纹理在边缘重复。
    vec4 land=texture(atlas,clamp(world,0.,1.));
    vec2 grid=abs(fract(world*34.-.5)-.5);
    float lines=1.-smoothstep(.0,.025,min(grid.x,grid.y));
    vec3 blank=vec3(.130,.205,.215)+lines*.058;
    vec3 mapColor=mix(blank,clamp((land.rgb-.48)*1.11+.46,0.,1.),land.a);
    // 夜景降低纸面亮度，保留岸线和道路之间的色差。
    if(bounds.z< -3.1)mapColor=mapColor*vec3(.65,.73,.78)+vec3(.016,.016,.045);
    float fraction=dist/aperture;
    mapColor*=1.-.14*smoothstep(.45,1.,fraction)-.30*smoothstep(.905,1.,fraction);
    // 相机视野始终朝上，人物指针能独立朝向侧面或身后。
    float cone=(1.-smoothstep(.40,.73,abs(p.x)/max(-p.y,.01)))*step(p.y,0.);
    mapColor=mix(mapColor,vec3(1.,.972,.692),cone*.46*(1.-smoothstep(.08,.84,fraction)));
    float bright=clamp(ink.w,0.,1.), pressed=step(1.5,ink.w);
    float light=.52-.45*dot(p/r,vec2(.53,.78));
    vec3 gold=mix(vec3(.62,.424,.211),vec3(1.,.921,.715),light+.23*bright);
    vec3 dark=mix(vec3(.088,.088,.128),vec3(.243,.209,.232),light);
    // 刻度跟随世界方向。将射线折叠进最近的 7.5 度扇区以免出现接缝。
    vec2 bearing=(-p.y*front+p.x*vec2(-front.y,front.x));
    float angle=atan(bearing.y,bearing.x+.0001);
    float k=round(angle*(24./3.14159265));
    float count=mod(abs(k),12.);
    float tick=abs(sin(angle-k*(3.14159265/24.)))*dist;
    float major=1.-step(.5,mod(count,3.));
    float cardinal=1.-step(.5,count);
    float tickInk=(1.-smoothstep(.07,.95+major*.15+cardinal*.68,tick))*
                  (1.-smoothstep(1.05+major*.94+cardinal*.96,1.95+major*.94+cardinal*.96,abs(dist-r+5.65)));
    vec3 rim=mix(dark,vec3(1.,.885,.644),tickInk*(.57+.38*major));
    rim=mix(rim,gold,edge(abs(dist-r+2.05)-.95));
    rim=mix(rim,gold*.90,edge(abs(dist-aperture-1.5)-.61));
    rim=mix(rim,vec3(1.,.89,.62),bright*.72*edge(abs(dist-r+.65)-.83));
    // 正前方的小三角在转动镜头时保持固定。
    float top=max(abs(p.x)*1.6+p.y+aperture-3.5,-p.y-aperture-3.2);
    vec3 face=mix(rim,mapColor,edge(dist-aperture));
    face=mix(face,vec3(1.,.925,.72),edge(top)*step(p.y,0.));
    float inside=edge(dist-r);
    float shade=(1.-smoothstep(r-2.,r+9.,length(p-vec2(.4,3.))))*.42;
    return vec4(mix(vec3(.04,.028,.06),face*(1.-.10*pressed),inside),max(inside,shade));
}

// 两片不等明度的指针和外沿。以凹口和长尖区分朝向。
float arrowShape(vec2 p){
    return max(abs(p.x)*.918-(p.y+13.8)*.399, (p.y-4.9)*.85-abs(p.x)*.55);
}
vec4 playerArrow(){
    float a=bounds.x;
    vec2 right=vec2(cos(a),sin(a)), down=vec2(-right.y,right.x);
    vec2 p=vec2(dot(uv,right),dot(uv,down))*22.;
    float d=arrowShape(p);
    float shadow=1.-smoothstep(1.,5.5,arrowShape(p-vec2(0,1.5)));
    vec3 col=mix(vec3(.065,.044,.073),vec3(.13,.115,.19),edge(d-2.6));
    col=mix(col,vec3(1.,.995,.935),edge(d-1.14));
    col=mix(col,mix(vec3(.22,.82,.996),vec3(.018,.386,.872),smoothstep(-.45,.45,p.x)),edge(d+1.12));
    return vec4(col,max(shadow*.48,edge(d-2.7)));
}
float roundMask(float r){
    vec2 q=abs(uv-.5)*bounds.xy-bounds.xy*.5+r;
    return edge(length(max(q,vec2(0)))+min(max(q.x,q.y),0.)-r);
}
vec4 photo(bool cover){
    float ratio=bounds.x/bounds.y;
    vec2 crop=vec2(min(1.,ratio/1.6),min(1.,1.6/ratio));
    vec2 tile=(uv-.5)*crop+.5;
    // 让封面建筑避开文字；每个小图预留纹理边缘，缩放后也不会混入相邻场景。
    if(cover)tile=vec2(uv.x*.92-.23,uv.y*.68+.10);
    vec2 xy=(clamp(tile,.021,.979)+vec2(mod(ink.x,7.),floor(ink.x/7.)))/vec2(7.,ink.z);
    vec3 c=texture(atlas,cover?clamp(tile,.0,1.):xy).rgb;
    if(cover){
        vec3 shade=mix(vec3(.184,.091,.173),vec3(.537,.117,.234),uv.y*.8+uv.x*.2);
        c=mix(shade,c*vec3(.98,.81,.73)+vec3(.115,.015,.066),smoothstep(.26,.91,uv.x)*.92);
        c*=1.-.20*smoothstep(.74,1.,uv.y);
    }
    return vec4(c*ink.w,roundMask(ink.y));
}
// 24 小时色带与真实时间轴一致，远山和窗灯仅作为控件的背景。
vec4 dayTrack(){
    float x=uv.x,y=uv.y;
    float h=24.*x;
    float day=smoothstep(4.4,7.6,h)*(1.-smoothstep(17.4,20.2,h));
    float gold=exp(-pow(abs(h-6.15)*.69,2.))+exp(-pow(abs(h-18.25)*.63,2.));
    vec3 c=mix(vec3(.076,.101,.233),vec3(.179,.515,.777),day);
    c=mix(c,vec3(.752,.458,.480),gold*.92);
    vec3 horizon=mix(vec3(.264,.298,.457),vec3(.797,.9,.918),day);
    horizon=mix(horizon,vec3(1.,.761,.441),gold);
    c=mix(c,horizon,smoothstep(.0,.89,y));
    vec2 px=uv*bounds.xy;
    vec2 cell=floor(px/6.);
    float rnd=fract(sin(dot(cell,vec2(55.47,19.83)))*384.51);
    float star=(1.-smoothstep(.22,.98,length(mod(px,6.)-vec2(1.4,2.4))));
    c+=vec3(.77,.80,.85)*(1.-day)*step(.83,rnd)*star;
    float ridge=.695+.041*cos(17.*x)+.038*sin(33.*x)+.025*sin(72.*x);
    c=mix(c,vec3(.235,.269,.336),.48*smoothstep(ridge-.012,ridge+.008,y));
    float roof=.865+.033*cos(x*30.);
    float n=floor(px.x/8.);
    float building=fract(sin(n*82.144)*1858.61);
    roof=min(roof,.830-.17*building+.05*sin(n*64.));
    if(mod(px.x,8.)<.9)roof+=.05;
    vec3 land=mix(vec3(.09,.097,.178),vec3(.217,.325,.371),day);
    if(fract(px.y/4.)>.54 && fract(px.x/4.)>.61 && rnd>.42)land+=vec3(.74,.48,.204)*(1.-day);
    c=mix(c,land,.84*smoothstep(roof-.01,roof+.012,y));
    // 太阳运行的参考弧和停驻时刻的发光指针。
    float arc=.65-.43*max(0.,sin((x-.25)*6.2831853));
    c=mix(c,vec3(1.,.98,.81),.47*(1.-smoothstep(.1,1.15,abs(y-arc)*bounds.y))*step(.48,fract(px.x/5.)));
    float pos=ink.x;
    float py=.65-.43*max(0.,sin((pos-.25)*6.2831853));
    vec2 m=(uv-vec2(pos,py))*bounds.xy;
    float glow=exp(-dot(m,m)*.004);
    float isDay=smoothstep(.205,.281,pos)*(1.-smoothstep(.728,.82,pos));
    vec3 starLight=mix(vec3(.72,.83,1.),vec3(1.,.7,.37),isDay);
    c+=starLight*(.24+.42*isDay)*glow;
    c=mix(c,vec3(1.,.96,.75),.93*edge(abs(m.x)-.85)*step(py+.09,y));
    float disc=edge(length(m)-6.1);
    float crescent=disc*(1.-edge(length(m-vec2(3.,-2.8))-5.45));
    c=mix(c,mix(vec3(.91,.96,1.),vec3(.99,.95,.78),isDay),mix(crescent,disc,isDay));
    return vec4(c,roundMask(9.));
}
vec4 mapPaper(){
    vec2 p=uv*bounds.xy;
    // 纸面底图压低反差。等高线纹理只作装饰，不参与地形与定位。
    vec2 q=p/235.;
    float k=sin(q.x*.79+1.57*q.y)+cos(q.y*1.32-q.x*.88)+.44*sin(q.x*3.6+sin(q.y*3.05));
    float contour=abs(fract(k*4.8+.5)-.5)/max(fwidth(k*4.8),.001);
    vec2 grid=abs(fract(p/44.+.5)-.5)*44.;
    float line=1.-smoothstep(.0,.86,min(grid.x,grid.y));
    float grain=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
    float inked=.025*line+.043*(1.-smoothstep(.08,1.1,contour));
    return vec4(ink.rgb-inked*vec3(1.,.68,.72)+.014*(grain-.5),1.);
}
void main(){
    if(bounds.z< -7.5){
        vec2 p=(uv-.5)*bounds.xy;
        float d=max(abs(p.x)*.94+abs(p.y)*.32-5.65,abs(p.y)-17.);
        vec3 red=mix(vec3(.83,.257,.348),vec3(.55,.100,.229),step(0.,p.x));
        vec3 gray=mix(vec3(.37,.356,.396),vec3(.67,.632,.623),step(0.,p.x));
        fragmentColor=vec4(mix(red,gray,step(0.,p.y)),edge(d));
    } else if(bounds.z< -6.5){
        fragmentColor=dayTrack();
    } else if(bounds.z< -4.5){
        fragmentColor=photo(bounds.z< -5.5);
    } else if(bounds.z< -3.5){
        fragmentColor=playerArrow();
    } else if(bounds.z< -2.5){
        fragmentColor=compassFace();
    } else if(bounds.z< -1.5){
        fragmentColor=mapPaper();
    } else if(bounds.z<0.){
        fragmentColor=texture(atlas,uv)*ink;
    } else if(bounds.z==0.){
        fragmentColor=ink;
    } else {
        fragmentColor=vec4(ink.rgb,ink.a*roundMask(bounds.z));
    }
}
