#version 330 core
in vec2 uv;
out vec4 fragmentColor;
uniform sampler2D sceneColor;
uniform sampler2D sceneDepth;
uniform vec2 viewScale,depthParams;
uniform vec2 skyMix;
uniform int useContact;
uniform float lakeNight,southNight;

// 按当前投影矩阵恢复观察空间点，距离单位为模型米。掠射深度边缘取变化较小的一侧。
// 半分辨率片元原本会落在两个深度像素之间。显式选择完整像素中心，
// 相邻深度和反投影坐标必须指向同一点，否则侧视平墙会出现成排的伪遮蔽。
vec3 pointAt(ivec2 px){
    ivec2 size=textureSize(sceneDepth,0);
    px=clamp(px,ivec2(0),size-1);
    float depth=texelFetch(sceneDepth,px,0).r;
    float z=depthParams.x/(depth*2.-1.+depthParams.y);
    vec2 st=(vec2(px)+.5)/vec2(size);
    return vec3((st*2.-1.)*viewScale,-1.)*z;
}
vec3 slope(vec3 p,ivec2 center,ivec2 offset){
    vec3 a=pointAt(center+offset)-p;
    vec3 b=p-pointAt(center-offset);
    if(dot(a,a)<1.e-12)return b;
    if(dot(b,b)<1.e-12)return a;
    return abs(a.z)<abs(b.z)?a:b;
}
float occlusion(){
    ivec2 center=min(ivec2(gl_FragCoord.xy)*2+ivec2(1),textureSize(sceneDepth,0)-1);
    vec3 p=pointAt(center);
    if(useContact==0 || p.z < -275.)return 0.;
    vec2 offset=1./vec2(textureSize(sceneDepth,0));
    vec3 normal=cross(slope(p,center,ivec2(1,0)),slope(p,center,ivec2(0,1)));
    if(dot(normal,normal)<1.e-20)return 0.;
    vec3 n=normalize(normal);
    float radius=clamp(.32-.014*p.z,.4,2.1);
    float pixelRadius=clamp(.5*radius/(-p.z*viewScale.y*offset.y),3.5,52.);
    float angle=6.2831853*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
    vec2 ray=vec2(cos(angle),sin(angle));
    float shade=0.;
    for(int i=0;i<16;i++){
        float f=(float(i)+.7)/16.;
        ivec2 at=center+ivec2(round(ray*(1.75+pixelRadius*f*f)));
        ray=mat2(-.73737,.67549,-.67549,-.73737)*ray;
        vec3 d=pointAt(at)-p;
        float dist=length(d);
        float weight=1.-smoothstep(.15*radius,radius,dist);
        shade+=weight*max(0.,dot(n,d)/max(.001,dist)-.15);
    }
    return clamp(shade*(2.05/16.),0.,.59)*(1.-smoothstep(125.,275.,-p.z));
}
void main(){
    vec3 scene=textureLod(sceneColor,uv,0.).rgb;
    float glow=smoothstep(mix(.77,.42,skyMix.y),mix(1.,.80,skyMix.y),max(max(scene.r,scene.g),scene.b));
    float lens=max(lakeNight,southNight*.79);
    if(lens>.001){
        // 高光同时取同一 2x2 区域内的峰值，避免很细的窗格被缩小滤波吞掉。
        vec2 dx=.48/vec2(textureSize(sceneColor,0));
        vec3 peak=max(max(textureLod(sceneColor,uv+dx,0.).rgb,textureLod(sceneColor,uv-dx,0.).rgb),
                      max(textureLod(sceneColor,uv+vec2(dx.x,-dx.y),0.).rgb,textureLod(sceneColor,uv-vec2(dx.x,-dx.y),0.).rgb));
        scene=mix(scene,peak,lens*.72);
        glow=mix(glow,smoothstep(.53,.93,max(max(peak.r,peak.g),peak.b)),lens);
    }
    if(textureLod(sceneDepth,uv,0.).r>.999998)glow*=.11;
    fragmentColor=vec4(occlusion(),scene*glow);
}
