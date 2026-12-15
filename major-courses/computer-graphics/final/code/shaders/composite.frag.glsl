#version 330 core
in vec2 uv;
out vec4 fragmentColor;
uniform sampler2D sceneColor,sceneDepth,indirectLight;
uniform vec2 depthParams;
uniform vec2 skyMix;
uniform int useContact;
uniform float lakeNight,southNight;
float eyeDepth(vec2 p){
    return depthParams.x/(textureLod(sceneDepth,p,0.).r*2.-1.+depthParams.y);
}
void main(){
    vec3 scene=textureLod(sceneColor,uv,0.).rgb;
    float z=eyeDepth(uv);
    // 深度相近的样点才可互相滤波，避免前景轮廓给天空压出黑边。
    if(useContact==1 && z<275.){
        vec2 delta=1./vec2(textureSize(indirectLight,0));
        float occ=0.,sum=0.;
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            vec2 p=uv+vec2(i,j)*delta;
            float diff=abs(eyeDepth(p)-z);
            float weight=(1.-smoothstep(.02+.001*z,.11+.018*z,diff))/(1.+float(i*i+j*j));
            occ+=textureLod(indirectLight,p,0.).r*weight;
            sum+=weight;
        }
        scene*=1.-.84*occ/max(sum,.001);
    }
    // 低频高亮只在窗灯、喷泉、金属亮边和太阳周围轻微扩散。
    vec3 a=textureLod(indirectLight,uv,1.4).gba;
    vec3 b=textureLod(indirectLight,uv,3.1).gba;
    vec3 c=textureLod(indirectLight,uv,4.7).gba;
    float bloom=.043*(1.-skyMix.x-skyMix.y)+.133*skyMix.x+.51*skyMix.y;
    scene+=(.46*a+.37*b+.28*c)*bloom*(1.-scene);
    if(lakeNight>.0){
        // 微弱镜头辉光与暗部颗粒。仅在湖畔夜间生效，不影响导览文字和日间场景。
        vec3 halo=textureLod(indirectLight,uv,.30).gba;
        vec3 light=halo*.65+a*.43+b*.19+c*.09;
        vec2 texel=.82/vec2(textureSize(sceneColor,0));
        vec3 lens=.25*(textureLod(sceneColor,uv+vec2(texel.x,0.),0.).rgb
                    +textureLod(sceneColor,uv-vec2(texel.x,0.),0.).rgb
                    +textureLod(sceneColor,uv+vec2(0.,texel.y),0.).rgb
                    +textureLod(sceneColor,uv-vec2(0.,texel.y),0.).rgb);
        vec3 response=mix(scene,lens,.39)+light*(1.-scene)*vec3(.78,.781,.55);
        response*=vec3(1.017,.992,.958);
        float noise=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5;
        response+=noise*(.012+.026*smoothstep(.037,.24,scene.g));
        scene=mix(scene,response,lakeNight);
    }
    // 薄灯带在夜景下产生近处高光晕和更宽的一层空气散射，UI 后绘制不受影响。
    if(southNight>.001){
        vec3 core=textureLod(indirectLight,uv,.67).gba;
        vec3 spill=textureLod(indirectLight,uv,5.8).gba;
        vec3 glow=core*.39+a*.49+b*.48+c*.29+spill*.113;
        vec2 pixel=.724/vec2(textureSize(sceneColor,0));
        vec3 lens=.25*(textureLod(sceneColor,uv+vec2(pixel.x,0.),0.).rgb
                    +textureLod(sceneColor,uv-vec2(pixel.x,0.),0.).rgb
                    +textureLod(sceneColor,uv+vec2(0.,pixel.y),0.).rgb
                    +textureLod(sceneColor,uv-vec2(0.,pixel.y),0.).rgb);
        scene=mix(scene,lens,.29*southNight);
        float noise=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5;
        scene+=southNight*(glow*vec3(.92,.854,.692)*(1.-scene)+noise*.019);
    }
    fragmentColor=vec4(max(scene,vec3(0)),1.);
}
