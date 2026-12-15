#version 330 core
in vec2 uv;
out vec4 fragmentColor;
uniform mat4 skyRay;
uniform vec3 lightDirection;
uniform vec3 horizonTint,zenithTint;
uniform vec2 skyMix;
uniform float lakeNight,timeSeconds,southNight;

float hash(vec2 p) {
    vec3 v=fract(p.xyx*vec3(.1031,.11369,.13787));
    v+=dot(v,v.yzx+19.19);
    return fract((v.x+v.y)*v.z);
}
float noise(vec2 p) {
    vec2 i=floor(p),f=fract(p);
    f=f*f*(3.0-2.0*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),
               mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);
}
float cloudField(vec2 p) {
    float value=0.,a=.51;
    for(int i=0;i<6;++i) {
        value+=a*noise(p);
        p=mat2(1.66,1.23,-1.23,1.66)*p+vec2(4.4,9.1);
        a*=.5;
    }
    return value;
}
// 西侧的低云接收城市散射光。所有天空采样沿世界射线进行，镜像和抬头看到同一片云。
vec3 wenshanSky(vec3 ray){
    vec2 front=vec2(-.8532,-.5216),right=vec2(.5216,-.8532);
    float ahead=max(.29,dot(ray.xz,front));
    float x=dot(ray.xz,right)/ahead;
    float top=clamp(ray.y/.454,0.,1.);
    float glow=smoothstep(-.68,.62,x);
    float blend=pow(1.-top,1.03);
    vec3 zen=mix(vec3(.174,.19,.259),vec3(.231,.279,.371),glow);
    vec3 base=mix(vec3(.393,.37,.382),vec3(.746,.707,.675),glow);
    vec3 haze=mix(zen,base,blend);
    haze+=vec3(.068,.072,.072)*(1.-smoothstep(-.42,-.167,x))*(1.-.98*smoothstep(.28,.44,ray.y));
    haze+=vec3(.0,.006,.038)*smoothstep(.16,.44,ray.y)*(1.-smoothstep(.07,.36,x));
    haze+=vec3(.093,.094,.107)*smoothstep(.08,.34,x)*(1.-smoothstep(.255,.426,ray.y));
    // 不同高度的云层有不同尺度与漂移速度，近地平线逐渐叠入薄雾。
    vec2 pos=vec2(dot(ray.xz,right),dot(ray.xz,front))/(max(.025,ray.y)+.27);
    vec2 drift=vec2(timeSeconds*.0023,timeSeconds*.00057);
    vec2 p=pos*2.8+vec2(6.55,11.72)+drift;
    float fog=cloudField(p*.64);
    float wisps=cloudField(p*vec2(3.51,4.7)+vec2(1.57,3.51)+drift);
    float detail=cloudField(p*vec2(7.2,9.5)+vec2(63.,15.));
    float veil=smoothstep(.34,.74,.65*fog+.28*wisps+.07*detail);
    float gain=pow(smoothstep(-.57,.59,x),2.);
    float arc=(.5-ray.y)+.33*x;
    float feather=smoothstep(.31,.84,.47*fog+.36*wisps+.17*detail+.08);
    haze-=vec3(.041,.041,.033)*top*glow;
    haze+=vec3(1.,.974,.945)*(.096*veil+.044*feather)*(.26+.48*gain)
          *(1.-smoothstep(.47,.74,arc));
    vec2 strata=vec2(dot(ray.xz,right),ray.y);
    vec2 streaks=vec2(strata.x*9.4, (strata.y-.23*strata.x)*24.);
    float shape=cloudField(streaks+vec2(2.53,11.3)+drift*2.2);
    float cores=cloudField(streaks*2.45+vec2(39.,9.)+drift*3.3);
    float mist=smoothstep(.452,.70,.49*shape+.25*cores+.26*wisps);
    float bands=smoothstep(.06,.46,strata.x)*smoothstep(.19,.42,ray.y);
    haze+=vec3(.94,.91,.81)*bands*(.26*mist-.033);
    float islands=cloudField(streaks*vec2(1.65,.84)+vec2(72.66,17.8)+.5*drift);
    haze+=vec3(.135,.134,.126)*smoothstep(.055,.312,x)*smoothstep(.24,.34,ray.y)*
          smoothstep(.55,.701,islands*.72+cores*.28);
    haze+=vec3(.065,.057,.041)*smoothstep(.10,.26,ray.y)*(fog-.41);
    haze+=vec3(.091,.083,.064)*(fog-.52);
    haze+=vec3(.165,.135,.101)*exp(-7.8*abs(ray.y))*smoothstep(-.24,.32,x);
    return haze+vec3(.016,.013,.006)*(detail-.48);
}
void main() {
    // 以世界空间方向投向高空云层。低头俯视校园时，模型外的背景不再出现倒置的白云。
    vec3 ray=normalize((skyRay*vec4(uv*2.-1.,1,1)).xyz);
    float h=max(ray.y,0.);
    float sun=max(0.,dot(ray,lightDirection));
    vec3 sky=mix(horizonTint,zenithTint,1.-exp(-3.35*h));
    float night=skyMix.y;
    float evening=skyMix.x;
    float band=pow(1.-h,5.);
    sky+=evening*vec3(.17,.05,.016)*pow(sun,6.)*band;
    if(night>0.){
        vec2 dome=ray.xz/(1.+h)*540.;
        float stars=smoothstep(.9975,1.,hash(floor(dome)))*(1.-smoothstep(.02,.28,length(fract(dome)-.5)));
        sky+=night*vec3(.6,.72,.86)*stars*smoothstep(.13,.6,h);
    }
    sky+=(night*vec3(.033,.055,.095)+evening*vec3(.29,.15,.046)+
          (1.-night-evening)*vec3(.25,.20,.15))*pow(sun,8.);
    if(h>.012) {
        vec2 p=ray.xz/(h+.065)*.92+vec2(.3,7.8);
        float f=cloudField(p);
        float shade=cloudField(p+lightDirection.xz*.14);
        float cloud=smoothstep(.485,.67,f)*smoothstep(.012,.19,h);
        vec3 white=mix(vec3(.68,.76,.84),vec3(1.,.99,.95),smoothstep(-.16,.13,f-shade+.05));
        vec3 orange=mix(vec3(.94,.59,.49),vec3(1.15,.86,.63),smoothstep(-.16,.14,f-shade));
        white*=(1.-night-evening)+orange*evening+vec3(.20,.29,.45)*night;
        sky=mix(sky,white,mix(.90,.37,night)*cloud);
    }
    sky+=mix(vec3(1.,.88,.68),vec3(.79,.86,1.),night)*(mix(.50,.14,night)*pow(sun,260.)+smoothstep(.99991,.99997,sun));
    if(lakeNight>.001)sky=mix(sky,wenshanSky(ray),lakeNight);
    // 白石路一侧低空反射楼群和沿路光线，背向教学楼时天空更暗。
    if(southNight>0.){
        float urban=smoothstep(-.49,.97,ray.x-.27*ray.z);
        vec3 low=mix(vec3(.204,.195,.225),vec3(.425,.414,.497),urban);
        float fog=1.-smoothstep(.054,mix(.617,.804,urban),h);
        vec3 dome=mix(vec3(.026,.024,.049),low,fog);
        dome+=vec3(.016,.011,.013)*urban*exp(-7.7*abs(ray.z+.26));
        float haze=cloudField((ray.xz+timeSeconds*.00019)/(h+.66)*2.13);
        dome+=.045*(haze-.50)*vec3(.96,.89,1.0);
        sky=mix(sky,dome,southNight);
    }
    fragmentColor=vec4(sky,1.);
}
