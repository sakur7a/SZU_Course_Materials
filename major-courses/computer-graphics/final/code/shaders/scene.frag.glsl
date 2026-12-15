#version 330 core
in vec3 worldPosition;
in vec3 worldNormal;
in vec2 uv;
in vec4 shadowPosition;
flat in float treeVariation;
flat in vec3 streetTint;
flat in vec2 panelData;
uniform float lakeNight,southNight;
uniform int lakeBackdrop,mirrorPass,shoreLightCount;
uniform vec4 shoreLights[40];
uniform sampler2D shoreLightMap;
const int LAKE_TOWER=49, LAKE_FIXTURE=50, LAKE_BULB=51, LAKE_LEAF=52, LAKE_WOOD=53, LAKE_GRASS=54;
out vec4 fragmentColor;

uniform sampler2D colorTexture;
uniform sampler2DShadow shadowMap;
uniform float shadowTexelMeters;
uniform sampler2DShadow wideShadow;
uniform mat4 wideSpace;
uniform sampler2DArray finishMaps;
uniform int finishTextures;
uniform samplerCube plazaEnvironment;
uniform int hasEnvironment;
uniform vec4 bankLamps[7];
uniform sampler2D lampGrid;
uniform sampler2DArrayShadow localDepth;
uniform int lampOcclusion;
uniform vec4 shadowLamps[4];
uniform mat4 lampSpace[4];
uniform vec2 skyMix;
uniform float lampPower;
uniform vec3 directTint,skyIrradiance,horizonTint,zenithTint,plazaCenter;
const int BRUSHED_BRONZE=24, POLISHED_GRANITE=25, CUT_STONE=26, CERAMIC_PANELS=27;
const int MINERAL_WALL=28, RED_BRICK=29, HARDWOOD=30, POOL_TILE=31;
const int FOUNTAIN_WATER=32, FOUNTAIN_JET=33, FOUNTAIN_DROP=34, LUMINAIRE=35;
const int ANODIZED_FRAME=36, PLAZA_PAVERS=37, BASIN_RIM=38, PANE_GLASS=39, WINDOW_TILE=40;
const int FACADE_GLASS = 19;
const int STREET_GLASS=41, STREET_BASE=42, STREET_LIGHT=43, STREET_SOIL=44;
const int SHOP_DISPLAY=45, SHOP_SIGN=46, ARCADE_INTERIOR=47, SOUTH_PAVER=48;
const int BARK_FINISH = 20;
const int PALM_BARK = 21;
const int INTERNAL_ASPHALT = 22;
const int LAMP_BANNER = 23;
uniform sampler2D groundDetail;
uniform sampler2D lakeReflection;
uniform sampler2D basinReflection;
uniform int basinAvailable;
uniform sampler2D shoreDistance;
uniform sampler2D curbDistance;
uniform sampler2D understory;
uniform vec3 baseColor;
uniform vec2 textureScale;
uniform vec3 lightDirection;
uniform vec3 eyePosition;
uniform float timeSeconds;
uniform int surfaceType;
uniform int shadowsEnabled;
uniform int alphaCutout;
uniform int reflectionAvailable;
uniform float reflectionHeight;
uniform vec2 inverseViewport;

// 对应 main.cpp 的 SurfaceFinish。
const int MAPPED_GROUND = 6;
const int LAWN_FINISH = 7;
const int LAKE_FINISH = 8;
const int ASPHALT_FINISH = 9;
const int WALKWAY_FINISH = 10;
const int SHORE_FINISH = 11;
const int CURB_FINISH = 12;
const int ROAD_PAINT_FINISH = 13;
const int GRASS_BLADE = 14;
const int POOL_FINISH = 15;
const int GATE_ROAD_FINISH = 16;
const int GATE_PAINT_FINISH = 17;
const int GATE_WALKWAY_FINISH = 18;
const float DETAIL_NEUTRAL = 128.0 / 255.0;
const vec2 SHORE_ORIGIN = vec2(640.0,570.0);
const vec2 SHORE_WORLD_SIZE = vec2(576.0,1024.0);

float curbDistanceMeters();

// 两层深度均按米换算偏移。远景缓存接替近景以外的投影，交界处平滑过渡。
float pcf(sampler2DShadow map,vec3 p,float footprint,float slope){
    if(p.z<0. || p.z>1.)return 0.;
    float bias=(.0035+footprint*(.14+1.12*slope))/2999.;
    vec2 dx=.62/vec2(textureSize(map,0));
    vec3 st=vec3(p.xy,p.z-bias);
    float lit=texture(map,st+vec3(dx,0))+texture(map,st-vec3(dx,0))
             +texture(map,st+vec3(dx.x,-dx.y,0))+texture(map,st+vec3(-dx.x,dx.y,0));
    return 1.-.25*lit;
}

float shadowAmount(vec3 n,vec3 light){
    if(shadowsEnabled==0)return 0.;
    vec3 p=shadowPosition.xyz/shadowPosition.w*.5+.5;
    float edge=max(abs(p.x-.5),abs(p.y-.5));
    float grazing=1.-abs(dot(n,light));
    float nearShade=0.,farShade=0.;
    if(edge<.50)nearShade=pcf(shadowMap,p,shadowTexelMeters,grazing);
    if(edge>.398){
        vec3 q=(wideSpace*vec4(worldPosition,1.)).xyz*.5+.5;
        farShade=pcf(wideShadow,q,2340./float(textureSize(wideShadow,0).x),grazing);
    }
    return mix(nearShade,farShade,smoothstep(.398,.498,edge));
}

// 低空远距离有散射，俯瞰时保留总图的可读性。湖面和建筑使用一致的衰减。
vec3 aerial(vec3 c,float distanceToEye,vec3 viewDir) {
    float d=max(0.,distanceToEye-32.);
    float density=mix(.00070,.000055,smoothstep(.12,.81,abs(viewDir.y)));
    return mix(c,horizonTint*.955,min(.73,1.-exp(-density*d))*(1.-.90*lakeNight));
}

vec3 groundFinish(vec3 texel, vec3 albedo, float distanceToEye, inout vec3 normal) {
    vec2 meters = worldPosition.xz;
    vec2 dx = dFdx(meters), dy = dFdy(meters);
    float green = texel.g - max(texel.r, texel.b);
    float grass = surfaceType == LAWN_FINISH ? 1.0 :
        smoothstep(.045,.095,green) * smoothstep(.005,.045,texel.r-texel.b);
    if (surfaceType == MAPPED_GROUND) {
        // 新广场已按实际三角面铺出步道，淡去旧底图中的白线，避免两版路网叠印。
        vec2 low=smoothstep(vec2(-148.,-32.),vec2(-134.,-27.),meters);
        vec2 high=1.-smoothstep(vec2(-54.,73.),vec2(-49.,78.),meters);
        float square=low.x*low.y*high.x*high.y;
        grass=mix(grass,1.,square);
        albedo=mix(albedo,vec3(.524,.633,.391),square);
        // 地图中的米白步道也需要近景颗粒，保留原有铺装边界与底色。
        float paving = smoothstep(.60,.73,texel.g)
            * smoothstep(.014,.053,texel.g-texel.b) * (1.0-smoothstep(.04,.08,green));
        if (paving > .001) {
            float grain = textureGrad(groundDetail,meters/.67,dx/.67,dy/.67).r - DETAIL_NEUTRAL;
            float wear = textureGrad(groundDetail,meters/4.9,dx/4.9,dy/4.9).b - DETAIL_NEUTRAL;
            // Reduce the broad baked tint on pale paths, then restore fine stone detail.
            vec3 pavement = mix(albedo,vec3(.78,.75,.66),.28);
            albedo = mix(albedo,pavement*(1.0+.34*grain+.11*wear),paving);
        }
    }
    if (grass < .001) return albedo;
    // 世界米制采样保留原来的草坪、铺装、水域分类，近看才显示叶片纹理。
    const mat2 rotation = mat2(.80,.60,-.60,.80);
    vec2 rotated = rotation*meters;
    vec2 rx = rotation*dx, ry = rotation*dy;
    // 草地边界两侧可能采用不同材质，使用分支前的梯度选择 mip 层。
    vec2 bladeUv = rotated/vec2(.72,.96);
    vec2 bladeDx = rx/vec2(.72,.96), bladeDy = ry/vec2(.72,.96);
    vec2 closeDetail = textureGrad(groundDetail,bladeUv,bladeDx,bladeDy).rg - DETAIL_NEUTRAL;
    const mat2 crossGrain = mat2(.36,-.93,.93,.36);
    vec2 crossUv = crossGrain*meters/vec2(1.31,.83) + vec2(.47,.12);
    vec2 crossDetail = textureGrad(groundDetail,crossUv,
        crossGrain*dx/vec2(1.31,.83),crossGrain*dy/vec2(1.31,.83)).rg - DETAIL_NEUTRAL;
    float tufts = textureGrad(groundDetail,rotated/2.9+vec2(.31,.73),rx/2.9,ry/2.9).g - DETAIL_NEUTRAL;
    float patches = textureGrad(groundDetail,rotated/10.4+vec2(.37,.71),rx/10.4,ry/10.4).b - DETAIL_NEUTRAL;
    float broad = textureGrad(groundDetail,meters/39.0+vec2(.61,.15),dx/39.0,dy/39.0).b - DETAIL_NEUTRAL;
    float footprint = max(length(dx),length(dy));
    float fade = (1.0-smoothstep(8.0,35.0,distanceToEye))
        * (1.0-smoothstep(.014,.078,footprint));
    float growth = .43*patches + .62*broad + .46*tufts;
    float cover = smoothstep(-.21,.21,growth);
    vec2 leaf = mix(closeDetail,crossDetail,smoothstep(-.20,.20,tufts));
    float blades = dot(leaf,vec2(.49,.26))*fade;
    // 用相邻位置的草叶明暗差还原纹理坡向，避免用亮度直接倾斜法线。
    vec2 bladeSlope = vec2(
        textureGrad(groundDetail,bladeUv+vec2(.018,0),bladeDx,bladeDy).r,
        textureGrad(groundDetail,bladeUv+vec2(0,.014),bladeDx,bladeDy).r)
        - (closeDetail.r+DETAIL_NEUTRAL);
    vec2 slopeXZ = transpose(rotation)*bladeSlope;
    vec3 grassNormal = normalize(normal - vec3(slopeXZ.x,0,slopeXZ.y)*(.68*fade*mix(.48,1.0,cover)));
    normal = normalize(mix(normal,grassNormal,grass));
    // Use the map to identify the lawn and retain a little of its color.
    // Grass004 supplies the small-scale contrast on both kinds of lawn.
    vec3 grassTone = surfaceType == LAWN_FINISH
        ? mix(vec3(.401,.457,.270)*baseColor,albedo,.26)
        : mix(vec3(.391,.467,.283),albedo,.30);
    vec3 damp = grassTone*vec3(.90,.96,.94);
    vec3 sunlit = grassTone*vec3(1.045,1.025,.94);
    float distantCover = mix(cover,.55,.5*smoothstep(16.0,84.0,distanceToEye));
    grassTone = mix(damp,sunlit,distantCover);
    grassTone *= 1.0 + blades*mix(.66,1.0,cover) + (.19+.08*fade)*tufts;
    // Blend the footing into the road shoulder in irregular, sparse patches.
    // Openings in the curb mesh also open the mask at the entrances.
    float verge = (1.0-smoothstep(.27,1.53,curbDistanceMeters()))
        * smoothstep(-.09,.23,-tufts+.5*patches);
    float slope = 1.0-smoothstep(.55,.91,normalize(worldNormal).y);
    float sparseCover = (1.0-smoothstep(.16,.48,cover)) * smoothstep(.04,.21,-tufts);
    float exposedSoil = max(.32*verge,.18*sparseCover+slope*(1.0-cover)*.23);
    vec3 soil = vec3(.365,.328,.236)*(.93+.26*tufts+.17*blades);
    grassTone = mix(grassTone,soil,exposedSoil);
    vec2 grove=textureGrad(understory,meters/2048.+.5,dx/2048.,dy/2048.).rg;
    float litter=smoothstep(.12,.78,grove.g+.29*tufts);
    grassTone=mix(grassTone,soil*vec3(.86,.82,.73),litter*.51);
    grassTone*=1.-.26*grove.r-.10*grove.g;
    return mix(albedo,grassTone,grass);
}

float filteredWave(float phase) {
    // 在远景/掠射视角压低超出像素分辨率的短波，防止水面闪烁。
    return cos(phase) * (1.0-smoothstep(.75,2.6,fwidth(phase)));
}

vec3 reliefNormal(vec3 n, float height) {
    // Reconstruct a world-space height gradient from the projected surface.
    vec3 dx = dFdx(worldPosition), dy = dFdy(worldPosition);
    vec3 sx = cross(dy,n), sy = cross(n,dx);
    float determinant = dot(dx,sx);
    vec3 bump = (sx*dFdx(height)+sy*dFdy(height)) * sign(determinant);
    return normalize(n - bump/max(abs(determinant),1e-7));
}

float stoneJoint(float position, float width) {
    float footprint = max(fwidth(position),.001);
    float distanceToJoint = abs(fract(position+.5)-.5);
    return (1.0-smoothstep(width,width+footprint,distanceToJoint))
        * (1.0-smoothstep(.055,.28,footprint));
}

vec2 shoreCoordinates(vec2 meters) {
    return (meters+SHORE_ORIGIN)/SHORE_WORLD_SIZE;
}

float signedShoreMeters(vec2 uv) {
    // Green uses the signed near-shore range from campus_shore_finish.py.
    return 4.0*(textureLod(shoreDistance,uv,0.0).g-.5);
}

float shoreDistanceMeters(vec2 uv, float edge) {
    return mix(abs(edge),5.0*texture(shoreDistance,uv).r,smoothstep(1.4,1.94,abs(edge)));
}

vec2 shoreDirection(vec2 meters) {
    // Signed gradients stay consistent on both sides of the waterline.
    vec2 uv = shoreCoordinates(meters);
    vec2 stepUv = 0.34/SHORE_WORLD_SIZE;
    vec2 dx = vec2(stepUv.x,0), dz = vec2(0,stepUv.y);
    vec2 slope = vec2(signedShoreMeters(uv+dx)-signedShoreMeters(uv-dx),
                      signedShoreMeters(uv+dz)-signedShoreMeters(uv-dz));
    return slope/max(length(slope),.18);
}

float curbDistanceMeters() {
    // 世界坐标对齐最终路缘网格；入口已裁开的路缘不会留下材质接缝。
    vec2 st = (worldPosition.xz + vec2(720.0,750.0)) / vec2(1392.0,1572.0);
    if (any(lessThanEqual(st,vec2(0))) || any(greaterThanEqual(st,vec2(1)))) return 3.0;
    return 3.0*textureLod(curbDistance,st,0.0).r;
}

float waveRand(vec2 ij){
    vec3 p=fract(vec3(ij.xyx)*vec3(.1107,.0963,.1333));
    p+=dot(p,p.yzx+19.41);
    return fract((p.x+p.y)*p.z);
}
float facetWave(vec2 xy){
    vec2 cell=floor(xy),t=fract(xy);
    t=t*t*(3.-2.*t);
    return mix(mix(waveRand(cell),waveRand(cell+vec2(1,0)),t.x),
               mix(waveRand(cell+vec2(0,1)),waveRand(cell+vec2(1)),t.x),t.y)-.5;
}

// 南岸夜景使用带方向性的水面粗糙度。采样中心来自真实镜像投影，波纹相位由世界坐标决定。
// 反射沿水面纵向拉长，横向的高频细纹将长光带拆开，避免楼影像整块镜子。
vec3 nightWater(vec2 p,vec3 viewDir,vec2 ripple,float shore,float d){
    vec2 anchor=gl_FragCoord.xy*inverseViewport;
    vec2 border=min(anchor,1.-anchor);
    float guard=smoothstep(0.,.022,border.x);
    float distanceFade=smoothstep(22.,110.,d);
    float projection=smoothstep(.012,.25,abs(viewDir.y));
    vec2 wind=mat2(.51,.86,-.86,.51)*(p-vec2(-300.,255.));
    float push=timeSeconds;
    float f0=facetWave(wind*vec2(2.3,7.4)+vec2(.27,-1.6)*push);
    float f1=facetWave(wind*vec2(6.6,24.)+vec2(1.63,4.74)*push);
    float f2=facetWave(wind*vec2(11.7,58.3)-vec2(.61,6.27)*push);
    float f3=facetWave(wind*vec2(.87,2.14)+vec2(.11,-.52)*push);
    float sigma=mix(.034,.0082,distanceFade)*(.71+.41*projection+.75*f3);
    float height=.88*f1+.72*f2+.61*f0+.31*f3;
    vec2 shift=vec2((f1*.36+f2*.51+f0*.36)*(.006+.009*projection)+.047*ripple.x,
                    clamp(1.47*sigma*height+.019*ripple.y,-.041,.041));
    vec2 at=anchor+guard*shift;
    vec3 reflected=vec3(.015,.022,.026);
    if(reflectionAvailable==1 && abs(worldPosition.y-reflectionHeight)<.015){
        vec3 sum=vec3(0);
        float weight=0.;
        for(int j=-7;j<=7;++j){
            float k=float(j)/7.;
            float w=1.-.91*k*k;
            vec2 tap=vec2((.00071+.00098*projection)*sin(13.47*k+f0*4.),sigma*k*.58);
            vec2 tc=at+tap*guard;
            tc.y=abs(tc.y);
            sum+=w*textureLod(lakeReflection,clamp(tc,.001,.999),0.).rgb;
            weight+=w;
        }
        reflected=sum/weight;
    }
    float angle=clamp(abs(viewDir.y),0.,1.);
    float fr=.073+.867*pow(1.-angle,3.4);
    vec3 bed=mix(vec3(.003,.005,.006),vec3(.133,.094,.022),smoothstep(.09,.383,angle));
    bed*=.87+.35*f3;
    float power=max(reflected.r,max(reflected.g,reflected.b));
    float shine=smoothstep(.20,.87,power);
    float energetic=smoothstep(.29,.97,power);
    vec3 mirror=reflected*vec3(.925,.943,.823)*(fr*.603+.426*energetic);
    mirror+=vec3(.0045,.002,.001)*smoothstep(.17,.411,angle);
    mirror*=mix(1.,.81,smoothstep(.08,.51,angle));
    mirror*=1.+(.15*f0+.11*f2)+shine*(.42*f1+.23*f2);
    vec3 water=bed+mirror;
    // 小灯罩在远岸只占数个像素。按实际灯位求镜像光线，沿波面坡向增加狭窄的断续高光。
    // 只在有镜像、且反射光线对应湖面的一小段角度内计算。
    if(reflectionAvailable!=0 && angle<.153 && abs(worldPosition.y-reflectionHeight)<.015){
        vec2 gaze=-normalize(viewDir.xz+vec2(.0001,0.));
        vec2 side=vec2(-gaze.y,gaze.x);
        float tilt=viewDir.y/max(.1,length(viewDir.xz));
        float twinkle=.68+.63*f2+.59*f1+.4*f0;
        for(int i=0;i<shoreLightCount;++i){
            vec3 m=shoreLights[i].xyz;
            vec2 link=m.xz-eyePosition.xz;
            float along=dot(link,gaze);
            if(along<4.)continue;
            float lateral=dot(link,side)/along;
            if(abs(lateral)>.021)continue;
            float height=(m.y+eyePosition.y-2.*worldPosition.y)/along;
            float delta=tilt-height+(.007*f1+.009*f2+.004*f0);
            float dx=lateral+(.0028*f1+.0023*f2+.0017*f3);
            float core=exp(-dx*dx*372000.-delta*delta*2780.);
            float halo=exp(-dx*dx*28600.-delta*delta*2380.);
            vec3 tint=shoreLights[i].w>10.97?vec3(.65,.89,1.):vec3(1.,.821,.465);
            float influence=smoothstep(11.,63.,along)*(1.-smoothstep(146.,210.,along));
            float hood=.883+.255*cos(m.x*1.38+m.z*.29);
            water+=hood*influence*twinkle*(1.36*core+.070*halo)*tint*mix(.55,1.,smoothstep(.009,.24,power));
        }
    }
    return water*mix(.71,1.,smoothstep(.0,.46,shore));
}

vec3 lakeFinish(vec3 viewDir, vec3 light, float distanceToEye) {
    vec2 p = worldPosition.xz;
    float drift = sin(dot(p,vec2(.059,-.086)) + timeSeconds*.27)
        * sin(dot(p,vec2(.037,.071)) - timeSeconds*.18);
    // 波组沿近似风向传播；不同波长和非周期相位扰动形成不规则波列。
    float gusts = texture(groundDetail,p/17.3+vec2(timeSeconds*.007,0)).b - DETAIL_NEUTRAL;
    float phaseBend = 3.1*gusts+1.35*drift;
    float a = filteredWave(dot(p,vec2(2.03,.79)) - timeSeconds*1.22 + phaseBend);
    float b = filteredWave(dot(p,vec2(3.53,1.94)) - timeSeconds*1.76 + 2.1*phaseBend);
    float c = filteredWave(dot(p,vec2(5.84,-.86)) - timeSeconds*2.32 - 1.3*phaseBend);
    float distantFade = 1.0-smoothstep(60.0,180.0,distanceToEye);
    float overheadFade = 1.0-.46*smoothstep(.36,.96,abs(viewDir.y));
    vec2 shoreUv = shoreCoordinates(p);
    float shore = shoreDistanceMeters(shoreUv,signedShoreMeters(shoreUv));
    float sediment = texture(groundDetail,p*.24).b - DETAIL_NEUTRAL;
    float openWater = smoothstep(.14,2.68,shore+.50*sediment);
    float breeze = clamp(.79 + .82*gusts + .13*drift,.44,1.18);
    float capillary = filteredWave(dot(p,vec2(12.9,5.4)) - timeSeconds*3.2 + 2.4*phaseBend);
    float crossRipple = filteredWave(dot(p,vec2(-8.9,13.1)) - timeSeconds*2.67 - 2.1*phaseBend);
    // Broad wind-driven slopes break up the reflected silhouettes, while the
    // shorter cross-wave stays concentrated around the observer.
    float swell = filteredWave(dot(p,vec2(.71,-.46))+timeSeconds*.76+phaseBend);
    float lapping = filteredWave(shore*7.1 + timeSeconds*1.88 + 2.8*gusts);
    float lappingBand = smoothstep(.03,.28,shore)*(1.0-smoothstep(.75,1.69,shore));
    vec2 ripple = (swell*vec2(.014,-.008)+a*vec2(.019,.008)+b*vec2(.011,.007)
        + c*vec2(.007,-.007)+capillary*vec2(.009,.003)+crossRipple*vec2(-.004,.007))
        * distantFade*overheadFade*breeze * mix(.32,1.0,openWater);
    if (lappingBand>.001)
        ripple += shoreDirection(p)*(.023*lapping*lappingBand*distantFade);
    if(lakeNight>.999 && abs(worldPosition.y-9.12578125)<.025)
        return nightWater(p,viewDir,ripple,shore,distanceToEye);
    vec3 n = normalize(vec3(ripple.x,1.0,ripple.y));
    float facing = max(dot(n,viewDir),0.0);
    float fresnel = .025+.975*pow(1.0-facing,5.0);
    vec3 sky = mix(zenithTint*.62+horizonTint*.29,horizonTint*.87,fresnel);
    vec3 reflectedColor = sky;
    if (reflectionAvailable == 1 && abs(worldPosition.y-reflectionHeight)<.015) {
        // 镜像平面与主视图的投影像素相同。波面法线小幅扰动取样位置。
        vec2 sampleUv = gl_FragCoord.xy * inverseViewport;
        vec2 cameraRight = normalize(vec2(-viewDir.z, viewDir.x) + vec2(.0001,0));
        vec2 along = vec2(cameraRight.y,-cameraRight.x);
        vec2 offset = vec2(dot(ripple,cameraRight),dot(ripple,along)) * vec2(.48,.25);
        vec2 rim = min(sampleUv,1.0-sampleUv);
        float interior = smoothstep(.004,.046,min(rim.x,rim.y));
        float heightFade = 1.0-smoothstep(115.0,190.0,eyePosition.y-reflectionHeight);
        vec2 reflectedUv = sampleUv+offset*interior;
        // 远处的倒影用镜像纹理自身的像素尺度柔化，避免屏幕空间纹理跳动。
        vec2 reflectionPixel = 1.0 / vec2(textureSize(lakeReflection,0));
        vec2 soften = reflectionPixel*vec2(1.55,3.65)*mix(.70,1.22,openWater)*breeze;
        vec3 mirror = .40*texture(lakeReflection,reflectedUv).rgb;
        mirror += .15*(texture(lakeReflection,reflectedUv+vec2(soften.x,0)).rgb
                    + texture(lakeReflection,reflectedUv-vec2(soften.x,0)).rgb
                    + texture(lakeReflection,reflectedUv+vec2(0,soften.y)).rgb
                    + texture(lakeReflection,reflectedUv-vec2(0,soften.y)).rgb);
        reflectedColor = mix(sky,mix(mirror*vec3(.96,.98,.94),sky,.10),heightFade);
    }

    float shade = shadowAmount(vec3(0,1,0),light);
    float gravel = texture(groundDetail,p/.91).g - DETAIL_NEUTRAL;
    vec3 shallows = vec3(.322,.366,.267) + sediment*vec3(.22,.17,.09);
    float shallowsVisible = (1.0-smoothstep(9.0,38.0,distanceToEye))*(1.0-openWater);
    shallows += gravel*vec3(.19,.16,.10)*shallowsVisible;
    vec3 deepWater = vec3(.186,.274,.211) + drift*vec3(.006,.010,.012);
    vec3 body = mix(shallows,deepWater,openWater)*(skyIrradiance*1.17+directTint*.61);
    // A narrow contact-shadow band ties the surface to the submerged masonry.
    body *= mix(.58,1.0,smoothstep(.015,.33,shore));
    float brightnessRipple = a*(.35+.25*gusts)+.32*b+.16*c+.15*crossRipple;
    body *= 1.0 + .060*brightnessRipple*distantFade*overheadFade
        + .11*lapping*lappingBand*overheadFade - .21*shade;
    vec3 color = mix(body,reflectedColor,.10+.78*fresnel*mix(.75,1.0,openWater));
    float sunAngle = max(dot(n,normalize(light+viewDir)),0.0);
    float glint = .80*pow(sunAngle,120.0)+.20*pow(sunAngle,42.0);
    color += directTint*1.44*min(.22,glint*(.26+.15*breeze))*(1.0-shade);
    // 西岸灯带的反射只沿镜面方向拉长。按法线扰动，越过近岸后逐渐消失。
    if(lampPower>.001 && distance(p,bankLamps[3].xz)<47.){
        vec3 ray=reflect(-viewDir,n);
        vec2 rayXZ=normalize(ray.xz+vec2(.00001,0.));
        float trace=0.;
        for(int i=0;i<7;++i){
            vec3 v=bankLamps[i].xyz+vec3(0.,bankLamps[i].w-.22,0.)-worldPosition;
            float d=max(.01,length(v));
            vec2 horizontal=normalize(v.xz+vec2(0.,.00001))-rayXZ;
            float vertical=v.y/d-ray.y;
            trace+=exp(-1150.*dot(horizontal,horizontal)-36.*vertical*vertical)
                *smoothstep(.2,4.,d)*(1.-smoothstep(14.,39.,d));
        }
        color+=vec3(.82,.56,.25)*trace*lampPower*mix(.42,1.,openWater);
    }
    if(lakeNight>0. && abs(worldPosition.y-9.12578125)<.025)
        color=mix(color,nightWater(p,viewDir,ripple,shore,distanceToEye),lakeNight);
    return aerial(color,distanceToEye,viewDir);
}

// 近灯使用独立的透视投影，排除边缘和灯罩内的采样。硬件比较结合四点 PCF。
float lampVisibility(vec4 lamp, vec3 n){
    if(lampOcclusion==0 || lamp.w<6.)return 1.;
    for(int i=0;i<4;++i){
        if(any(notEqual(lamp,shadowLamps[i])))continue;
        vec4 q=lampSpace[i]*vec4(worldPosition+.006*n,1.);
        if(q.w<=.18)return 1.;
        vec3 p=q.xyz/q.w*.5+.5;
        float edge=max(abs(p.x-.5),abs(p.y-.5));
        if(edge>.5 || p.z>1.)return 1.;
        vec2 d=vec2(.54)/vec2(textureSize(localDepth,0).xy);
        vec4 pos=vec4(p.xy,float(i),p.z-.00005);
        float lit=texture(localDepth,pos+vec4(d,0.,0.))+texture(localDepth,pos-vec4(d,0.,0.))
                 +texture(localDepth,pos+vec4(d.x,-d.y,0.,0.))+texture(localDepth,pos+vec4(-d.x,d.y,0.,0.));
        float fade=1.-smoothstep(.39,.50,edge);
        return 1.-.88*fade*(1.-.25*lit);
    }
    return 1.;
}

// 路灯与矮灯位置来自可见网格。按灯高和入射方向衰减，光斑在半径边缘归零。
vec3 campusLamps(vec3 n,vec3 v,float distanceToEye){
    if(lampPower<=.001)return vec3(0.);
    ivec2 ij=ivec2(floor(worldPosition.xz/12.))+ivec2(80);
    vec3 result=vec3(0);
    if(all(greaterThanEqual(ij,ivec2(0))) && all(lessThan(ij,ivec2(160)))){
        // 每个网格只读与本格相交的灯，密集商铺也不丢失灯位。
        ivec2 range=ivec2(texelFetch(lampGrid,ij,0).xy);
        int cols=textureSize(lampGrid,0).x;
        for(int k=0;k<range.y;++k){
            int at=range.x+k;
            vec4 lamp=texelFetch(lampGrid,ivec2(at%cols,at/cols),0);
            vec3 ray=lamp.xyz-worldPosition;
            float d2=dot(ray,ray);
            if(d2>=lamp.w*lamp.w)continue;
            vec3 l=ray*inversesqrt(max(.0001,d2));
            float fade=1.-d2/(lamp.w*lamp.w);
            float cone=smoothstep(-.19,.51,l.y);
            if(lakeNight>0. && abs(lamp.w-10.97)<.02){
                // 树冠底部受灯罩及地面的少量散射光，暖光从枝杈间透出。
                cone+=lakeNight*.159*(1.-smoothstep(-.89,.15,l.y));
            }
            // 高杆灯、门廊嵌灯和矮灯分别取暖白光强度。
            float watt=lamp.w>12.?34.:lamp.w>6.?14.:2.24;
            if(abs(lamp.w-7.33)<.005)watt=7.45;
            if(abs(lamp.w-9.98)<.005)watt=20.5;
            float attenuation=fade*fade*watt/(d2+(lamp.w>5.?7.4:1.1));
            result+=vec3(1.,.724,.41)*attenuation*cone*lampVisibility(lamp,n)*(.18+.82*max(dot(n,l),0.));
        }
    }
    // 靠近建筑的灯不把窗格和白墙照成一块白斑。只压缩局部灯光峰值，保留暖色比例。
    float peak=max(result.r,max(result.g,result.b));
    if(peak>.46)result*=(.46+.32*(1.-exp(-3.125*(peak-.46))))/peak;
    // 八个喷嘴位置的水下暖白灯向内投光。池心的冷色补光勾勒雕塑上缘。
    vec3 local=worldPosition-plazaCenter;
    float radial=length(local.xz);
    if(radial<8. && abs(local.y)<7.){
        vec2 xy=vec2(1.,0.);
        for(int i=0;i<8;++i){
            vec3 p=vec3(xy.x*2.68,.52,xy.y*2.68);
            vec3 span=p-local;
            float fall=1./(.66+dot(span,span));
            vec3 L=normalize(span+vec3(.001));
            float cone=.23+.77*smoothstep(.24,.97,dot(-L,normalize(vec3(-xy.x,.82,-xy.y))));
            result+=vec3(1.,.61,.265)*fall*cone*(.065+max(dot(n,L),0.))*1.24;
            xy=mat2(.707107,.707107,-.707107,.707107)*xy;
        }
        result+=vec3(.145,.23,.42)*max(.0,-n.y)*(1.-smoothstep(1.,4.8,radial));
        result*=1.-smoothstep(6.3,8.,radial);
    }
    return result*lampPower;
}

float stableRandom(vec2 cell){
    vec3 v=fract(vec3(cell.xyx)*vec3(.1031,.11369,.13787));
    v+=dot(v,v.yzx+19.19);
    return fract((v.x+v.y)*v.z);
}

// 高光采用 GGX 法线分布、遮蔽项和 Schlick 菲涅耳，外观由粗糙度与金属度共同决定。
vec3 fresnelSchlick(vec3 f0,float mu){
    return f0+(1.-f0)*pow(clamp(1.-mu,0.,1.),5.);
}
vec3 microfacet(vec3 f0,float rough,vec3 n,vec3 l,vec3 v){
    vec3 h=normalize(l+v);
    float nl=max(dot(n,l),.0),nv=max(dot(n,v),.002),nh=max(dot(n,h),0.);
    float a=rough*rough,aa=a*a;
    float d=aa/(3.141593*pow(max(.0005,nh*nh*(aa-1.)+1.),2.));
    float k=(rough+1.)*(rough+1.)*.125;
    float g=nl/(nl*(1.-k)+k)*nv/(nv*(1.-k)+k);
    return min(vec3(2.4),fresnelSchlick(f0,max(dot(v,h),0.))*d*g/(4.*nv));
}

vec3 environment(vec3 ray,float rough,vec3 light){
    float h=max(ray.y,0.);
    vec3 sky=mix(horizonTint,zenithTint,1.-exp(-3.4*h));
    float sun=max(0.,dot(light,ray));
    sky+=directTint*pow(sun,mix(270.,7.,rough))*.72;
    vec3 earth=vec3(.53,.56,.45)*(skyIrradiance+.41*directTint);
    vec3 canopy=vec3(.22,.38,.24)*(skyIrradiance+.40*directTint);
    vec3 low=mix(earth,canopy,smoothstep(-.62,-.05,ray.y));
    return mix(low,sky,smoothstep(-.055-rough*.21,.12+rough*.24,ray.y));
}

// 贴图在墙面按米制投影，环件则沿金属圆周使用建模 UV。
vec2 wallCoord(vec3 n){
    if(abs(n.y)>.68)return worldPosition.xz;
    return abs(n.x)>abs(n.z)?worldPosition.zy:worldPosition.xy;
}
void finishMaterial(inout vec3 albedo,inout vec3 n,inout float rough,inout float metal,float distanceToEye){
    int kind=surfaceType;
    if(kind==ANODIZED_FRAME){rough=.35;metal=.68;return;}
    if(kind==FACADE_GLASS || kind==PANE_GLASS){rough=.16;return;}
    if(kind==PLAZA_PAVERS || kind==BASIN_RIM)kind=CUT_STONE;
    if(kind<BRUSHED_BRONZE || kind>POOL_TILE)return;
    vec2 meters=wallCoord(normalize(worldNormal));
    vec2 coord=meters*.76;
    if(kind==BRUSHED_BRONZE)coord=uv;
    if(kind==POLISHED_GRANITE)coord=meters*1.43;
    if(kind==CERAMIC_PANELS)coord=meters/vec2(2.4,2.4);
    if(kind==RED_BRICK)coord=meters/vec2(1.92,1.20);
    if(kind==HARDWOOD)coord=meters/vec2(2.45,.92);
    if(kind==POOL_TILE)coord=meters*1.04;
    vec4 sampleMap=texture(finishMaps,vec3(coord,float(kind-BRUSHED_BRONZE)));
    // 同机位检查只替换贴图为各层均值，保留材质、几何、灯光和镜头参数。
    if(finishTextures==0)sampleMap=vec4(textureLod(finishMaps,vec3(.5,.5,float(kind-BRUSHED_BRONZE)),9.).rgb,.5);
    float bump=.002;
    if(kind==BRUSHED_BRONZE){
        albedo*=sampleMap.rgb;
        metal=.91;rough=.226+.105*sampleMap.a;bump=.00013;
        // 细分带的接缝和边缘抛光。
        float seam=stoneJoint(uv.x,.0045);
        albedo*=1.-.32*seam;
    }else if(kind==POLISHED_GRANITE){
        albedo*=sampleMap.rgb;rough=.265+.12*sampleMap.a;bump=.0012;
        albedo*=1.-.26*stoneJoint(meters.x*1.65,.004);
    }else if(kind==CUT_STONE){
        rough=.72;bump=.0034;
        if(surfaceType==PLAZA_PAVERS || surfaceType==BASIN_RIM){
            vec2 p=worldPosition.xz-plazaCenter.xz;
            float r=length(p);
            bool rim=surfaceType==BASIN_RIM;
            float u=atan(p.y,p.x)*(rim?48.:64.)/6.2831853;
            float row=(r-3.49)/.896;
            float segment=stoneJoint(u,(rim?.074:.046)/max(r,1.));
            float joint=rim?segment:max(segment,stoneJoint(row,.0049));
            float variation=stableRandom(vec2(floor(u)+32.,floor(row)));
            albedo=sampleMap.rgb*mix(.95,1.045,variation);
            if(rim)albedo*=1.036;
            else{
                float stripe=stoneJoint(u*.5,.105/max(r,1.));
                albedo=mix(albedo,vec3(.23,.31,.24),stripe*.84);
                albedo*=mix(.75,1.,smoothstep(3.5,3.73,r));
            }
            albedo*=1.-.43*joint;
            sampleMap.a-=.43*joint;
        }else albedo*=mix(vec3(1.),sampleMap.rgb/vec3(.74,.728,.685),.8);
    }else if(kind==POOL_TILE){
        albedo*=sampleMap.rgb;rough=.23;
    }else if(kind==HARDWOOD){
        albedo*=sampleMap.rgb/vec3(.72,.51,.33);rough=.57;
    }else if(kind==RED_BRICK){
        albedo*=sampleMap.rgb/vec3(.80,.72,.65);rough=.84;bump=.006;
    }else{
        albedo*=sampleMap.rgb/vec3(.90,.90,.889);
        rough=kind==CERAMIC_PANELS?.47:.83;
        bump=kind==CERAMIC_PANELS?.004:.0022;
        float film=texture(groundDetail,meters/vec2(8.1,16.4)).b-DETAIL_NEUTRAL;
        albedo*=1.+.14*film;
    }
    n=reliefNormal(n,(sampleMap.a-.5)*bump*(1.-smoothstep(8.,42.,distanceToEye)));
}

// 蓝调时分按空间位置分组亮灯，使用稳定网格，移动相机时灯光不跳变。
vec3 windowLight(vec3 n,vec3 viewDir){
    if(lampPower<=0. || abs(n.y)>.33)return vec3(0);
    bool panel=surfaceType==PANE_GLASS || surfaceType==STREET_GLASS;
    if(panel && uv.x<0.)return vec3(0.);
    vec2 grid=panel?uv:wallCoord(n)/vec2(2.42,3.48);
    vec2 cell=floor(grid),st=fract(grid);
    float r=stableRandom(cell);
    float lit=smoothstep(.44,.65,r);
    float strips=stoneJoint(grid.y*12.,.076);
    float blindDepth=.14+.61*stableRandom(cell+21.5);
    float blinds=1.-.22*strips*smoothstep(blindDepth,blindDepth+.03,st.y);
    float edge=1.-.36*stoneJoint(grid.x,.016)-.21*stoneJoint(grid.y,.017);
    float level=.60+.40*smoothstep(.02,.82,st.y);
    float ceiling=.20*smoothstep(.79,.86,st.y)*(1.-smoothstep(.90,.94,st.y));
    vec3 lamp=mix(vec3(.66,.80,.91),vec3(1.,.73,.419),stableRandom(cell+5.51));
    return lamp*(.19+.61*lit)*mix(.14,1.,lit)*(level+ceiling)*blinds*edge*lampPower*(.46+.54*abs(dot(n,viewDir)));
}

// 池水同时接收镜像、落水环波、水底马赛克和喷头的局部灯光。
vec3 fountainFinish(vec3 viewDir,vec3 light,float distanceToEye){
    vec2 p=worldPosition.xz-plazaCenter.xz;
    float a=atan(p.y,p.x);
    float k=floor(a/.78539816+.5)*.78539816;
    vec2 s=p-1.49*vec2(cos(k),sin(k));
    float r=length(s);
    float wave=sin(27.*r-timeSeconds*10.)*exp(-r*1.85);
    vec2 slope=s/max(r,.045)*wave*.115;
    slope+=vec2(.019*sin(14.*p.y+9.*p.x+timeSeconds*3.),.023*cos(19.*p.x-11.*p.y-timeSeconds*3.1));
    vec3 n=normalize(vec3(slope.x,1.,slope.y));
    float fr=.075+.80*pow(1.-max(0.,dot(n,viewDir)),3.7);
    vec3 ref=environment(reflect(-viewDir,n),.15,light);
    if(basinAvailable!=0){
        vec2 sampleUv=gl_FragCoord.xy*inverseViewport;
        vec2 rim=min(sampleUv,1.-sampleUv);
        float f=smoothstep(.005,.05,min(rim.x,rim.y));
        ref=mix(ref,texture(basinReflection,sampleUv+.135*slope*f).rgb,f);
    }
    float shadow=shadowAmount(n,light);
    vec3 tile=texture(finishMaps,vec3(p*1.04+slope*.38,7.)).rgb;
    if(finishTextures==0)tile=textureLod(finishMaps,vec3(.5,.5,7.),9.).rgb;
    vec3 bed=tile*vec3(.75,.91,.83)*(skyIrradiance+.64*directTint*(1.-shadow));
    float sparkle=pow(max(dot(n,normalize(viewDir+light)),0.),160.);
    vec3 water=mix(bed,ref,fr)+directTint*sparkle*(1.-shadow)*.52;
    float foam=texture(groundDetail,2.6*p+vec2(.16,-.25)*timeSeconds).r;
    float fringe=(.5+.5*sin(54.*r-18.*timeSeconds+7.*foam))*exp(-9.*r);
    water+=vec3(.69,.90,.92)*(exp(-55.*r*r)*(.37+.22*wave+.43*foam)+.34*fringe);
    water+=lampPower*vec3(.12,.61,.66)*(.14+.81*exp(-16.*pow(abs(length(p)-2.68),2.)))*pow(.5+.5*cos(a*8.),6.);
    return aerial(water,distanceToEye,viewDir);
}


// 致远门局部坐标沿既有门前铺装取向。入射光来自场景灯光格，下面补充大面积
// 灯罩在顶板上的反射和地面上的柔光。与按屏幕坐标绘制的高亮不同，反光随视线变化。
vec2 southEntrance(vec2 p){
    vec2 d=p-vec2(192.8939,394.8186);
    return vec2(dot(d,vec2(.745,-.667)),dot(d,vec2(.667,.745)));
}
float southernRange(){
    vec2 q=abs(worldPosition.xz-vec2(295.,437.));
    return (1.-smoothstep(115.,148.,q.x))*(1.-smoothstep(95.,143.,q.y));
}
float canopySpill(vec2 gate){
    vec2 delta=max(abs(gate-vec2(0.,1.82))-vec2(14.9,5.25),vec2(0));
    float fall=1./(1.+.037*dot(delta,delta));
    return fall*(.66+.34*smoothstep(1.,5.,abs(gate.x)));
}
vec3 southSurface(vec3 n,vec3 light,vec3 toEye,float d){
    uint tag=uint(panelData.x);
    vec3 base=vec3((tag>>16u)&255u,(tag>>8u)&255u,tag&255u)/255.;
    int kind=int(floor(panelData.y/16.));
    float power=mod(panelData.y,16.);
    vec3 p=worldPosition;
    float shade=shadowAmount(n,light);
    vec3 local=campusLamps(n,toEye,d);
    float lit=max(0.,dot(light,n));
    float f=max(0.,dot(n,toEye));
    vec2 gate=southEntrance(p.xz);
    float canopy=canopySpill(gate);
    vec2 st=abs(n.y)>.76?p.xz:vec2(dot(p.xz,vec2(n.z,-n.x)),p.y);
    float grain=texture(groundDetail,st*.26).b-.5;
    vec3 color=base*(skyIrradiance*(.78+.17*n.y)+lit*directTint*(1.-.94*shade)+local);
    float night=skyMix.y;
    if(kind==2||kind==8){
        // 不同朝向玻璃保留天空反光，亮窗内另有深色竖框和透光百叶。
        vec3 ray=reflect(-toEye,n);
        vec3 env=environment(ray,.18,light);
        color=mix(vec3(.084,.135,.165)*(1.-night*.69),env,.21+.36*pow(1.-f,4.));
        color*=1.-.39*shade;
        if(kind==8){
            float blind=.94+.06*sin(st.y*34.);
            float edge=.87+.13*smoothstep(-.94,.44,sin(st.x*4.31));
            color+=base*lampPower*power*edge*blind*(.89+.29*f);
        }
        color+=local*.105;
        float anodized=.031+.013*grain+.026*max(0.,n.z);
        if(p.x>301. && kind==8){
            color+=vec3(.87,.66,.44)*anodized*night;
            if(power<.04)color*=vec3(.91,.78,.651);
        }
    }else if(kind==3){
        // 乳白灯罩按实际的亮灯权重发光，晴天空置时仍可见灯具材质。
        color=base*(skyIrradiance*.76+directTint*lit*.60+vec3(power*lampPower));
    }else if(kind==4 || kind==5){
        float cut=.66+.38*max(n.y,0.)+.17*grain;
        color=base*(skyIrradiance*cut+directTint*(lit+.18)*(1.-.8*shade)+local*1.65);
        color*=1.-.62*night;
    }else{
        if(kind==7 || kind==9){
            color*=1.+.084*grain;
            vec3 warm=vec3(1.,.883,.646);
            float bounce=kind==9?power:(.252+.328*power+.038*max(0.,1.-n.y));
            if(kind==9 && p.x>292. && abs(n.y)<.45){
                bounce*=.84;
                color*=1.-.43*night;
            }
            if(kind==9 && p.x<225. && p.y>9.4)bounce*=1.48;
            color+=base*warm*lampPower*bounce;
            if(kind==7 && p.x>339.)color+=night*base*vec3(.077,.051,.022);
            if(kind==7 && p.x>297. && p.y>11. && p.y<21.5){
                color*=1.-.092*night;
                color+=base*night*.027*(texture(groundDetail,st*.083).r-.5);
            }
            if(kind==7 && p.x>303. && p.z>434.)color*=1.-night*vec3(.058,.082,.159);
            if(kind==7)color+=base*local*.37;
        }else if(kind==1 || kind==10){
            vec3 spec=environment(reflect(-toEye,n),.29,light);
            color=mix(color,spec*base,.105+.24*pow(1.-f,3.));
            color+=base*lampPower*canopy*(.134+.25*max(-n.y,0.));
            if(p.y<9.8 && abs(gate.x)<17. && gate.y<8.9){
                float edge=pow(1.-abs(dot(toEye,n)),3.);
                color+=base*lampPower*canopy*(.061+.43*edge);
            }
            if(kind==10)color+=vec3(.036,.041,.048)*lampPower*(1.-f);
        }else if(kind==6 || (kind==11 && power>1.5 && power<2.5)){
            // 沥青的反光取决于视向和灯柱的实际位置。沿视线拉长高光，粗糙度由路面细纹调制。
            bool stripe=kind==6;
            float fleck=texture(groundDetail,p.xz*.54).g-.5;
            float mottled=texture(groundDetail,gate*.079).b-.5;
            vec2 look=normalize(vec2(.745*toEye.x-.667*toEye.z,.667*toEye.x+.745*toEye.z)+.00001);
            float lobes=0.;
            if(night>.001 && gate.y<33.){
                for(int i=0;i<8;i++){
                    float lx=(i%4==0?4.93:i%4==1?8.01:i%4==2?11.32:14.58)*(i<4?-1.:1.);
                    vec2 fromLamp=gate-vec2(lx,6.84);
                    float s=dot(look,fromLamp);
                    float t=dot(look,vec2(fromLamp.y,-fromLamp.x));
                    float gloss=exp(-2.8*t*t/(1.+.055*s*s));
                    lobes+=gloss*exp(-.012*(s-5.)*(s-5.))*smoothstep(0.,3.4,s);
                }
            }
            float entrance=exp(-.011*gate.x*gate.x-.007*(gate.y-12.)*(gate.y-12.));
            float spill=canopy+.21*entrance;
            // 两侧高杆灯与门前路灯的低角度倒光。使用与灯具一致的局部坐标，亮斑随视线延展。
            vec2 leftPool=(gate-vec2(-32.2,10.46))/vec2(8.66,4.37);
            vec2 rightPool=(gate-vec2(24.26,15.83))/vec2(9.12,12.62);
            float west=exp(-dot(leftPool,leftPool));
            float east=exp(-dot(rightPool,rightPool));
            float lateral=pow(abs(look.x),3.);
            vec3 white=vec3(1.,.936,.806);
            float spec=lobes*(.094+.068*pow(1.-f,4.));
            spec+=.29*west*(.51+.49*lateral)+.223*east;
            spec*=1.+.56*fleck+.36*mottled;
            vec3 tar=vec3(.031,.028,.026)+white*(spill*.268+spec)+.22*local;
            tar+=vec3(.030,.036,.032)*west;
            vec3 enamel=base*(vec3(.317,.299,.282)+white*(.694*spill+1.36*spec)+.39*local);
            float grainScale=(stripe?.44:1.)*(.29*fleck+.16*grain+.097*mottled);
            color=mix(color,stripe?enamel:tar,night)*(1.+grainScale);
        }else if(kind==11){
            vec2 tile=power>2.5?gate*vec2(1.62,2.37):st;
            float joint=max(stoneJoint(tile.x,.012),stoneJoint(tile.y,.012));
            if(power>2.5){
                vec2 pool=(gate-vec2(23.8,15.25))/vec2(10.2,10.86);
                float scatter=.178+canopy*.94+local.r*.63+.51*exp(-dot(pool,pool));
                if(power>3.5)scatter+=.115*max(n.y,.0);
                color=mix(color,base*vec3(1.,.908,.772)*scatter,night);
            }else color+=base*lampPower*vec3(1.,.899,.675)*(.29*canopy+.05);
            color*=1.+.22*grain-.18*joint;
        }else color+=base*lampPower*.068;
    }
    return aerial(color,d,toEye);
}

// 改善南区教学组团夜间的白墙反射与玻璃关灯率，原照中相邻二至三个开间常同时亮灯。
vec3 campusSouthNight(vec3 color,vec3 albedo,vec3 n,vec3 view,vec3 local,bool glass,bool asphalt,bool paved,bool paint){
    vec3 p=worldPosition;
    float zone=southernRange();
    vec2 g=southEntrance(p.xz);
    float halo=canopySpill(g);
    float gr=texture(groundDetail,p.xz*.163).b-.50;
    // 穿过柱廊看到的背景在树荫下，随观察点到门廊的距离连续变暗。
    float back=(1.-smoothstep(48.,86.,distance(eyePosition.xz,vec2(193.,395.))))*
               (1.-smoothstep(-42.,-3.,g.y));
    if(back>.001){
        vec3 shaded=vec3(.016,.015,.015)+color*vec3(.18,.141,.091);
        color=mix(color,shaded,back*southNight);
    }
    if(surfaceType==55){
        // 现有远景轮廓用水平梁和多开间灯光保持纵深，中景明度始终高于背景。
        vec2 side=vec2(dot(p.xz,vec2(n.z,-n.x)),p.y);
        vec2 cell=floor(side/vec2(1.63,3.85));
        vec2 x=fract(side/vec2(1.63,3.85));
        float z=stableRandom(vec2(floor(cell.x/5.),cell.y));
        float pane=stableRandom(cell);
        float plate=1.-smoothstep(.028,.079,min(x.y,1.-x.y));
        float rib=1.-smoothstep(.004,.039,min(x.x,1.-x.x));
        float blinds=smoothstep(.20,.25,x.y)*(1.-smoothstep(.84,.88,x.y));
        float shine=step(.76,z)*(.59+.32*pane)*blinds*(1.-rib);
        float floorLight=.64+.36*stableRandom(vec2(15,cell.y));
        vec3 dark=color*vec3(.43,.36,.27)+vec3(.026,.024,.021);
        dark+=vec3(.42,.401,.374)*plate*floorLight+vec3(.101,.097,.083)*rib;
        dark+=mix(vec3(.82,.87,.85),vec3(1.,.79,.51),fract(z*41.))*shine;
        return mix(color,dark,southNight);
    }
    if(zone<.001)return color;
    float change=southNight*zone;
    if(asphalt || (paved && abs(n.y)>.82) || paint || surfaceType==CURB_FINISH){
        vec3 pavement=color*vec3(.64,.528,.442);
        float pattern=.96+.32*gr;
        vec2 ray=southEntrance(p.xz+view.xz*6.)-g;
        float streak=pow(max(.0,1.-abs(ray.x)*.11),2.);
        vec3 reflection=vec3(.955,.892,.707)*halo*(.175+.246*streak+.17*abs(n.y))*pattern;
        if(asphalt){
            pavement*=.73;
            pavement+=reflection*(.54+.72*pow(1.-abs(dot(view,n)),3.));
            float grain=texture(groundDetail,p.xz*.53).g-.5;
            float spill=exp(-.013*abs(g.x)*abs(g.x)-.0031*(g.y-13.)*(g.y-13.));
            pavement+=vec3(.092,.089,.073)*(1.+2.1*grain)*spill;
            pavement*=.985+.51*grain;
        }else{
            pavement+=reflection*(.48+albedo*.81);
            if(paint)pavement+=albedo*.105;
        }
        return mix(color,pavement,change);
    }
    if(surfaceType==CUT_STONE && halo>.08 && p.y<2.36 && n.y>.7){
        vec3 tile=albedo*(vec3(.209,.208,.205)+vec3(1.,.894,.744)*(.64*halo+.47*local.r));
        return mix(color,tile,change);
    }
    bool high=p.y>7.1;
    float zhiyi=(1.-smoothstep(34.,41.,abs(p.x-282.)))*(1.-smoothstep(36.,43.,abs(p.z-373.)));
    float court=(1.-smoothstep(69.,80.,abs(p.x-336.)))*(1.-smoothstep(76.,101.,abs(p.z-448.)));
    if(glass && abs(n.y)<.45){
        float y=dot(color,vec3(.28,.63,.09));
        float windowWeight=.068+1.22*smoothstep(.49,.77,y);
        vec3 tint=mix(vec3(1.,.906,.723),vec3(.811,.963,1.),zhiyi);
        vec3 glassColor=color*.45+color*windowWeight*tint;
        if(zhiyi>.45)glassColor*=1.39;
        if(zhiyi>.32 && n.z<-.47 && p.y>7.){
            vec2 tile=floor(vec2(-p.x*.76+p.z*.65,p.y)/vec2(3.31,3.24));
            float energy=stableRandom(tile);
            glassColor+=vec3(.83,.81,.67)*smoothstep(.72,.85,energy)*.54;
        }
        if(p.z>494. && p.x<327.)glassColor*=.77;
        if(p.z>380. && p.z<420. && p.y<6.)glassColor+=local*.33;
        return mix(color,glassColor,change);
    }
    if(surfaceType==LUMINAIRE || surfaceType==STREET_LIGHT || surfaceType==FOUNTAIN_WATER)return color;
    bool plant=surfaceType==2 || surfaceType==BARK_FINISH || surfaceType==PALM_BARK ||
               surfaceType==LAWN_FINISH || surfaceType==GRASS_BLADE || surfaceType==MAPPED_GROUND;
    vec3 grade=color*vec3(.76,.621,.51);
    if(!plant){
        vec3 warm=vec3(1.,.917,.716);
        float floorFade=1.-smoothstep(2.6,15.,p.y);
        float facade=(.271+.147*zhiyi+.083*court)*(.871+.129*max(0.,dot(n,view)));
        if(p.z>489. && p.x<341.)facade*=.818;
        if(zhiyi>.05){
            grade*=mix(vec3(1.),vec3(1.,.91,.83),zhiyi);
            if(p.y>7.)facade+=.10*zhiyi*smoothstep(.21,.48,-n.z);
        }
        if(!high)facade+=.14*floorFade;
        float ceramic=smoothstep(.24,.78,dot(albedo,vec3(.32,.48,.2)));
        grade+=warm*albedo*ceramic*(facade+.217*halo);
        grade+=vec3(.34,.294,.22)*local.r;
        if(surfaceType==ANODIZED_FRAME)grade+=vec3(.047,.042,.041);
    }else{
        float moss=texture(groundDetail,p.xz*.098).g;
        grade*=vec3(.59,.51,.34)*(.94+.61*(moss-.5));
        if(n.y>.45)grade+=vec3(.017,.014,.003)*moss;
        grade+=albedo*halo*vec3(.37,.36,.26)+local.r*albedo*.38;
        vec2 q=(g-vec2(27.8,9.73))/vec2(6.6,5.2);
        float flood=exp(-dot(q,q))*smoothstep(.7,7.1,p.y);
        grade+=flood*albedo*vec3(1.6,1.42,.66)*(.54+.53*max(.0,-n.z));
        if(!high && g.y<-4.)grade*=.79;
    }
    return mix(color,grade,change);
}

void main() {
    vec3 n = normalize(worldNormal);
    vec3 light = normalize(lightDirection);
    vec3 toEye = eyePosition - worldPosition;
    float distanceToEye = length(toEye);
    vec3 viewDir = toEye / max(distanceToEye,.001);
    if(surfaceType==56){
        fragmentColor=vec4(southSurface(n,light,viewDir,distanceToEye),1.);
        return;
    }
    if(surfaceType==LAKE_TOWER || surfaceType==LAKE_BULB || surfaceType==LAKE_FIXTURE){
        // 顶点中保存的是单块墙板、灯罩或单扇窗的材料色及辐亮度，不采样照片。
        uint tag=uint(panelData.x);
        vec3 paint=vec3((tag>>16u)&255u,(tag>>8u)&255u,tag&255u)/255.;
        float emit=max(panelData.y,0.);
        if(surfaceType==LAKE_TOWER){
            vec3 daylight=clamp(paint*1.96+vec3(.095,.134,.152),.15,.875)*
                (skyIrradiance+directTint*(.22+.47*abs(dot(n,light))));
            vec3 cool=paint*(.90+.14*abs(dot(n,viewDir)));
            vec2 pane=vec2(dot(worldPosition.xz,vec2(.157,-.848)),worldPosition.y);
            float side=.88+.12*abs(dot(n,light));
            cool=cool*side+vec3(.025,.029,.028);
            cool+=vec3(.019,.017,.010)*(texture(groundDetail,pane*.121).b-.5);
            if(emit>.0){
                cool=paint*emit;
                if(paint.b>.745)cool*=vec3(.901,.998,1.115);
                // 镜像颜色缓冲能保存窗灯高于白色的部分，经过水面粗糙度滤波后保留亮斑。
                if(mirrorPass!=0 && lakeNight>0.)cool*=mix(1.,2.64,skyMix.y);
                daylight=vec3(.25,.346,.393)*(skyIrradiance+directTint*.43);
            }
            vec3 body=mix(aerial(daylight,distanceToEye,viewDir)+cool*lampPower*.64,cool,skyMix.y);
            fragmentColor=vec4(body,1.);
        }else{
            vec3 c=paint*(skyIrradiance+directTint*max(0.,dot(n,light)));
            if(surfaceType==LAKE_BULB)c+=paint*emit*lampPower*(mirrorPass!=0?1.64:.78);
            fragmentColor=vec4(c,1.);
        }
        return;
    }
    // 仅让湖边的实景远景接替西侧原有的无窗灯简模。保留近处全部校内楼体。
    if(lakeBackdrop!=0 && (surfaceType==55 || (surfaceType==MINERAL_WALL && worldPosition.y>75.))
       && worldPosition.x< -552. && worldPosition.z>20. && worldPosition.z<274.)discard;
    if(surfaceType==FOUNTAIN_WATER){
        fragmentColor=vec4(fountainFinish(viewDir,light,distanceToEye),1.);
        return;
    }
    if(surfaceType==FOUNTAIN_JET || surfaceType==FOUNTAIN_DROP){
        float fr=pow(1.-min(abs(dot(viewDir,n)),1.),2.);
        float spark=.5+.5*sin(149.*uv.x+75.*uv.y-39.*timeSeconds);
        float bright=pow(max(dot(n,normalize(viewDir+light)),0.),19.);
        vec3 water=mix(vec3(.50,.73,.77),vec3(.97,.99,1.),.52*fr+.38*spark);
        water*=skyIrradiance+directTint*(.65+.49*bright);
        water+=lampPower*vec3(.23,.68,.82)*(.53+.64*spark);
        float opacity=.47+.48*spark;
        if(surfaceType==FOUNTAIN_JET){
            // 发射段保持清澈，后半段水流加速、破碎。沿弧线流动的亮斑与水滴同向。
            float tail=smoothstep(.46,1.,uv.x);
            float flow=.5+.5*sin(81.*uv.x-41.*timeSeconds+uv.y*97.+1.45*sin(42.*uv.x+uv.y*9.-34.*timeSeconds));
            water+=vec3(.13,.16,.17)*flow*tail;
            opacity=(.28+.34*fr+.22*spark)*mix(1.,.33+flow*.88,tail);
        }
        fragmentColor=vec4(water,opacity);
        return;
    }
    if (surfaceType == LAKE_FINISH) {
        fragmentColor = vec4(lakeFinish(viewDir,light,distanceToEye),1.0);
        return;
    }
    if (surfaceType == POOL_FINISH) {
        // 透明水面保留池底瓷砖和泳道线。掠射时提高天空反光和不透明度。
        vec2 p=worldPosition.xz;
        float bend=1.25*sin(dot(p,vec2(.43,-.26))+timeSeconds*.42);
        float first=filteredWave(dot(p,vec2(5.1,3.0))-timeSeconds*1.82+bend);
        float second=filteredWave(dot(p,vec2(-6.4,8.6))-timeSeconds*2.39+bend);
        vec3 waterNormal=normalize(vec3(.018*first-.010*second,1.0,.016*first+.013*second));
        float fresnel=pow(1.0-max(dot(waterNormal,viewDir),0.0),4.5);
        float glint=pow(max(dot(waterNormal,normalize(light+viewDir)),0.0),115.0);
        float shadow=shadowAmount(waterNormal,light);
        vec3 blue=vec3(.17,.55,.68)*(.96+.05*first+.035*second-.18*shadow);
        vec3 surface=mix(blue*(skyIrradiance*1.22+directTint*.58),horizonTint*.81,fresnel*.84);
        fragmentColor=vec4(surface+vec3(.23,.23,.19)*glint*(1.0-shadow),.30+.49*fresnel);
        return;
    }
    if (surfaceType == GRASS_BLADE) {
        // 在可分辨单根草叶的距离渐进淡出，接回同色的草坪表面。
        float fade=smoothstep(10.0,22.0,distanceToEye);
        if (uv.x < fade) discard;
        float growth=texture(groundDetail,worldPosition.xz/2.9).g-DETAIL_NEUTRAL;
        vec3 blade=mix(vec3(.23,.28,.13),vec3(.45,.49,.24),smoothstep(.05,.85,uv.y));
        blade*=1.0+.42*growth+.37*(uv.x-.5);
        float shade=shadowAmount(n,light);
        fragmentColor=vec4(blade*(skyIrradiance*1.17+directTint*(.46+.19*max(dot(n,light),0.0)-.36*shade)),1);
        return;
    }
    bool walkway = surfaceType == WALKWAY_FINISH || surfaceType == GATE_WALKWAY_FINISH;
    vec2 materialUv = surfaceType == GATE_WALKWAY_FINISH ? uv : uv*textureScale;
    if(surfaceType==LAMP_BANNER && !gl_FrontFacing) materialUv.x=1.-materialUv.x;
    vec4 texel = texture(colorTexture, materialUv);
    if ((alphaCutout == 1 && texel.a < 0.12) || (alphaCutout == 2 && texel.a < 0.48)) discard;
    vec3 albedo = texel.rgb * baseColor * streetTint;
    // 校门与楼前的背景角色共享学生原调色板，按衣服和书包色槽单独染色。
    // 脸、运动鞋和头发等部位保留原有材质，玩家角色也保持原配色。
    if(surfaceType==57){
        int swatch=int(uv.x*float(textureSize(colorTexture,0).x)/16.);
        albedo=texel.rgb;
        if(swatch>=11 && swatch<=14)albedo=baseColor*(texel.g/.54);
        if(swatch>=26 && swatch<=29){
            vec3 canvas=mix(vec3(.17,.20,.23),vec3(.46,.268,.157),step(.52,baseColor.b));
            albedo=canvas*texel.r*1.4;
        }
    }
    if(surfaceType==STREET_BASE || surfaceType==STREET_SOIL){
        vec2 meters=wallCoord(n);
        float scale=surfaceType==STREET_BASE?.95:1.72;
        vec4 grain=texture(colorTexture,meters*scale*.5);
        albedo=grain.rgb*baseColor*streetTint;
        n=reliefNormal(n,(grain.a-.5)*.006*(1.-smoothstep(10.,38.,distanceToEye)));
    }
    if(surfaceType==SOUTH_PAVER){
        // 石板沿餐厅的长向排铺。0.84 m × 0.42 m 错缝，采样宽度随屏幕投影衰减。
        vec2 p=mat2(.99978,.021,-.021,.99978)*(worldPosition.xz-vec2(396.,277.8));
        vec2 grid=p/vec2(.84,.42);
        grid.x+=.5*mod(floor(grid.y),2.);
        float seams=max(stoneJoint(grid.x,.0043),stoneJoint(grid.y,.0086));
        float band=stoneJoint(p.y/5.04,.015);
        float shade=stableRandom(floor(grid));
        vec4 map=texture(finishMaps,vec3(p*.68,2.));
        albedo=map.rgb*vec3(.914,.928,.956)*mix(.91,1.018,shade);
        albedo*=1.-.35*seams-.18*band;
        n=reliefNormal(n,(.0028*map.a-.0048*seams)*(1.-smoothstep(7.,34.,distanceToEye)));
    }
    if (surfaceType == MAPPED_GROUND || surfaceType == LAWN_FINISH)
        albedo = groundFinish(texel.rgb,albedo,distanceToEye,n);
    bool asphalt = surfaceType == INTERNAL_ASPHALT || surfaceType == ASPHALT_FINISH || surfaceType == GATE_ROAD_FINISH;
    bool paint = surfaceType == ROAD_PAINT_FINISH || surfaceType == GATE_PAINT_FINISH;
    if (asphalt) {
        vec2 roadMeters = mat2(.94,.34,-.34,.94) * worldPosition.xz;
        vec2 gritUv = roadMeters*1.12 + vec2(.23,.77);
        vec3 mixStone = texture(colorTexture,gritUv).rgb;
        float aggregate = mixStone.r - .398;
        float chips = texture(colorTexture,worldPosition.xz*.43+vec2(.61,.24)).r - .398;
        float wear = texture(colorTexture,roadMeters/12.4).r - .398;
        float seal = texture(colorTexture,worldPosition.xz/3.8 + vec2(.47,.31)).r - .398;
        float chipSize = max(length(dFdx(roadMeters)),length(dFdy(roadMeters)));
        float nearGrit = (1.0-smoothstep(.025,.15,chipSize))*(1.0-smoothstep(10.0,44.0,distanceToEye));
        // Keep aggregate readable at walking distance and suppress cloudy
        // low-frequency contrast across the travelled part of the road.
        albedo = vec3(.337,.344,.349)*baseColor;
        albedo += aggregate*nearGrit*vec3(.93,.89,.84);
        float curb = curbDistanceMeters();
        float shoulderGrain = texture(colorTexture,roadMeters*.57+vec2(.17,.36)).r - .398;
        float dirtWidth = .54+.90*smoothstep(-.09,.08,wear+.77*seal);
        float edge = 1.0-smoothstep(.12,dirtWidth,curb);
        float dust = edge * (.31+.69*smoothstep(-.057,.058,shoulderGrain+.68*seal));
        albedo *= 1.0+.30*wear+.30*seal+.72*chips*nearGrit;
        float stoneDust=smoothstep(-.012,.045,seal+.65*chips);
        albedo += vec3(.103,.082,.056)*dust*(.54+.46*stoneDust);
        albedo *= mix(.74,1.0,smoothstep(.065,.27,curb));
        if (surfaceType==INTERNAL_ASPHALT) {
            // 由真实路缘距离估计轮辙磨耗。避免在路口开口处画出连续假车道。
            float track=curb+.18*seal+.24*wear;
            float lanes=exp(-16.*pow(abs(track-.87),2.))+exp(-14.*pow(abs(track-2.32),2.));
            float polish=smoothstep(-.13,.14,seal+wear*.65+.01);
            float weather=texture(groundDetail,roadMeters*.16).b-DETAIL_NEUTRAL;
            albedo*=1.065+.062*weather-.099*lanes*(.37+.63*polish);
            albedo+=vec3(.042,.037,.027)*edge*(.55+2.*weather);
        }
        n = reliefNormal(n,(aggregate*.0031+chips*.0032)*nearGrit);
    }
    if (paint) {
        float grit = texture(groundDetail,worldPosition.xz/.39).r - DETAIL_NEUTRAL;
        float age = texture(groundDetail,worldPosition.xz/2.6).b - DETAIL_NEUTRAL;
        float chips = smoothstep(.115,.28,-grit-.35*age);
        albedo = mix(albedo*vec3(.97,.96,.92),vec3(.40,.40,.38),.58*chips+.11*max(-age,0.0));
    }
    if (walkway || surfaceType == SHORE_FINISH || surfaceType == CURB_FINISH) {
        // 砖缝和石板尺寸沿用底图；米制细节只影响颗粒和局部色差。
        vec2 meters = worldPosition.xz + worldPosition.y*vec2(.42,.26);
        float pores = texture(groundDetail,meters / .82).r - DETAIL_NEUTRAL;
        float weather = texture(groundDetail,meters / 11.5).b - DETAIL_NEUTRAL;
        albedo *= 1.0 + .23*pores + .15*weather;
        float relief = pores*.004;
        // The existing tile already contains the paver joints. Derive the
        // shallow bevel from that texture so the relief follows the laid pattern.
        if (walkway) {
            float jointShade = dot(texel.rgb,vec3(.26,.62,.12));
            relief += .004*smoothstep(.55,.73,jointShade);
            float curb = curbDistanceMeters();
            float edgeSoil = (1.0-smoothstep(.10,.61,curb))*smoothstep(-.14,.17,weather+.6*pores);
            albedo = mix(albedo,albedo*vec3(.74,.70,.61),.60*edgeSoil);
            albedo *= .92+.08*smoothstep(.06,.20,curb);
        }
        n = reliefNormal(n,relief*(1.0-smoothstep(6.0,27.0,distanceToEye)));
        if (surfaceType == CURB_FINISH) {
            // The existing curb UVs span one mesh segment, about three meters.
            float joints = stoneJoint(uv.x*3.0,.017);
            // 侧壁 y 从贴地处到顶部，压顶 y 表示横向宽度。
            float verticalFace = 1.0-smoothstep(.22,.72,abs(worldNormal.y));
            float dirt = (1.0-smoothstep(.02,.43,uv.y))*(.21+.22*weather)*verticalFace;
            albedo *= (1.0-.36*joints-dirt) * (1.0+.06*max(worldNormal.y,0.0));
        }
        if (surfaceType == SHORE_FINISH) {
            vec2 shoreUv = shoreCoordinates(worldPosition.xz);
            float edge = signedShoreMeters(shoreUv);
            albedo *= mix(vec3(.70,.75,.65),vec3(1.0),smoothstep(.01,.64,shoreDistanceMeters(shoreUv,edge)));
            // Bank facing UVs encode distance along the shoreline and height over water.
            if (uv.y > 255.0) {
                float joint = stoneJoint(uv.x,.013);
                float waterline = uv.y-256.0 + .13*weather + .04*pores;
                float wet = 1.0-smoothstep(.005,.122,waterline);
                float stain = smoothstep(-.14,-.032,waterline)*(1.0-smoothstep(.042,.14,waterline));
                albedo *= (1.12-.33*joint)*mix(vec3(1),vec3(.56,.63,.49),wet);
                albedo *= 1.0-.23*stain;
            }
        }
    }
    if (surfaceType == 2) {
        albedo*=mix(vec3(.68,.83,.87),vec3(1.12,1.02,.72),treeVariation);
        albedo*=1.+.22*(texture(groundDetail,worldPosition.xz*.47+worldPosition.y*.24).g-DETAIL_NEUTRAL);
    }
    if (surfaceType == PALM_BARK) {
        float id=dot(worldPosition.xz,vec2(.215,.157));
        float grain=texture(groundDetail,vec2(uv.x,worldPosition.y*.85+id)).g-DETAIL_NEUTRAL;
        float ring=worldPosition.y*4.55+.37*sin(worldPosition.y*1.78+id)+.14*sin(uv.x*12.566+id)+.22*grain;
        albedo*=1.+.08*sin(uv.x*18.85)+.42*grain-.30*stoneJoint(ring,.036);
    }
    if (surfaceType == BARK_FINISH) {
        vec2 grain=vec2(dot(worldPosition.xz,vec2(.72,.69))*2.2,worldPosition.y*.45);
        albedo*=.93+.62*(texture(groundDetail,grain).b-DETAIL_NEUTRAL);
    }
    if (surfaceType == 1) {
        // 水面为轻量的颜色扰动，不依赖额外的实时反射贴图。
        float ripple = sin(worldPosition.x * .27 + worldPosition.z * .18 + timeSeconds * .35)
                     + sin(worldPosition.x * .09 - worldPosition.z * .33 - timeSeconds * .24);
        albedo *= 0.98 + 0.015 * ripple;
        albedo = mix(albedo, vec3(0.32, 0.45, 0.35), 0.12);
    }
    float rough=.74,metal=0.;
    finishMaterial(albedo,n,rough,metal,distanceToEye);
    float nl=max(dot(n,light),0.);
    float shadow=shadowAmount(n,light);
    float skyFacing=.5+.5*n.y;
    vec3 ambient=skyIrradiance*(.69+.44*skyFacing);
    // 背阳面主要接收天空散射和地面漫反射；朝下的檐口压暗。
    ambient+=directTint*vec3(.13,.113,.082)*(1.-skyFacing);
    ambient*=1.-.109*shadow;
    if(surfaceType==4)ambient*=1.17;
    vec3 local=campusLamps(n,viewDir,distanceToEye);
    vec3 sun=directTint*nl*(1.-.95*shadow);
    vec3 color=albedo*(ambient+sun+local);
    float facing=clamp(abs(dot(n,viewDir)),0.,1.);
    bool facade=surfaceType==FACADE_GLASS || surfaceType==PANE_GLASS || surfaceType==STREET_GLASS || surfaceType==3;
    if(surfaceType==WINDOW_TILE && albedo.b>albedo.r*1.075 && albedo.g<.62)facade=true;
    if(surfaceType==2 || surfaceType==LAKE_LEAF){
        float sky=.5+.5*n.y;
        float transmit=.17*max(-dot(n,light),0.);
        float backlit=.13*pow(max(dot(-viewDir,light),0.),4.);
        color=albedo*(skyIrradiance*(.69+.47*sky)+local*.76
              +directTint*vec3(1.18,1.13,1.)*(.15+nl+transmit+backlit)*(1.-.73*shadow));
    }else if(facade){
        vec3 ray=reflect(-viewDir,n);
        vec3 env=environment(ray,.12,light);
        float fr=.22+.59*pow(1.-facing,4.);
        if(surfaceType==STREET_GLASS || (surfaceType==PANE_GLASS && uv.x>=0.)){
            // 窗的格号在建模时确定，帘高、室内的明暗与玻璃色不会随镜头跳变。
            vec2 cell=floor(uv),st=fract(uv);
            float seed=stableRandom(cell+17.2);
            float drawn=smoothstep(.48,.49,seed)*(1.-smoothstep(.08,.92,st.y));
            float blind=smoothstep(.34+.60*stableRandom(cell+13.1),.36+.60*stableRandom(cell+13.1),st.y);
            float pleat=.51+.25*sin(st.x*85.+seed*47.)+.11*sin(st.x*148.);
            float edge=smoothstep(.004,.051,min(st.y,1.-st.y))*smoothstep(.008,.067,min(st.x,1.-st.x));
            color*=mix(.72,1.18,seed)*mix(vec3(.86,.98,1.08),vec3(1.14,1.,.87),stableRandom(cell+2.));
            color+=skyIrradiance*(vec3(.114,.127,.117)*blind+vec3(.26,.23,.19)*pleat*drawn);
            color*=.71+.29*edge;
            // 沿反射方向取校园树冠遮蔽图。只估计近处树色，保留远处的天空反射。
            float trees=0.;
            for(int k=0;k<3;++k){
                float reach=4.8+float(k)*5.7;
                vec2 tc=(worldPosition.xz+ray.xz*reach)/2048.+.5;
                trees=max(trees,textureLod(understory,tc,.18).r*(1.-.16*float(k)));
            }
            float canopy=trees*(1.-smoothstep(.10,.51,abs(ray.y)));
            env=mix(env,vec3(.20,.36,.225)*(skyIrradiance+.38*directTint),.70*canopy);
            fr=.27+.54*pow(1.-facing,4.);
        }
        // 反射保留窗洞自身的遮蔽，避免玻璃在檐下发白。
        color=mix(color*vec3(.78,.94,1.02),env*vec3(.78,.91,.99),fr*(1.-.59*shadow));
        color+=microfacet(vec3(.045),.23,n,light,viewDir)*directTint*(1.-shadow);
        if(surfaceType!=3)color+=windowLight(n,viewDir);
    }else if(metal>.01 || surfaceType==POLISHED_GRANITE || surfaceType==CERAMIC_PANELS
             || surfaceType==BASIN_RIM || surfaceType==HARDWOOD || surfaceType==CUT_STONE){
        vec3 ray=reflect(-viewDir,n);
        vec3 env=environment(ray,rough,light);
        // 用真实场景的粗糙反射替代单一天空色，摄像机或铜环转动时重新计算反射向量。
        if(hasEnvironment!=0 && (surfaceType==BRUSHED_BRONZE || surfaceType==POLISHED_GRANITE)){
            vec3 campus=textureLod(plazaEnvironment,ray,clamp(rough*9.5-.60,.8,5.)).rgb;
            float visible=1.-smoothstep(28.,51.,distance(eyePosition,plazaCenter));
            env=mix(env,campus*1.20,visible*(surfaceType==BRUSHED_BRONZE?.79:.66));
        }
        vec3 f0=mix(vec3(.042),albedo,metal);
        vec3 ks=fresnelSchlick(f0,facing);
        // 金属主要反射环境，石材仍以漫反射为主。
        float lightMask=1.-shadow*.86;
        vec3 specular=microfacet(f0,rough,n,light,viewDir);
        color=color*(1.-metal*.78)+env*ks*(1.-.57*rough)*(.72+.28*lightMask)
             +directTint*specular*lightMask+ks*local*.93;
        if(metal>.85){
            color+=albedo*(.22+.18*max(n.y,0.))*skyIrradiance;
            // 拉丝宽面在掠射时反映天空渐变和地面暖色，倒角保留窄高光。
            color+=albedo*vec3(.29,.26,.22)*max(0.,ray.y+.4)*skyIrradiance;
            color+=lampPower*albedo*vec3(.87,.60,.32)*(.34+.39*max(-n.y,0.));
        }
    }else{
        float gloss=surfaceType==1?.34:surfaceType==5?.012:.046;
        if(surfaceType==MAPPED_GROUND||surfaceType==LAWN_FINISH||paint)gloss=.011;
        if(asphalt)gloss=.018+.062*pow(1.-facing,3.);
        if(walkway||surfaceType==CURB_FINISH||surfaceType==SHORE_FINISH)gloss=.035;
        color+=directTint*pow(max(dot(n,normalize(light+viewDir)),0.),surfaceType==1?72.:32.)*gloss*(1.-shadow);
    }
    if(surfaceType==1){
        float w1=sin(worldPosition.x*.31+worldPosition.z*.16+timeSeconds*.38);
        float w2=sin(worldPosition.x*.10-worldPosition.z*.22-timeSeconds*.29);
        vec3 waterNormal=normalize(vec3(.035*w1,1.,.035*w2));
        float grazing=pow(1.-max(dot(waterNormal,viewDir),0.),3.);
        color=mix(color,environment(reflect(-viewDir,waterNormal),.19,light),.14+.32*grazing);
    }
    if(surfaceType==SHOP_DISPLAY){
        // 保留旧图集的店面图案，按玻璃内侧的深度加入灯槽、顶面、货架与视差反光。
        vec3 ray=reflect(-viewDir,n);
        float y=fract(uv.y*12.);
        vec2 stripe=vec2(dot(worldPosition.xz,vec2(n.z,-n.x)),worldPosition.y);
        float t=stripe.x+.72*dot(viewDir.xz,vec2(n.z,-n.x))/max(.31,facing);
        vec2 tc=(worldPosition.xz+ray.xz*8.1)/2048.+.5;
        float canopy=textureLod(understory,tc,.25).r;
        vec3 ref=environment(ray,.11,light)*mix(vec3(.88,.94,1.),vec3(.29,.44,.345),canopy);
        float shimmer=.75+.25*cos(t*2.78+stripe.y*.51);
        float top=smoothstep(.68,.953,y);
        float lights=pow(max(0.,sin(t*3.83)),6.)*exp(-590.*(y-.846)*(y-.846));
        float band=smoothstep(.065,.26,y)*(1.-smoothstep(.86,1.,y));
        float rim=.094+.38*pow(1.-facing,3.);
        color=mix(color*1.13,ref*.86,rim*shimmer);
        color*=1.-.51*lampPower;
        color+=lampPower*(albedo*vec3(.806,.687,.502)*(.677+.393*band+.122*shimmer)+
                          vec3(1.,.86,.615)*(.068*band+.084*top+.72*lights));
        color+=vec3(.044,.05,.05)*shimmer*band;
        // 亮部柔和压缩以保留原画中的货架轮廓。
        color=mix(color,vec3(.72)+.24*(1.-exp(-max(vec3(0),color-.72)*4.167)),greaterThan(color,vec3(.72)));
    }
    if(surfaceType==ARCADE_INTERIOR)color+=lampPower*vec3(.65,.515,.34);

    if(surfaceType==SHOP_SIGN){
        float text=smoothstep(.56,.82,max(albedo.r,max(albedo.g,albedo.b)));
        color+=lampPower*albedo*(.51+.32*text)*vec3(1.,.964,.905);
    }
    if(surfaceType==STREET_LIGHT)color+=vec3(1.,.78,.47)*lampPower*1.15;
    if(surfaceType==LUMINAIRE){
        color+=vec3(1.,.82,.515)*lampPower*1.32;
    }
    if(lakeNight>.001){
        float inPark=lakeNight*(1.-smoothstep(143.,217.,distance(worldPosition.xz,vec2(-360.,206.))));
        float warm=dot(albedo,vec3(.39,.52,.09));
        bool canopy=surfaceType==2 || surfaceType==LAKE_LEAF;
        bool trunk=surfaceType==BARK_FINISH || surfaceType==PALM_BARK || surfaceType==LAKE_WOOD;
        vec3 dim=color*vec3(.134,.087,.061)+vec3(.0047,.0034,.0022);
        float humus=texture(groundDetail,worldPosition.xz*.36).b;
        float groundPatch=texture(groundDetail,worldPosition.xz*.143).g;
        float behind=smoothstep(9.31,12.83,worldPosition.y);
        float pattern=mix(.38,1.19,smoothstep(.25,.72,humus*.36+groundPatch*.64));
        float cover=mix(1.31,.117,behind)*(.36+.74*pattern);
        float spill=local.r*warm*(canopy?2.06:trunk?3.67:2.39*cover);
        // 草坡使用实际树干投下的软影，近处与路灯实时投影平滑衔接。
        vec2 parkUV=(worldPosition.xz-vec2(-456.,144.))/128.;
        if(!trunk && !canopy && n.y>.44 && all(greaterThan(parkUV,vec2(0.))) && all(lessThan(parkUV,vec2(1.)))){
            vec3 energy=texture(shoreLightMap,parkUV).rgb;
            float onSoil=1.-smoothstep(.236,.83,abs(worldPosition.y-(7.+20.*energy.b)));
            float pool=(shadowsEnabled==1?energy.g:energy.r)/.68;
            float field=pool*(1.132-.827*behind)*(.714+.43*pattern)*(.39+warm*1.51);
            spill=mix(spill,field,onSoil*smoothstep(28.,69.,distanceToEye));
        }
        vec3 warmLight=vec3(1.,.731,.164)*spill;
        if(trunk)warmLight*=vec3(1.,.92,.81);
        if(canopy && worldPosition.y<12.13)warmLight*=1.45;
        if(canopy && worldPosition.y<16.4)warmLight+=vec3(.69,.40,.085)*local.r;
        if(surfaceType!=LAKE_GRASS && surfaceType!=LAKE_WOOD && surfaceType!=LAKE_LEAF)
            inPark*=mix(.19,1.,smoothstep(27.,74.,distanceToEye));
        if(surfaceType==LAKE_LEAF || surfaceType==LAKE_WOOD){
            float edge=max(0.,dot(n,vec3(-.544,.71,.445)));
            dim+=vec3(.059,.042,.016)*(.28+1.19*edge)*(.39+.61*humus);
            dim+=vec3(.019,.014,.005)*(1.-smoothstep(20.,50.,distanceToEye));
        }
        if(surfaceType==LUMINAIRE)dim+=vec3(1.,.86,.56)*.67;
        // 抑制旧有花池矮灯的直射，保持照片中亲水台阶的暗色轮廓。
        if(worldPosition.y<11.4 && distance(worldPosition.xz,vec2(-377,190))<12.5){
            warmLight*=.18;
            dim*=.58;
            if(surfaceType==SHORE_FINISH || surfaceType==WALKWAY_FINISH || surfaceType==CUT_STONE)
                dim+=vec3(.159,.142,.093)*(.541+.69*max(0.,n.y));
        }
        if(surfaceType==STREET_LIGHT)dim+=vec3(1.,.73,.46)*.85;
        if(facade)dim+=color*.56;
        if(surfaceType==LAKE_GRASS){
            float fiber=.45+.36*n.y+.16*cos(11.*worldPosition.z+17.*worldPosition.x);
            float vein=.66+.29*cos(worldPosition.z*36.+worldPosition.x*16.);
            dim+=albedo*vec3(1.94,1.187,.48)*max(.24,fiber)*vein;
            dim+=vec3(.41,.29,.1)*pow(max(0.,dot(n,viewDir)),3.);
        }
        color=mix(color,dim+warmLight,inPark);
    }
    if(southNight>.001)color=campusSouthNight(color,albedo,n,viewDir,local,facade,asphalt,walkway,paint);
    color=aerial(color,distanceToEye,viewDir);
    // 召南桥护栏以少量透明色模拟玻璃；其他材质保持不透明。
    float opacity = surfaceType == 3 ? 0.28 : 1.0;
    if (surfaceType == GATE_ROAD_FINISH || surfaceType == GATE_PAINT_FINISH)
        opacity = clamp(uv.x,0.0,1.0);
    if (surfaceType == GATE_WALKWAY_FINISH)
        opacity = smoothstep(0.0,8.0,min(worldPosition.z-textureScale.x,textureScale.y-worldPosition.z));
    fragmentColor = vec4(max(color, vec3(0.0)), opacity);
}
