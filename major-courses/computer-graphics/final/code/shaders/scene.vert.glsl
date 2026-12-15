#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 texCoord;
layout(location = 3) in vec4 instanceData;
layout(location = 4) in vec4 streetX;
layout(location = 5) in vec4 streetY;
layout(location = 6) in vec4 streetZ;
layout(location = 7) in vec4 streetColor;
flat out vec3 streetTint;
flat out vec2 panelData;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform mat4 lightSpace;
uniform float reflectionHeight;
uniform int useInstancing;
uniform float timeSeconds;
uniform int surfaceType;
out vec3 worldPosition;
out vec3 worldNormal;
out vec2 uv;
out vec4 shadowPosition;
flat out float treeVariation;

void main() {
    mat4 actualModel = model;
    treeVariation = 0.5;
    streetTint=useInstancing==2?streetColor.rgb:vec3(1);
    if(useInstancing==2){
        // 与校内街景主画面、镜像和阴影共用同一组仿射变换。
        actualModel=transpose(mat4(streetX,streetY,streetZ,vec4(0,0,0,1)));
    }
    if (useInstancing == 1) {
        // 阴影与场景按相同树位生成朝向及长宽。下部保留原树干净空，冠幅从分叉处展开。
        float a = mod(instanceData.x * 1.37 + instanceData.z * .72, 6.2831853);
        float seed = fract(dot(instanceData.xz,vec2(.2317,.3791)));
        float shape = fract(dot(instanceData.zx,vec2(.781,.257)));
        float c = cos(a), s = sin(a);
        float crown = smoothstep(1.75,4.1,position.y);
        float spread = mix(.84,1.03+.32*shape,crown);
        vec3 scale = instanceData.w * vec3(spread,.90+.34*seed,spread*(.87+.24*seed));
        mat4 local = mat4(vec4(c*scale.x,0,-s*scale.x,0), vec4(0,scale.y,0,0),
                          vec4(s*scale.z,0,c*scale.z,0), vec4(instanceData.xyz,1));
        actualModel = model * local;
        treeVariation = fract(dot(instanceData.xz,vec2(.529,.181)));
    }
    vec3 localPosition=position;
    if(surfaceType==34){
        // 同一个出生相位在八面体的所有顶点上保持一致，按重力轨迹更新整颗水滴。
        float seed=texCoord.x;
        float t=fract(timeSeconds*(.92+.16*seed)+seed*23.71);
        float a=texCoord.y*.7853981634;
        vec2 outward=vec2(cos(a),sin(a)),side=vec2(-outward.y,outward.x);
        float fan=fract(seed*15.567)-.5;
        float height=.572+(.356-.572)*t+(4.84+1.15*fract(seed*41.72))*t*(1.-t);
        localPosition.xz+=outward*(2.70-(1.21+.54*fan)*t)+side*t*.48*(fract(seed*45.1)-.5);
        localPosition.y+=height;
        if(seed<.34){
            // 落水点的二次溅射，短程且分散。
            t=fract(timeSeconds*(2.9+seed)+seed*81.71);
            localPosition=position*.81;
            localPosition.xz+=outward*(1.49+.47*t*fan)+side*(.44+.23*t)*(fract(seed*15.29)-.5);
            localPosition.y+=.355+(.34+seed*2.)*t*(1.-t);
        }
    }
    vec4 world = actualModel * vec4(localPosition, 1.0);
    worldPosition = world.xyz;
    gl_ClipDistance[0] = world.y - reflectionHeight - 0.012;
    worldNormal = transpose(inverse(mat3(actualModel))) * normal;
    uv = texCoord;
    panelData=texCoord;
    if(useInstancing==2 && surfaceType==41)uv=vec2(streetColor.a,0.)+.002+.996*texCoord;
    shadowPosition = lightSpace * world;
    gl_Position = projection * view * world;
}
