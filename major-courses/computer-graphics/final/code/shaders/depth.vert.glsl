#version 330 core
layout(location = 0) in vec3 position;
layout(location = 2) in vec2 texCoord;
layout(location = 3) in vec4 instanceData;
layout(location = 4) in vec4 streetX;
layout(location = 5) in vec4 streetY;
layout(location = 6) in vec4 streetZ;
uniform mat4 model;
uniform mat4 lightSpace;
uniform int useInstancing;
out vec2 uv;
void main() {
    mat4 actualModel = model;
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
    }
    uv = texCoord;
    gl_Position = lightSpace * actualModel * vec4(position, 1.0);
}
