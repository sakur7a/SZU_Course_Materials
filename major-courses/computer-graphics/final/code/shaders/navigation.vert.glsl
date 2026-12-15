#version 330 core
layout(location=0) in vec2 position;
layout(location=1) in vec2 texCoord;
layout(location=2) in vec4 tint;
layout(location=3) in vec3 shape;
uniform vec2 screen;
out vec2 uv;
out vec4 ink;
flat out vec3 bounds;
void main(){
    gl_Position=vec4(position/screen*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);
    uv=texCoord;
    ink=tint;
    bounds=shape;
}
