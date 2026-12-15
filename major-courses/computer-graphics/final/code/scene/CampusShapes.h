#pragma once
// 程序生成的基础几何，包括教学楼窗框、树木的局部造型及铜环网格。
// 参考资料用于近似造型；坐标是教学建模坐标，不是实地测绘数据。
void vertex(std::vector<Vertex>& out, const glm::vec3& p, const glm::vec3& n, float u, float v) {
    Vertex value = {p, n, glm::vec2(u, v)};
    out.push_back(value);
}
void quad(std::vector<Vertex>& out, const glm::vec3& a, const glm::vec3& b,
          const glm::vec3& c, const glm::vec3& d, const glm::vec3& n) {
    vertex(out, a, n, 0, 0); vertex(out, b, n, 1, 0); vertex(out, c, n, 1, 1);
    vertex(out, a, n, 0, 0); vertex(out, c, n, 1, 1); vertex(out, d, n, 0, 1);
}

std::vector<Vertex> cubeGeometry() {
    std::vector<Vertex> v;
    const float s = 0.5f;
    quad(v, {-s,-s,s},{s,-s,s},{s,s,s},{-s,s,s},{0,0,1});
    quad(v, {s,-s,-s},{-s,-s,-s},{-s,s,-s},{s,s,-s},{0,0,-1});
    quad(v, {s,-s,s},{s,-s,-s},{s,s,-s},{s,s,s},{1,0,0});
    quad(v, {-s,-s,-s},{-s,-s,s},{-s,s,s},{-s,s,-s},{-1,0,0});
    quad(v, {-s,s,s},{s,s,s},{s,s,-s},{-s,s,-s},{0,1,0});
    quad(v, {-s,-s,-s},{s,-s,-s},{s,-s,s},{-s,-s,s},{0,-1,0});
    return v;
}

// 汇星楼屋顶玻璃塔的金属框架合并成一份网格，避免每根框条单独发起绘制。
std::vector<Vertex> huixingFrameGeometry() {
    const float centerX=-.51f, centerZ=1.53f, width=12.44f, depth=24.17f;
    const float bottom=72.5f, top=95.0f;
    std::vector<Vertex> out;
    const std::vector<Vertex> unit=cubeGeometry();
    auto addBox = [&](glm::vec3 center, glm::vec3 size) {
        for (size_t i=0;i<unit.size();++i) {
            Vertex p=unit[i];
            p.p=center+p.p*size;
            out.push_back(p);
        }
    };
    for (int i=0;i<=8;++i) {
        float x=centerX-width*.5f+width*i/8.0f;
        for (int sign=-1;sign<=1;sign+=2)
            addBox({x,(bottom+top)*.5f,centerZ+sign*depth*.5f},{.11f,top-bottom,.11f});
    }
    for (int i=0;i<=16;++i) {
        float z=centerZ-depth*.5f+depth*i/16.0f;
        for (int sign=-1;sign<=1;sign+=2)
            addBox({centerX+sign*width*.5f,(bottom+top)*.5f,z},{.11f,top-bottom,.11f});
    }
    for (int i=0;i<=10;++i) {
        float y=bottom+(top-bottom)*i/10.0f;
        for (int sign=-1;sign<=1;sign+=2) {
            addBox({centerX,y,centerZ+sign*depth*.5f},{width,.11f,.11f});
            addBox({centerX+sign*width*.5f,y,centerZ},{.11f,.11f,depth});
        }
    }
    return out;
}

// 北馆四面窄窗的横向分格合并为一个网格，保持细节而不逐根发起绘制。
std::vector<Vertex> northLibraryWindowGeometry() {
    std::vector<Vertex> out;
    const std::vector<Vertex> unit=cubeGeometry();
    auto addBox = [&](glm::vec3 center, glm::vec3 size) {
        for (size_t i=0;i<unit.size();++i) {
            Vertex p=unit[i]; p.p=center+p.p*size; out.push_back(p);
        }
    };
    for (int floor=0;floor<5;++floor) {
        const float y=6.4f+floor*3.55f;
        for (int i=0;i<15;++i) {
            const float p=-26.32f+i*(56.4f/15.0f);
            for (int side=-1;side<=1;side+=2) {
                // 二层入口玻璃后退，原前排横窗框不能悬在新灰空间中。
                if (floor>0 || side<0) addBox({p,y,side*29.91f},{1.42f,.27f,.13f});
                // 侧面二层的通道门洞不被窗框封住。
                if (floor>0 || ((p<13.0f || p>20.8f) && p<22.5f))
                    addBox({side*29.91f,y,p},{.13f,.27f,1.42f});
            }
        }
    }
    return out;
}

std::vector<Vertex> cylinderGeometry() {
    std::vector<Vertex> v;
    const int segments = 36;
    for (int i = 0; i < segments; ++i) {
        float a = 2 * PI * i / segments, b = 2 * PI * (i + 1) / segments;
        glm::vec3 pa(0.5f * cos(a), -0.5f, 0.5f * sin(a));
        glm::vec3 pb(0.5f * cos(b), -0.5f, 0.5f * sin(b));
        glm::vec3 na(cos(a), 0, sin(a)), nb(cos(b), 0, sin(b));
        float u0 = float(i) / segments, u1 = float(i + 1) / segments;
        vertex(v, pa, na, u0, 0); vertex(v, pb, nb, u1, 0); vertex(v, pb + glm::vec3(0,1,0), nb, u1, 1);
        vertex(v, pa, na, u0, 0); vertex(v, pb + glm::vec3(0,1,0), nb, u1, 1); vertex(v, pa + glm::vec3(0,1,0), na, u0, 1);
        vertex(v, {0,0.5f,0}, {0,1,0}, .5f, .5f);
        vertex(v, pb + glm::vec3(0,1,0), {0,1,0}, pb.x + .5f, pb.z + .5f);
        vertex(v, pa + glm::vec3(0,1,0), {0,1,0}, pa.x + .5f, pa.z + .5f);
        vertex(v, {0,-.5f,0}, {0,-1,0}, .5f, .5f);
        vertex(v, pa, {0,-1,0}, pa.x + .5f, pa.z + .5f);
        vertex(v, pb, {0,-1,0}, pb.x + .5f, pb.z + .5f);
    }
    return v;
}

// 致远门草坪校名装置的镂空红心：前后面和内外侧均为真实三维几何。
std::vector<Vertex> heartGeometry() {
    std::vector<Vertex> out;
    const int segments=64;
    auto point=[](float t) {
        float s=sin(t);
        return glm::vec2(s*s*s,(13*cos(t)-5*cos(2*t)-2*cos(3*t)-cos(4*t))/16.0f+.12f);
    };
    auto p3=[](glm::vec2 p,float z) { return glm::vec3(p.x,p.y,z); };
    for (int i=0;i<segments;++i) {
        glm::vec2 a=point(2*PI*i/segments),b=point(2*PI*(i+1)/segments);
        glm::vec2 ai=a*.61f,bi=b*.61f,d=b-a;
        glm::vec3 side=glm::normalize(glm::vec3(-d.y,d.x,0));
        quad(out,p3(a,.10f),p3(b,.10f),p3(bi,.10f),p3(ai,.10f),{0,0,1});
        quad(out,p3(b,-.10f),p3(a,-.10f),p3(ai,-.10f),p3(bi,-.10f),{0,0,-1});
        quad(out,p3(a,-.10f),p3(b,-.10f),p3(b,.10f),p3(a,.10f),side);
        quad(out,p3(bi,-.10f),p3(ai,-.10f),p3(ai,.10f),p3(bi,.10f),-side);
    }
    return out;
}

std::vector<Vertex> signPlaneGeometry() {
    std::vector<Vertex> out;
    // 单面字牌避免透明字形从薄盒子的背面重复透出。
    quad(out,{-.5f,-.5f,0},{.5f,-.5f,0},{.5f,.5f,0},{-.5f,.5f,0},{0,0,1});
    return out;
}

std::vector<Vertex> sphereGeometry() {
    std::vector<Vertex> v;
    const int slices = 24, stacks = 14;
    for (int j = 0; j < stacks; ++j) {
        float v0 = float(j) / stacks, v1 = float(j + 1) / stacks;
        for (int i = 0; i < slices; ++i) {
            float u0 = float(i) / slices, u1 = float(i + 1) / slices;
            glm::vec3 p[4];
            float u[4] = {u0,u1,u1,u0}, t[4] = {v0,v0,v1,v1};
            for (int k = 0; k < 4; ++k) {
                float az = 2 * PI * u[k], el = PI * (t[k] - .5f);
                p[k] = glm::vec3(cos(el) * cos(az), sin(el), cos(el) * sin(az));
            }
            int ids[] = {0,1,2,0,2,3};
            for (int k = 0; k < 6; ++k) { int n = ids[k]; vertex(v, p[n] * .5f, p[n], u[n], t[n]); }
        }
    }
    return v;
}

#include "scene/CampusVegetation.h"

// 标准圆环：主半径 0.5，供浑天仪、车轮和广场边线复用。
std::vector<Vertex> torusGeometry() {
    std::vector<Vertex> v;
    const int major = 56, minor = 10;
    for (int i = 0; i < major; ++i) for (int j = 0; j < minor; ++j) {
        int ids[] = {0,1,2,0,2,3};
        int di[] = {0,1,1,0}, dj[] = {0,0,1,1};
        glm::vec3 p[4], n[4];
        float u[4], w[4];
        for (int k = 0; k < 4; ++k) {
            u[k] = float(i + di[k]) / major; w[k] = float(j + dj[k]) / minor;
            float a = 2 * PI * u[k], b = 2 * PI * w[k];
            n[k] = glm::vec3(cos(a)*cos(b), sin(b), sin(a)*cos(b));
            p[k] = glm::vec3(.5f*cos(a),0,.5f*sin(a)) + n[k] * .028f;
        }
        for (int k = 0; k < 6; ++k) { int q = ids[k]; vertex(v, p[q], n[q], u[q], w[q]); }
    }
    return v;
}
