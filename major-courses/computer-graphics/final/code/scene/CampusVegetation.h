#pragma once

// 参照文山湖和荔园的林下、航拍照片概括树形。所有尺寸为模型米。
// 两级网格共用分叉、冠团中心和根部，按树位改变高宽与朝向，不移动树点。
namespace grove {
using glm::vec3;

inline vec3 radial(float a) { return vec3(std::cos(a),0,std::sin(a)); }

// 让明暗沿圆截面连续。末端收细，接头稍重叠，避免从树下看到断枝。
void limb(std::vector<Vertex>& v,vec3 a,vec3 b,float ra,float rb,int sides) {
    vec3 axis=glm::normalize(b-a);
    vec3 x=glm::normalize(glm::cross(axis,std::abs(axis.y)>.9f ? vec3(0,0,1) : vec3(0,1,0)));
    vec3 z=glm::cross(axis,x);
    float length=glm::length(b-a);
    for (int j=0;j<sides;++j) {
        float u0=float(j)/sides,u1=float(j+1)/sides;
        auto normal=[&](float u) { return x*std::cos(2*PI*u)+z*std::sin(2*PI*u); };
        vec3 n=normal(u0),m=normal(u1);
        vertex(v,a+n*ra,n,u0,0); vertex(v,a+m*ra,m,u1,0); vertex(v,b+m*rb,m,u1,length);
        vertex(v,a+n*ra,n,u0,0); vertex(v,b+m*rb,m,u1,length); vertex(v,b+n*rb,n,u0,length);
    }
}

// 金角排列的侧枝错开生长。外圈下垂，内侧的主梢抬高。
const int forks=17;
vec3 bud(int i) {
    float t=(i+.5f)/forks;
    float r=2.55f*std::sqrt(1-t)*(.91f+.15f*std::sin(i*7.45f));
    return radial(i*2.39996f)*r+vec3(.14f,3.98f+2.88f*t+.44f*std::cos(i*2.9f),-.08f);
}

std::vector<Vertex> wood(bool nearView) {
    std::vector<Vertex> v;
    const vec3 foot(0,-.42f,0),knee(.04f,.62f,.04f),joint(-.13f,1.87f,.05f),top(.14f,4.83f,-.08f);
    int n=nearView ? 10 : 5;
    limb(v,foot,knee,.38f,.236f,n);
    limb(v,knee-vec3(0,.04f,0),joint,.24f,.208f,n);
    limb(v,joint-vec3(0,.05f,0),top,.21f,.075f,n);
    if (nearView) for (int j=0;j<6;++j)
        limb(v,vec3(0,.47f,.02f),radial(j*1.047f)*(.65f+.11f*std::sin(j*2.2f))-vec3(0,.21f,0),.146f,.047f,6);
    for (int i=0;i<forks;++i) {
        if (!nearView && i>=7) break;
        vec3 start=glm::mix(joint,top,float(i)/forks);
        vec3 end=bud(i),side=radial(i*2.39996f+PI*.5f);
        vec3 elbow=glm::mix(start,end,.54f)+side*(.33f*std::cos(float(i)*3.7f))-vec3(0,.14f,0);
        if (!nearView) { limb(v,start,end,.111f,.033f,3); continue; }
        limb(v,start,elbow,.113f,.075f,6);
        limb(v,elbow-.05f*glm::normalize(end-elbow),end,.078f,.022f,5);
        limb(v,elbow,glm::mix(elbow,end,.78f)+side*.68f,.055f,.014f,4);
        limb(v,glm::mix(elbow,end,.53f),end-side*.65f,.029f,.009f,4);
    }
    return v;
}

// 叶簇采用枝端外法线和弯曲的顶点法线。各方向都有透光缝隙，不放实心内球。
std::vector<Vertex> foliage(bool nearView,bool edge) {
    std::vector<Vertex> v;
    int count=edge ? (nearView ? 6 : 2) : (nearView ? 3 : 2);
    for (int i=0;i<forks;++i) {
        vec3 b=bud(i);
        for (int j=0;j<count;++j) {
            float a=i*1.931f+j*2.39996f+(edge ? .9f : 0.f);
            vec3 out=radial(a),right=radial(a+PI*.5f);
            float tilt=edge ? .93f*std::cos(1.7f*i+3.83f*j) : (nearView ? (j-1)*1.13f : (j-.5f)*1.57f);
            vec3 up=vec3(0,std::cos(tilt),0)+out*std::sin(tilt);
            vec3 center=b;
            if (edge) center+=out*(.86f+.22f*std::cos(a*3.1f))+vec3(0,.77f*std::sin(2.12f*a),0);
            float span=(edge ? (nearView ? 1.04f : 1.27f) : 1.82f)*(.92f+.16f*std::cos(a*5.4f));
            vec3 n=glm::normalize((center-vec3(0,4.80f,0))*.48f+out*.51f+vec3(0,.25f,0));
            for (int k : {0,1,2,0,2,3}) {
                float u=(k==1 || k==2) ? 1.f : 0.f, w=k>=2 ? 1.f : 0.f;
                vec3 d=right*(2*u-1)+up*((2*w-1)*.91f);
                vertex(v,center+d*span,glm::normalize(n+d*.68f),u,w);
            }
        }
    }
    return v;
}

// 棕榈复叶按叶轴抛物线展开。内轮新叶上扬，外轮老叶下垂，羽片末端逐渐变尖。
std::vector<Vertex> palmLeaves() {
    std::vector<Vertex> v;
    for (int i=0;i<19;++i) {
        float a=2.39996f*i,age=i/18.f;
        vec3 out=radial(a),side=radial(a+PI*.5f),up(0,1,0);
        float length=.82f+2.47f*std::sqrt(age)+.24f*std::sin(i*4.f);
        auto stem=[&](float t) {
            return out*(length*t)+up*(t*(3.43f-2.8f*age)-t*t*(.85f+1.73f*age))
                +side*(.26f*std::sin(i*2.3f)*t*t);
        };
        for (int j=0;j<12;++j) {
            float t=j/12.f;
            limb(v,stem(t),stem(t+1/12.f),.039f-.032f*t,.036f-.032f*t,4);
        }
        for (int j=0;j<28;++j) for (int sign : {-1,1}) {
            float t=.09f+.031f*j+.006f*sign;
            vec3 p=stem(t),q=stem(t+.036f);
            float w=(.21f+.46f*std::sin(PI*std::pow(t,.78f)))*(.94f+.08f*std::cos(i+4.1f*j));
            vec3 tip=p+out*(.24f+.22f*t)+side*(w*float(sign))-up*(w*(.32f+age*.60f));
            vec3 mid=glm::mix(p,tip,.54f)+up*.084f,delta=(q-p)*.71f;
            vec3 n=glm::normalize(glm::cross(q-p,mid-p))*float(-sign);
            quad(v,p,q,mid+delta,mid,n);
            vertex(v,mid,n,0,0);vertex(v,mid+delta,n,1,0);vertex(v,tip,n,.5f,1);
        }
    }
    return v;
}
// 路旁原有三张交叉矩形在上方和侧面都会露空。保留每株的位置、冠幅和高度，
// 按下层外展、上层收拢的方式排列叶簇，并让最下层的可见叶缘落到坡面。
std::vector<Vertex> shrubs(const std::vector<Vertex>& existing) {
    if (existing.size()%18) throw std::runtime_error("Incomplete roadside shrub");
    std::vector<Vertex> v;
    v.reserve(existing.size()*6);
    for (size_t k=0;k<existing.size();k+=18) {
        vec3 root=(existing[k].p+existing[k+1].p)*.5f;
        float r=glm::length(existing[k].p-existing[k+1].p)*.5f;
        float h=existing[k+2].p.y-existing[k+1].p.y;
        if (r<=0 || h<=0) throw std::runtime_error("Invalid roadside shrub dimensions");
        for (int i=0;i<18;++i) {
            float a=root.x*.47f+root.z*.27f+2.39996f*i;
            float t=(i+.5f)/18.f;
            vec3 out=radial(a);
            vec3 center=root+out*(r*(.62f-.48f*t))+vec3(0,h*(.16f+.52f*t),0);
            vec3 across=radial(a+PI*.5f)*(r*.52f);
            vec3 up=vec3(0,h*.45f,0)-out*(r*t*.37f);
            vec3 n=glm::normalize(out+vec3(0,.19f+1.27f*t,0));
            quad(v,center-across-up,center+across-up,center+across+up,center-across+up,n);
        }
    }
    return v;
}
} // namespace grove

// 在地面坐标上累加树荫覆盖，供漫反射遮蔽及树根附近的落叶、土色使用。
// 只在加载树位时生成，无需每帧重绘或附带另一张全校园贴图。
GLuint makeUnderstory(const std::vector<glm::vec4>& trees) {
    const int size=2048;
    std::vector<unsigned char> field(size*size*2,0);
    for (const glm::vec4& tree:trees) {
        float x=tree.x+1024.f,z=tree.z+1024.f;
        float radius=4.7f*tree.w, falloff=1.f/(radius*radius);
        for (int j=int(z-radius);j<=int(z+radius);++j) for (int i=int(x-radius);i<=int(x+radius);++i) {
            if (i<0 || j<0 || i>=size || j>=size) continue;
            float u=i+.5f-x,v=j+.5f-z,d2=u*u+v*v;
            float shade=std::max(0.f,1.f-d2*falloff);
            unsigned char* p=&field[2*(j*size+i)];
            p[0]=static_cast<unsigned char>(std::min(255.f,p[0]+171.f*shade*shade));
            p[1]=static_cast<unsigned char>(std::max(float(p[1]),255.f*(1.f-d2/(2.1f*tree.w*tree.w))));
        }
    }
    GLuint tex=0;
    glGenTextures(1,&tex);
    glBindTexture(GL_TEXTURE_2D,tex);
    glTexImage2D(GL_TEXTURE_2D,0,GL_RG8,size,size,0,GL_RG,GL_UNSIGNED_BYTE,field.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    return tex;
}
