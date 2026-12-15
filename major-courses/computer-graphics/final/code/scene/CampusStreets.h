#pragma once

// 校内街景层。上游建筑网格与校外背景不变，只在内存中移除已重做的墙面。
namespace streets {
const std::string folder="assets/modeling/streets/";

inline std::vector<Vertex> originalWalls(const char* kind,const std::string& path){
    std::vector<Vertex> walls=readMesh(path);
    campus::Input table(folder+"walls-"+kind+".txt");
    size_t total=0,n=0,read=0,written=0;
    if(!(table>>total>>n) || n>total || total*6!=walls.size())throw std::runtime_error("Street wall baseline changed");
    for(size_t i=0;i<n;++i){
        size_t skip;
        if(!(table>>skip) || skip<read || skip>=total)throw std::runtime_error("Invalid street wall range");
        while(read<skip){
            for(int k=0;k<6;++k)walls[written++]=walls[read*6+k];
            ++read;
        }
        ++read;
    }
    for(size_t j=read*6;j<walls.size();++j)walls[written++]=walls[j];
    walls.resize(written);
    return walls;
}

struct Sites {
    std::vector<glm::vec4> trees,fixtures,lights;
    Sites(){
        campus::Input f(folder+"sites.tsv");
        if(!f)throw std::runtime_error("Street planting index missing");
        char type;
        glm::vec4 p;
        while(f>>type){
            if(!(f>>p.x>>p.y>>p.z>>p.w) || !std::isfinite(p.x+p.y+p.z+p.w) ||
               std::abs(p.x)>850 || std::abs(p.z)>920 || p.w<=0 || p.w>16)
                throw std::runtime_error("Invalid street site");
            if(type=='T')trees.push_back(p);
            else if(type=='B')fixtures.push_back(p);
            else if(type=='L')lights.push_back(p);
            else throw std::runtime_error("Unknown street site type");
        }
    }
};
inline const Sites& sites(){static const Sites list;return list;}

struct Batch {
    std::string district,shape,kind,texture;
    glm::vec3 low,high;
    size_t first=0;
    GLsizei count=0;
    int finish=0;
    GLuint tex=0;
    const Mesh* object=nullptr;
};
struct Instance {
    // 前三行保存物体到校园坐标的变换，最后一行保存颜色与窗内照明的稳定种子。
    float row[4][4];
};
struct Layout {
    std::vector<Batch> batches;
    std::vector<Instance> instances;
    Layout(){
        static const std::map<std::string,int> materials={{"plain",0},{"leaf",2},{"bark",BARK_FINISH},
            {"metal",ANODIZED_FRAME},{"window",STREET_GLASS},{"stone",CUT_STONE},{"tile",CERAMIC_PANELS},
            {"render",MINERAL_WALL},{"brick",RED_BRICK},{"wood",HARDWOOD},{"diffuser",STREET_LIGHT},
            {"ashlar",STREET_BASE},{"soil",STREET_SOIL}};
        campus::Input table(folder+"batches.tsv");
        campus::Input file(folder+"instances.bin",std::ios::binary);
        if(!table || !file)throw std::runtime_error("Street detail resources missing");
        Batch b;
        size_t count=0;
        while(table>>b.district){
            if(!(table>>b.shape>>b.kind>>b.texture>>b.count>>b.low.x>>b.low.y>>b.low.z>>b.high.x>>b.high.y>>b.high.z)
               || b.count<=0 || b.count>500000 || !materials.count(b.kind) || glm::any(glm::greaterThan(b.low,b.high)))
                throw std::runtime_error("Invalid street batch");
            b.first=count;
            count+=size_t(b.count);
            b.finish=materials.at(b.kind);
            batches.push_back(b);
        }
        if(count==0 || count>1500000)throw std::runtime_error("Invalid street detail size");
        instances.resize(count);
        file.read(reinterpret_cast<char*>(instances.data()),sizeof(Instance)*count);
        if(!file || file.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Street data length mismatch");
    }
};

class Layer {
    GLuint buffer=0;
    std::map<std::string,std::unique_ptr<Mesh>> prototypes;
    std::map<std::string,GLuint> maps;
    std::vector<Batch> batches;
public:
    glm::vec3 eye{0};
    explicit Layer(Layout& data){
        batches.swap(data.batches);
        glGenBuffers(1,&buffer);
        glBindBuffer(GL_ARRAY_BUFFER,buffer);
        glBufferData(GL_ARRAY_BUFFER,data.instances.size()*sizeof(Instance),data.instances.data(),GL_STATIC_DRAW);
        for(auto& b:batches){
            auto& object=prototypes[b.shape];
            if(!object){
                object.reset(new Mesh(readMesh(folder+b.shape+".mesh")));
                glBindVertexArray(object->vao);
                for(GLuint k=4;k<8;++k){
                    glEnableVertexAttribArray(k);glVertexAttribDivisor(k,1);
                }
                glBindVertexArray(0);
            }
            b.object=object.get();
            if(!maps.count(b.texture)){
                maps[b.texture]=b.texture=="-"?loadTexture("assets/white.ppm"):loadRgbaTexture(folder+b.texture+".rgba");
                if(b.finish==2 && glfwExtensionSupported("GL_EXT_texture_filter_anisotropic")){
                    GLfloat limit=1.f;
                    glGetFloatv(0x84FF,&limit);
                    glTexParameterf(GL_TEXTURE_2D,0x84FE,std::min(4.f,limit));
                }
            }
            b.tex=maps[b.texture];
        }
    }
    ~Layer(){
        for(const auto& it:maps)glDeleteTextures(1,&it.second);
        glDeleteBuffers(1,&buffer);
    }
    void draw(GLuint program,bool depth,bool wide,bool lampPass)const{
        const GLint mode=glGetUniformLocation(program,"useInstancing");
        const GLint cutout=glGetUniformLocation(program,"alphaCutout");
        const GLint finish=depth?-1:glGetUniformLocation(program,"surfaceType");
        const glm::mat4 identity(1);
        glUniform1i(mode,2);
        glUniformMatrix4fv(glGetUniformLocation(program,"model"),1,GL_FALSE,glm::value_ptr(identity));
        if(!depth){
            glUniform2f(glGetUniformLocation(program,"textureScale"),1,1);
            glUniform3f(glGetUniformLocation(program,"baseColor"),1,1,1);
        }
        glActiveTexture(GL_TEXTURE0);
        glBindBuffer(GL_ARRAY_BUFFER,buffer);
        for(const auto& b:batches){
            if(lampPass && b.district.compare(0,5,"lamp_")==0)continue;
            if(!visibleVolume.intersects(b.low,b.high,identity))continue;
            // 远处仍保留所有主体、屋檐和玻璃。薄片五金在远景小于一个像素。
            const bool fine=b.shape=="sash" || b.shape=="meshrail" || b.shape=="vent" ||
                b.shape=="visor" || b.shape=="seat" || b.shape=="grass" || b.shape=="jamb";
            const glm::vec3 offset=eye-glm::clamp(eye,b.low,b.high);
            if(fine && (wide || glm::dot(offset,offset)>215.f*215.f))continue;
            if(b.shape.compare(0,6,"cycle_")==0 && (wide || glm::dot(offset,offset)>119.f*119.f))continue;
            if(depth && (b.finish==STREET_GLASS || b.finish==STREET_LIGHT))continue;
            glUniform1i(cutout,b.finish==2 ? 1:0);
            if(!depth)glUniform1i(finish,b.finish);
            glBindTexture(GL_TEXTURE_2D,b.tex);
            glBindVertexArray(b.object->vao);
            for(unsigned k=0;k<4;++k)
                glVertexAttribPointer(4+k,4,GL_FLOAT,GL_FALSE,sizeof(Instance),
                    reinterpret_cast<const void*>(b.first*sizeof(Instance)+k*4*sizeof(float)));
            glDrawArraysInstanced(GL_TRIANGLES,0,b.object->count,b.count);
        }
        glUniform1i(mode,0);
        glUniform1i(cutout,0);
        glBindVertexArray(0);
    }
};
} // namespace streets
