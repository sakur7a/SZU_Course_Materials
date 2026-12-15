#pragma once
// 此文件只负责主线程上的 VAO / VBO 生命周期。预处理与 OpenGL 上下文无关。
class Mesh {
    GLuint indexBuffer=0;
    GLenum indexType=GL_UNSIGNED_INT;
    void upload(const std::vector<Vertex>& vertices,const campus::Bounds& box,
                const void* indices=nullptr, size_t indexBytes=0, GLenum usage=GL_STATIC_DRAW) {
        if (campusLoadingTick) campusLoadingTick();
        low=box.low;
        high=box.high;
        glGenVertexArrays(1,&vao);
        glGenBuffers(1,&vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER,vbo);
        glBufferData(GL_ARRAY_BUFFER,vertices.size()*sizeof(Vertex),vertices.data(),usage);
        if (indexBytes) {
            glGenBuffers(1,&indexBuffer);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,indexBuffer);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER,indexBytes,indices,GL_STATIC_DRAW);
        }
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),reinterpret_cast<void*>(offsetof(Vertex,p)));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),reinterpret_cast<void*>(offsetof(Vertex,n)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2,2,GL_FLOAT,GL_FALSE,sizeof(Vertex),reinterpret_cast<void*>(offsetof(Vertex,uv)));
        glBindVertexArray(0);
    }
public:
    GLuint vao=0,vbo=0;
    GLsizei count;
    glm::vec3 low{0},high{0};
    bool visible(const glm::mat4& m) const { return count>0 && visibleVolume.intersects(low,high,m); }
    explicit Mesh(const std::vector<Vertex>& vertices):count(GLsizei(vertices.size())) {
        campus::Bounds box;
        box.measure(vertices);
        upload(vertices,box);
    }
    // 人物的三角形拓扑固定，只有位置和法线需要逐帧改写。
    Mesh(const std::vector<Vertex>& vertices,const std::vector<uint16_t>& indices):count(GLsizei(indices.size())) {
        campus::Bounds box;
        box.measure(vertices);
        indexType=GL_UNSIGNED_SHORT;
        upload(vertices,box,indices.data(),indices.size()*sizeof(uint16_t),GL_DYNAMIC_DRAW);
    }
    explicit Mesh(const campus::PreparedMesh& data):count(GLsizei(data.count())) {
        if (!data.small.empty()) {
            indexType=GL_UNSIGNED_SHORT;
            upload(data.vertices,data.bounds,data.small.data(),data.small.size()*sizeof(uint16_t));
        } else {
            upload(data.vertices,data.bounds,data.large.data(),data.large.size()*sizeof(uint32_t));
        }
    }
    ~Mesh() {
        glDeleteBuffers(1,&indexBuffer);
        glDeleteBuffers(1,&vbo);
        glDeleteVertexArrays(1,&vao);
    }
    void draw() const {
        glBindVertexArray(vao);
        if (indexBuffer) glDrawElements(GL_TRIANGLES,count,indexType,nullptr);
        else glDrawArrays(GL_TRIANGLES,0,count);
    }
    Mesh(const Mesh&)=delete;
    Mesh& operator=(const Mesh&)=delete;
};
