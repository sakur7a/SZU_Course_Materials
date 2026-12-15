#pragma once

// 解包数据在 TexImage2D 返回前保持有效。避免把几百万像素复制到第二个临时数组。
struct Image {
    campus::DataRef data;
    size_t offset;
    int width,height;
    const unsigned char* pixels() const { return data->bytes.get()+offset; }
};

Image readPPM(const std::string& path) {
    auto data=campus::openData(path);
    // P6 头与二进制像素之间只有一个分隔符，不能跳过恰好等于空白字符的第一个像素。
    const size_t n=std::min<size_t>(data->size,128);
    std::istringstream header(std::string(reinterpret_cast<const char*>(data->bytes.get()),n));
    std::string magic;
    int w=0,h=0,maxValue=0;
    header>>magic>>w>>h>>maxValue;
    if (!header || magic!="P6" || w<=0 || h<=0 || w>4096 || h>4096 || maxValue!=255 ||
        !std::isspace(header.get()) || header.tellg()<0 ||
        size_t(header.tellg())+size_t(w)*h*3!=data->size)
        throw std::runtime_error("Invalid PPM texture: "+path);
    return {std::move(data),size_t(header.tellg()),w,h};
}

Image readRGBA(const std::string& path) {
    auto data=campus::openData(path);
    uint32_t dimensions[2]{};
    if (data->size>=8) std::memcpy(dimensions,data->bytes.get(),8);
    const auto w=dimensions[0],h=dimensions[1];
    if (!w || !h || w>4096 || h>4096 || data->size!=size_t(w)*h*4+8)
        throw std::runtime_error("Invalid RGBA texture: "+path);
    return {std::move(data),8,int(w),int(h)};
}

GLuint uploadTexture(const Image& img,bool rgba,bool groundFiltering,bool palette) {
    GLuint texture=0;
    glGenTextures(1,&texture);
    glBindTexture(GL_TEXTURE_2D,texture);
    glPixelStorei(GL_UNPACK_ALIGNMENT,1);
    glTexImage2D(GL_TEXTURE_2D,0,rgba?GL_RGBA8:GL_RGB8,img.width,img.height,0,
                 rgba?GL_RGBA:GL_RGB,GL_UNSIGNED_BYTE,img.pixels());
    if (!palette) glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,palette?GL_NEAREST:GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,palette?GL_NEAREST:GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_REPEAT);
    if (groundFiltering && glfwExtensionSupported("GL_EXT_texture_filter_anisotropic")) {
        GLfloat limit=1.f;
        glGetFloatv(0x84FF,&limit);
        glTexParameterf(GL_TEXTURE_2D,0x84FE,std::min(8.f,limit));
    }
    return texture;
}

GLuint loadTexture(const std::string& path,bool groundFiltering=false) {
    return uploadTexture(readPPM(path),false,groundFiltering,false);
}

GLuint loadRgbaTexture(const std::string& path,bool palette=false) {
    return uploadTexture(readRGBA(path),true,false,palette);
}

// 每个槽位拥有自己的 GL 纹理，CPU 像素在初次上传后自动释放。禁止复制 GL 句柄。
class TextureSlot {
    Image image{};
    GLuint texture=0;
    bool rgba=false,ground=false,palette=false;
public:
    TextureSlot()=default;
    TextureSlot(const TextureSlot&)=delete;
    TextureSlot& operator=(const TextureSlot&)=delete;
    ~TextureSlot() { if (texture) glDeleteTextures(1,&texture); }
    bool prepared() const { return bool(image.data) || texture; }
    void prepare(const std::string& path,bool hasAlpha=false,bool filter=false,bool nearest=false) {
        image=hasAlpha?readRGBA(path):readPPM(path);
        rgba=hasAlpha; ground=filter; palette=nearest;
    }
    GLuint get() {
        if (!texture) {
            if (!image.data) throw std::logic_error("Missing texture pixels");
            texture=uploadTexture(image,rgba,ground,palette);
            if (!texture) throw std::runtime_error("Cannot create campus texture");
            image.data.reset();
        }
        return texture;
    }
};
