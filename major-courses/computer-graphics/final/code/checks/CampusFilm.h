#pragma once
// 确定性演示由普通场景渲染器和正式界面绘制，屏幕录制只从后缓冲读取，不依赖桌面焦点。
class CampusFilm {
    std::ofstream output;
    std::vector<unsigned char> rgb;
    const int width,height;
public:
    CampusFilm(const std::string& path,int w,int h):width(w),height(h){
        if(path.empty())return;
        output.open(path,std::ios::binary);
        if(!output)throw std::runtime_error("Cannot write campus video");
        rgb.resize(size_t(width)*height*3);
    }
    bool recording()const{return output.is_open();}
    void save(){
        if(recording()){
            glPixelStorei(GL_PACK_ALIGNMENT,1);
            glReadBuffer(GL_BACK);
            glReadPixels(0,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,rgb.data());
            output.write(reinterpret_cast<const char*>(rgb.data()),rgb.size());
        }
        if(glGetError()!=GL_NO_ERROR || (recording()&&!output))
            throw std::runtime_error("Campus review render failed");
    }
};
