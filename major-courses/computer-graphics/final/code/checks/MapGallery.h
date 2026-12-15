#pragma once
// 只在离线维护时重建缩略图。位置、镜头和门区机位全部来自地图的真实入口。
// 运行时只上传一张小纹理，不为每个列表行另建三维场景。
void exportCampusGallery(Renderer& renderer,const std::string& path){
    constexpr int w=224,h=140,n=3,columns=7;
    auto entries=nav::readScenes();
    const int rows=(int(entries.size())+columns-1)/columns;
    const int width=w*columns,height=h*rows;
    std::vector<unsigned char> atlas(width*height*3),frame(w*h*n*n*3);
    glPixelStorei(GL_PACK_ALIGNMENT,1);
    for(size_t i=0;i<entries.size();++i){
        State s;
        const auto& e=entries[i];
        nav::visit(s,e);
        s.placeNames=false;
        if(e.type=="view" && (e.id=="129" || e.id=="20" || e.id=="98" || e.id=="107" ||
           e.id=="46" || e.id=="21" || e.id=="26"))s.clock.preset(1);
        // 视角跳转后第二次绘制会使用刚选出的湖面或喷泉反射平面。
        render(renderer,s,w*n,h*n,1.25f,true);
        render(renderer,s,w*n,h*n,1.25f,true);
        glReadBuffer(GL_BACK);
        glReadPixels(0,0,w*n,h*n,GL_RGB,GL_UNSIGNED_BYTE,frame.data());
        if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("Cannot capture map thumbnails");
        for(int y=0;y<h;++y)for(int x=0;x<w;++x)for(int c=0;c<3;++c){
            int sum=0;
            for(int j=0;j<n;++j)for(int k=0;k<n;++k)
                sum+=frame[(((h-1-y)*n+j)*w*n+x*n+k)*3+c];
            atlas[((i/columns*h+y)*width+i%columns*w+x)*3+c]=static_cast<unsigned char>((sum+n*n/2)/(n*n));
        }
    }
    std::ofstream out(path,std::ios::binary);
    out<<"P6\n"<<width<<" "<<height<<"\n255\n";
    out.write(reinterpret_cast<const char*>(atlas.data()),atlas.size());
    if(!out)throw std::runtime_error("Cannot save campus gallery");
    std::cout<<"Gallery rendered: "<<entries.size()<<" views.\n";
}
