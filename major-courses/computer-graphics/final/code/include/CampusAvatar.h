#pragma once
#include "StudentRig.h"

// 每帧只在 CPU 上计算一次蒙皮。人物、镜像和各个光源的投影都使用这一份动态 VBO。
class CampusAvatar {
    StudentRig rig;
    std::vector<Vertex> pose;
    Mesh mesh;
public:
    CampusAvatar():pose(rig.bindMesh()),mesh(pose,rig.indices()){}
    const Mesh& sample(float idlePhase,float gaitPhase,float moving,const AvatarMotion& motion){
        rig.sample(idlePhase,gaitPhase,moving,motion,pose);
        glBindBuffer(GL_ARRAY_BUFFER,mesh.vbo);
        glBufferSubData(GL_ARRAY_BUFFER,0,pose.size()*sizeof(Vertex),pose.data());
        return mesh;
    }
    static void checkClips(){StudentRig().checkClips();}
};
