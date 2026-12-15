#pragma once
// 键盘与鼠标操作。优先把事件送给地图和搜索框。
void printHelp() {
    std::cout << u8"深圳大学 · 粤海校区   地图数据 © OpenStreetMap contributors（ODbL）\n"
              << u8"点击右上角小地图或按 M 打开校园地图。滚轮在小地图内缩放，Esc 关闭全图。\n"
              << u8"地图内拖动平移、滚轮缩放。点「校道」浏览街景，搜索支持中文、拼音和首字母。\n"
              << u8"鼠标左键拖动转头，W/A/S/D 移动，Q/E 下降与上升，Shift 加速，滚轮调速。\n"
              << u8"Shift+T 贴地行走，Ctrl+T 第三人称步行，Q/E 恢复飞行。\n"
              << u8"人物与贴地模式下，按住 Shift 跑步，空格跳跃，可助跑起跳。\n"
              << u8"左上角选择清晨、日间、夕照、夜景。点击时间展开昼夜循环与时间轴。\n"
              << u8"Ctrl+N 地点名称，T 阴影，方向键左/右旋转浑天仪，Ctrl+F4 凯风餐厅入口门。\n"
              << u8"J/L 操作小巴，Shift+J 跟随小巴，Shift+L 自动行驶。\n"
              << u8"Shift+F6 跟随黑天鹅，Ctrl+F6 暂停或继续游动，Ctrl+Alt+F10 立德门栏杆。\n"
              << u8"左下角切换视角，右下角切换地名与阴影、复位、净屏。Tab 也可净屏和恢复，Esc 可收起面板。\n";
}

nav::Map& navigation(GLFWwindow* w){
    return *static_cast<nav::Map*>(glfwGetWindowUserPointer(w));
}

void keyCallback(GLFWwindow* window,int key,int,int action,int mods) {
    auto& map=navigation(window);
    State& s=map.state;
    if(map.opened){
        if(action==GLFW_PRESS || (action==GLFW_REPEAT && (key==GLFW_KEY_UP || key==GLFW_KEY_DOWN ||
           key==GLFW_KEY_BACKSPACE)))map.key(key,mods);
        return;
    }
    if(action!=GLFW_PRESS)return;
    // 仅响应按下边沿，长按、操作系统重复按键和空中再次按下都不会触发连跳。
    if(key==GLFW_KEY_SPACE && (s.avatar || s.groundFollow)) {
        s.motion.requestJump();
        return;
    }
    if(key==GLFW_KEY_TAB){map.toggleClean();return;}
    if(key==GLFW_KEY_ESCAPE){
        if(map.hud.hidden){map.toggleClean();return;}
        if(map.hud.expanded){map.closeTime();return;}
        glfwSetWindowShouldClose(window,GLFW_TRUE);
    }
    if(key==GLFW_KEY_M && !(mods&(GLFW_MOD_ALT|GLFW_MOD_CONTROL))){map.open(true);return;}
    if(key==GLFW_KEY_N && (mods&GLFW_MOD_CONTROL)){
        togglePlaceNames(s);
    }
    if(key==GLFW_KEY_F4 && (mods&GLFW_MOD_CONTROL))s.kaifengDoorOpen=!s.kaifengDoorOpen;
    const bool leave=(key==GLFW_KEY_F6 && (mods&GLFW_MOD_SHIFT) && !(mods&GLFW_MOD_CONTROL)) ||
        (key==GLFW_KEY_J && (mods&GLFW_MOD_SHIFT)) || key==GLFW_KEY_Q || key==GLFW_KEY_E;
    if(leave && (s.avatar||s.groundFollow)){
        if(s.motion.airborne) s.position.y=s.motion.support+AvatarMotion::eyeHeight();
        s.motion=AvatarMotion{};
        s.avatarPlaced=false;
    }
    if(key==GLFW_KEY_F6){
        if(mods&GLFW_MOD_CONTROL)s.swansActive=!s.swansActive;
        else if(mods&GLFW_MOD_SHIFT){
            s.swanFollow=!s.swanFollow;
            s.avatar=s.groundFollow=s.busFollow=false;
        }
    }
    if(key==GLFW_KEY_F10 && s.lideAvailable &&
       (mods&(GLFW_MOD_CONTROL|GLFW_MOD_ALT))==(GLFW_MOD_CONTROL|GLFW_MOD_ALT)){
        s.lideLowered=!s.lideLowered;
        s.lideAngle=s.lideLowered?s.lideMaxAngle:0.f;
    }
    if(key==GLFW_KEY_T){
        if(mods&GLFW_MOD_CONTROL)setCameraMode(s,s.avatar?0:2);
        else if(mods&GLFW_MOD_SHIFT)setCameraMode(s,s.groundFollow?0:1);
        else s.shadows=!s.shadows;
    }
    if (key == GLFW_KEY_J && (mods & GLFW_MOD_SHIFT)) {
        s.busFollow = !s.busFollow;
        s.avatar = false;
        s.groundFollow = false;
        s.swanFollow = false;
        std::cout << (s.busFollow ? u8"跟随小巴已开启；移动或拖动鼠标退出。\n" : u8"已退出小巴跟随视角。\n");
    } else if (key == GLFW_KEY_L && (mods & GLFW_MOD_SHIFT)) {
        s.busAuto = !s.busAuto;
        std::cout << (s.busAuto ? u8"小巴自动前进已开启。\n" : u8"小巴自动前进已暂停。\n");
    } else if (key == GLFW_KEY_J || key == GLFW_KEY_L) s.busAuto=false;
    if (key == GLFW_KEY_W || key == GLFW_KEY_A || key == GLFW_KEY_S || key == GLFW_KEY_D ||
        key == GLFW_KEY_Q || key == GLFW_KEY_E) { s.busFollow=false; s.swanFollow=false; }
    if ((s.groundFollow || s.avatar) && (key == GLFW_KEY_Q || key == GLFW_KEY_E)) {
        s.groundFollow = false;
        s.avatar = false;
        std::cout << u8"已恢复自由飞行。\n";
    }
    if(key==GLFW_KEY_R)map.reset();
    if(key==GLFW_KEY_H)printHelp();
}
void mouseButton(GLFWwindow* window,int button,int action,int) {
    if(button!=GLFW_MOUSE_BUTTON_LEFT)return;
    auto& map=navigation(window);State& s=map.state;
    // 以已经分发的鼠标事件命中，避免在一帧内快速移动时误用后续的系统指针位置。
    const double x=map.mouse.x*map.unit,y=map.mouse.y*map.unit;
    if(map.click(action==GLFW_PRESS)){s.dragging=false;return;}
    s.dragging=action==GLFW_PRESS;
    if(s.dragging){s.busFollow=false;s.swanFollow=false;}
    s.lastX=x;s.lastY=y;
}
void cursorPosition(GLFWwindow* window,double x,double y) {
    auto& map=navigation(window);State& s=map.state;
    map.motion(x,y);
    if(map.opened || map.down)return;
    if (s.dragging) {
        s.yaw += static_cast<float>(x - s.lastX) * .22f;
        s.pitch = glm::clamp(s.pitch - static_cast<float>(y - s.lastY) * .22f, -88.0f, 88.0f);
    }
    s.lastX = x; s.lastY = y;
}
void scrollCallback(GLFWwindow* window, double, double y) {
    auto& map=navigation(window);State& s=map.state;
    if(map.opened || (!s.dragging && map.overDial(map.mouse))){map.wheel(float(y));return;}
    if(!s.dragging && (map.hover==nav::Hud::Clock || map.hover==nav::Hud::Track)){
        map.hud.clockWheel(s.clock,float(y));return;
    }
    if(map.hud.expanded && map.hud.popover().has(map.mouse))return;
    if (s.avatar) s.avatarDistance=glm::clamp(s.avatarDistance*std::pow(.87f,static_cast<float>(y)),2.5f,8.0f);
    else s.speed = glm::clamp(s.speed * (y > 0 ? 1.25f : .8f), 3.0f, 450.0f);
}
