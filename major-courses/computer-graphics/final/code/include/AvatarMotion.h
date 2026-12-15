#pragma once
// 以脚底为运动参考点。support 记录当前可站立层，腾空时眼高不用于选楼层。
struct AvatarMotion {
    glm::vec2 velocity{0};
    float support=0, takeoff=0, launchSpeed=0, flightTime=0, landingTime=1;
    float runBlend=0, jumpPhase=0, peakLift=0;
    float hintAge=0,bank=0;
    unsigned jumpCount=0;
    int lead=0;
    bool requested=false, airborne=false;

    static constexpr float walkSpeed() { return 2.5f; }
    static constexpr float runSpeed() { return 6.5f; }
    static constexpr float walkStride() { return 1.56f; }
    static constexpr float runStride() { return 3.54f; }
    static constexpr float eyeHeight() { return 1.8f; }
    static constexpr float gravity() { return 9.81f; }
    static constexpr float jumpSpeed() { return 3.7f; }
    static constexpr float recovery() { return .18f; }
    float flightHeight(float t) const {
        return takeoff + (launchSpeed-.5f*gravity()*t)*t;
    }
    float verticalSpeed() const { return airborne ? launchSpeed-gravity()*flightTime : 0.f; }
    // 根据当前台阶高度预估落脚时刻，跑跳衔接也适用于落点高于或低于起跳点的情况。
    float untilLanding() const {
        if (!airborne) return 0.f;
        const float down=std::sqrt(std::max(0.f,launchSpeed*launchSpeed+2.f*gravity()*(takeoff-support)));
        return std::max(0.f,(launchSpeed+down)/gravity()-flightTime);
    }
    void requestJump() {
        if (!airborne) requested=true;
    }
};
