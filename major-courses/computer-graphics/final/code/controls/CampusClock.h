#pragma once
// 校园模拟时钟独立于水波和人物的时间。只在漫游时推进，切换地图、暂停后不会追赶系统钟。
struct CampusClock {
    enum Preset { Day=0, Sunset=1, Night=2, Dawn=3 };
    float hour=13.f;
    int mode=Day;
    bool playing=false,dragging=false;
    int speed=1;
    float from=13.f,delta=0.f,elapsed=0.f,duration=0.f;

    static float wrap(float x){return x-24.f*std::floor(x/24.f);}
    static float presetHour(int i){return i==Dawn?6.5f:i==Sunset?18.f:i==Night?21.f:13.f;}
    static int period(float h){
        if(h<5.25f || h>=19.5f)return Night;
        if(h<8.5f)return Dawn;
        return h<16.75f?Day:Sunset;
    }
    static const char* name(int i){
        return i==Dawn?u8"清晨":i==Sunset?u8"夕照":i==Night?u8"夜景":u8"日间";
    }
    static float parse(const std::string& s){
        auto digit=[](char c){return c>='0'&&c<='9';};
        if(s.size()!=5 || !digit(s[0]) || !digit(s[1]) || s[2]!=':' || !digit(s[3]) || !digit(s[4]))
            throw std::runtime_error("--time expects HH:MM");
        int h=(s[0]-'0')*10+s[1]-'0',m=(s[3]-'0')*10+s[4]-'0';
        if(h>23 || m>59)throw std::runtime_error("--time outside 00:00 to 23:59");
        return h+m/60.f;
    }
    std::string text()const{
        int m=std::min(1439,int(hour*60.f+.001f));
        std::string s="00:00";
        s[0]+=m/600;s[1]+=m/60%10;s[3]+=m/10%6;s[4]+=m%10;
        return s;
    }
    bool moving()const{return playing||dragging||duration>0;}
    void set(float h){
        hour=wrap(h);mode=period(hour);playing=false;
        duration=elapsed=0.f;
    }
    void preset(int i,bool smooth=false){
        const float target=presetHour(i);
        const float jump=std::remainder(target-hour,24.f);
        dragging=playing=false;
        if(!smooth || std::abs(jump)<.01f){set(target);return;}
        mode=i;from=hour;delta=jump;elapsed=0;
        duration=.46f+.055f*std::abs(delta);
    }
    void toggle(){
        duration=0;mode=period(hour);playing=!playing;
    }
    void tick(float seconds){
        if(seconds<=0 || dragging)return;
        if(duration>0){
            elapsed+=seconds;
            if(elapsed>=duration){set(presetHour(mode));return;}
            hour=wrap(from+delta*glm::smoothstep(0.f,duration,elapsed));
        }else if(playing){
            // 正常速度两分钟一昼夜，可加速到两倍或四倍。
            hour=wrap(hour+seconds*.20f*speed);
            mode=period(hour);
        }
    }
    // 大范围静态深度与六面反射在拖动期间分档更新。停下时按精确时间刷新一次。
    int cacheKey(int minutes)const{
        return moving()?100000+int(hour*60.f/minutes):int(std::round(hour*3600.f));
    }
};
