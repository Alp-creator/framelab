package com.alp.framelab;
import java.util.Arrays;
public final class CinemaSpecTest {
    static int tests;
    static void check(boolean yes,String name){tests++;if(!yes)throw new AssertionError(name);}
    static void size(CinemaSpec spec,int w,int h){
        check(spec.outW==w&&spec.outH==h,"expected "+w+"x"+h+" got "+spec.outW+"x"+spec.outH);
        check(spec.direct||(spec.outW%8==0&&spec.outH%4==0),"packed readback");
    }
    public static void main(String[] args){
        CinemaSpec hd=new CinemaSpec(1920,1080,0,1,1,23.976,false);
        size(hd,3840,2160);
        check(!hd.direct,"SDR route");
        check(Arrays.equals(hd.fit(2944,1840),new int[]{2944,1656}),"letterbox");
        size(new CinemaSpec(1280,720,0,1,1,24,false),3840,2160);
        size(new CinemaSpec(1920,800,0,1,1,24,false),3840,1600);
        size(new CinemaSpec(640,480,0,1,1,25,false),2880,2160);
        size(new CinemaSpec(720,576,0,64,45,24,false),3840,2160);
        size(new CinemaSpec(1920,1080,90,1,1,30,false),2160,3840);
        check(new CinemaSpec(1920,1080,0,1,1,24,true).direct,"HDR");
        check(new CinemaSpec(2560,1440,0,1,1,60,false).direct,"1440p");
        check(new CinemaSpec(3840,2160,0,1,1,24,false).direct,"UHD");
        check(CinemaSpec.time(3661000).equals("1:01:01"),"clock");
        check(CinemaSpec.time(-1).equals("00:00"),"negative clock");
        check(CinemaSpec.clamp(-5000,12000)==0&&CinemaSpec.clamp(Long.MAX_VALUE,12000)==12000,"seek bounds");
        CinemaSpec.Budget b=new CinemaSpec.Budget();
        b.sample(2000,true,40,41.7,0,40,0);
        check(!b.paused(2000),"isolated slow window");
        b.sample(4000,true,40,41.7,0,40,0);
        check(b.paused(4100)&&!b.paused(19000),"overload and retry");
        b.sample(20000,false,10,41.7,0,40,3);
        check(b.paused(49000)&&!b.paused(50000),"thermal");
        b.sample(51000,true,9,41.7,5,35,0);
        b.sample(53000,true,9,41.7,5,35,0);
        check(b.paused(54000),"dropped frame guard");
        System.out.println("CinemaSpec: "+tests+" checks passed");
    }
}
