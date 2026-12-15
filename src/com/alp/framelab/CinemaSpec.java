package com.alp.framelab;

import java.util.Locale;

/** Layout and rate policy. No platform dependencies so these are also tested on a host JVM. */
final class CinemaSpec {
    static final int AUTO=0, GPU=1, ORIGINAL=2, SPLIT=3;
    final int srcW,srcH,outW,outH;
    final double aspect,fps;
    final boolean direct,hdr;

    CinemaSpec(int width,int height,int rotation,int sarW,int sarH,double rate,boolean hdr){
        if(width<=0||height<=0||width>65536||height>65536)throw new IllegalArgumentException("Geçersiz video boyutu");
        boolean rotate=rotation==90||rotation==270;
        srcW=rotate?height:width;
        srcH=rotate?width:height;
        double pixel=(sarW>0&&sarH>0)?(double)sarW/sarH:1;
        double ratio=width*pixel/height;
        aspect=rotate?1.0/ratio:ratio;
        if(aspect<0.05||aspect>20)throw new IllegalArgumentException("Geçersiz görüntü oranı");
        fps=rate>=5&&rate<=240?rate:0;
        this.hdr=hdr;
        // Avoid reducing an already large video to 1080p for the x2 model.
        direct=hdr||Math.max(srcW,srcH)>1920||Math.min(srcW,srcH)>1088;
        int maxW=aspect>=1?3840:2160, maxH=aspect>=1?2160:3840;
        double w=Math.min(maxW,maxH*aspect),h=Math.min(maxH,maxW/aspect);
        // One RGBA readback pixel packs four horizontal luma samples.
        outW=direct?srcW:Math.min(maxW,8*(int)Math.round(w/8));
        outH=direct?srcH:Math.min(maxH,4*(int)Math.round(h/4));
    }

    int[] fit(int w,int h){
        return new int[]{Math.max(1,Math.min(w,(int)Math.round(h*aspect))),
                         Math.max(1,Math.min(h,(int)Math.round(w/aspect)))};
    }

    static int clamp(long ms,int duration){
        return (int)Math.min(Math.max(0L,ms),Math.max(0,duration));
    }
    static String time(int ms){
        int sec=Math.max(0,ms)/1000;
        return sec<3600?String.format(Locale.US,"%02d:%02d",sec/60,sec%60)
            :String.format(Locale.US,"%d:%02d:%02d",sec/3600,sec/60%60,sec%60);
    }

    // Count consecutive overloaded intervals, not isolated seek / decoder stalls.
    static final class Budget {
        long restUntil;
        int overloaded;
        boolean paused(long now){return now<restUntil;}
        void sample(long now,boolean ai,double workloadMs,double intervalMs,int missed,int frames,int heat){
            if(heat>=3){
                restUntil=now+30000; overloaded=0;
            }else if(!ai||frames<5){
                overloaded=0;
            }else if(workloadMs>intervalMs*0.92||missed>frames/10){
                if(++overloaded>=2){restUntil=now+15000; overloaded=0;}
            }else overloaded=0;
        }
    }
}
