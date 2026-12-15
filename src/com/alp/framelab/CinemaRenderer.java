package com.alp.framelab;

import android.content.Context;
import android.graphics.SurfaceTexture;
import android.opengl.*;
import android.os.*;
import android.util.Log;
import android.view.Surface;
import java.io.InputStream;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import static android.opengl.GLES20.*;
import static android.opengl.GLES11Ext.GL_TEXTURE_EXTERNAL_OES;
import static android.opengl.EGL14.*;

/**
 * The decoder writes to one external texture. Only packed luma and the four
 * residual phases cross the NPU boundary. Compose directly into the UHD
 * SurfaceView buffer, so there is no second 4K texture, encoder or disk cache.
 * All GL and NativeEngine objects belong to the render looper.
 */
final class CinemaRenderer {
    interface Events {
        void ready(Surface decoder);
        void report(String info);
        void failed();
    }
    static final String TAG="FrameCinema";
    final Context ctx;
    final CinemaSpec spec;
    final Events events;
    final PowerManager power;
    final HandlerThread thread=new HandlerThread("FrameLab-Cinema",android.os.Process.THREAD_PRIORITY_DISPLAY);
    final Handler worker;
    final Handler ui=new Handler(Looper.getMainLooper());
    final CinemaSpec.Budget budget=new CinemaSpec.Budget();
    final FloatBuffer quad=ByteBuffer.allocateDirect(32).order(ByteOrder.nativeOrder()).asFloatBuffer();
    final float[] transform=new float[16];
    final int[] id=new int[1];
    EGLDisplay display=EGL_NO_DISPLAY;
    EGLContext context=EGL_NO_CONTEXT;
    EGLSurface window=EGL_NO_SURFACE;
    SurfaceTexture input;
    Surface decoder;
    int oes,lumaTex,detailTex,fbo,luma,show,w,h,lowW,lowH;
    int mode,heat,backend=-1;
    boolean haveFrame,queued,failed;
    volatile boolean closed;
    long network,epoch;
    int frames,missed,pending,aiFrames;
    double elapsed,npuTime;
    ByteBuffer in,out;
    String chip="";
    CinemaRenderer(Context context,CinemaSpec spec,Surface windowSurface,int mode,Events events){
        ctx=context.getApplicationContext();this.spec=spec;this.mode=mode;this.events=events;
        power=ctx.getSystemService(PowerManager.class);
        thread.start();
        worker=new Handler(thread.getLooper());
        worker.post(()->{
            if(closed)return;
            try{init(windowSurface);}
            catch(Exception|LinkageError e){error(e);}
        });
    }

    void init(Surface surface)throws Exception{
        display=eglGetDisplay(EGL_DEFAULT_DISPLAY);
        int[] version=new int[2],count=new int[1];
        if(display==EGL_NO_DISPLAY||!eglInitialize(display,version,0,version,1))throw new IllegalStateException("eglInitialize");
        EGLConfig[] config=new EGLConfig[1];
        int[] attr={EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,EGL_BLUE_SIZE,8,EGL_SURFACE_TYPE,EGL_WINDOW_BIT,EGL_RENDERABLE_TYPE,0x40,EGL_NONE};
        if(!eglChooseConfig(display,attr,0,config,0,1,count,0)||count[0]==0)throw new IllegalStateException("eglChooseConfig");
        context=eglCreateContext(display,config[0],EGL_NO_CONTEXT,new int[]{EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE},0);
        window=eglCreateWindowSurface(display,config[0],surface,new int[]{EGL_NONE},0);
        if(context==EGL_NO_CONTEXT||window==EGL_NO_SURFACE||!eglMakeCurrent(display,window,window,context))
            throw new IllegalStateException("EGL window "+eglGetError());
        eglSwapInterval(display,1);
        eglQuerySurface(display,window,EGL_WIDTH,id,0);w=id[0];
        eglQuerySurface(display,window,EGL_HEIGHT,id,0);h=id[0];
        if(w!=spec.outW||h!=spec.outH)throw new IllegalStateException("Unexpected output "+w+"x"+h);
        lowW=w/2;lowH=h/2;
        quad.put(new float[]{-1,-1,1,-1,-1,1,1,1}).position(0);
        glDisable(GL_DITHER);
        luma=program(R.raw.cinema_luma);
        show=program(R.raw.cinema_show);
        glActiveTexture(GL_TEXTURE0);
        oes=texture(GL_TEXTURE_EXTERNAL_OES,0,0,GL_LINEAR);
        input=new SurfaceTexture(oes);
        input.setDefaultBufferSize(spec.srcW,spec.srcH);
        decoder=new Surface(input);
        glActiveTexture(GL_TEXTURE1);
        lumaTex=texture(GL_TEXTURE_2D,lowW/4,lowH,GL_NEAREST);
        glGenFramebuffers(1,id,0);fbo=id[0];
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,lumaTex,0);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)throw new IllegalStateException("Luma FBO");
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        detailTex=texture(GL_TEXTURE_2D,lowW,lowH,GL_NEAREST);
        glUseProgram(luma);
        glUniform1i(glGetUniformLocation(luma,"video"),0);
        glUniform2f(glGetUniformLocation(luma,"invLR"),1f/lowW,1f/lowH);
        glUseProgram(show);
        glUniform1i(glGetUniformLocation(show,"video"),0);
        glUniform1i(glGetUniformLocation(show,"detail"),1);
        glUniform2f(glGetUniformLocation(show,"lr"),lowW,lowH);
        glUniform2f(glGetUniformLocation(show,"source"),spec.srcW,spec.srcH);
        glActiveTexture(GL_TEXTURE0);
        checkGl();
        heat=power.getCurrentThermalStatus();
        if(closed)return;
        try{
            network=NativeEngine.createSr(lowW,lowH,ctx.getCodeCacheDir().getPath(),spec.fps>40?9:17,-1);
            in=NativeEngine.srInput(network);out=NativeEngine.srOutput(network);
            chip=NativeEngine.srInfo(network).split("\n")[0];
            if(in==null||out==null||in.capacity()!=lowW*lowH||out.capacity()!=lowW*lowH*4)throw new IllegalStateException("SR memory");
        }catch(RuntimeException|LinkageError e){
            Log.w(TAG,"NPU unavailable. GPU active.",e);
            releaseNetwork();
        }
        if(closed)return;
        Log.i(TAG,"READY input="+spec.srcW+"x"+spec.srcH+" surface="+w+"x"+h+" accelerator="+(network!=0?chip:"GPU"));
        input.setOnFrameAvailableListener(st->{
            if(closed||failed)return;
            ++pending;
            if(queued)return;
            queued=true;
            worker.post(()->{
                queued=false;
                if(closed||failed)return;
                missed+=Math.max(0,pending-1);pending=0;
                try{
                    glActiveTexture(GL_TEXTURE0);
                    input.updateTexImage();
                    input.getTransformMatrix(transform);
                    haveFrame=true;
                    render(true);
                }catch(RuntimeException|LinkageError e){error(e);}
            });
        },worker);
        ui.post(()->{if(!closed)events.ready(decoder);});
    }

    void mode(int newMode){
        worker.post(()->{
            if(closed||failed)return;
            mode=newMode;resetStats();
            if(haveFrame)try{render(false);}catch(RuntimeException|LinkageError e){error(e);}
        });
    }
    void resetStats(){epoch=0;frames=missed=aiFrames=0;elapsed=npuTime=0;}
    void discontinuity(){worker.post(this::resetStats);}

    void render(boolean fresh){
        long now=SystemClock.elapsedRealtime(),start=System.nanoTime();
        if(epoch==0)epoch=now;
        boolean ai=(mode==CinemaSpec.AUTO||mode==CinemaSpec.SPLIT)&&network!=0
            &&!budget.paused(now)&&heat<PowerManager.THERMAL_STATUS_SEVERE;
        double npuMs=0;
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES,oes);
        if(ai){
            glBindFramebuffer(GL_FRAMEBUFFER,fbo);
            glViewport(0,0,lowW/4,lowH);
            glUseProgram(luma);
            draw(luma);
            in.position(0);
            glReadPixels(0,0,lowW/4,lowH,GL_RGBA,GL_UNSIGNED_BYTE,in);
            checkGl();
            try{
                npuMs=NativeEngine.srRun(network);
                glActiveTexture(GL_TEXTURE1);
                glBindTexture(GL_TEXTURE_2D,detailTex);
                out.position(0);
                glTexSubImage2D(GL_TEXTURE_2D,0,0,0,lowW,lowH,GL_RGBA,GL_UNSIGNED_BYTE,out);
                glActiveTexture(GL_TEXTURE0);
            }catch(RuntimeException e){
                Log.w(TAG,"NPU pass failed. Switching to GPU.",e);
                releaseNetwork();ai=false;
            }
        }
        int next=mode==CinemaSpec.ORIGINAL||heat>=PowerManager.THERMAL_STATUS_CRITICAL?0:ai?2:1;
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glViewport(0,0,w,h);
        glUseProgram(show);
        glUniform1f(glGetUniformLocation(show,"mode"),next);
        glUniform1f(glGetUniformLocation(show,"split"),mode==CinemaSpec.SPLIT&&next!=0?.5f:-1f);
        draw(show);
        checkGl();
        if(closed)return;
        if(!eglSwapBuffers(display,window))throw new IllegalStateException("eglSwapBuffers "+eglGetError());
        String name=next==2?"NPU + GPU":next==1?"GPU":"Orijinal";
        if(next!=backend||!fresh){
            backend=next;
            status(name+"   ·   "+w+" × "+h);
        }
        if(!fresh)return;
        frames++;
        if(ai){aiFrames++;npuTime+=npuMs;}
        elapsed+=(System.nanoTime()-start)/1e6;
        if(now-epoch>=1500){
            heat=power.getCurrentThermalStatus();
            double fps=(frames-1)*1000.0/(now-epoch);
            double avg=elapsed/frames,ms=aiFrames==0?0:npuTime/aiFrames;
            double interval=spec.fps>0?1000/spec.fps:1000/Math.max(24,fps);
            budget.sample(now,aiFrames>0,avg,interval,missed,frames,heat);
            String hint=heat>=3?"   ·   Isı koruması":network!=0&&budget.paused(now)?"   ·   Akıcı mod":"";
            status(String.format(Locale.US,"%s   ·   %d × %d   ·   %.1f fps",name,w,h,fps)
                +(aiFrames==0?"":String.format(Locale.US,"   ·   NPU %.1f ms",ms))+hint);
            Log.i(TAG,String.format(Locale.US,"SAMPLE backend=%d output=%dx%d fps=%.2f drawMs=%.2f npuMs=%.2f frames=%d aiFrames=%d coalesced=%d thermal=%d",next,w,h,fps,avg,ms,frames,aiFrames,missed,heat));
            resetStats();
        }
    }

    void status(String s){ui.post(()->{if(!closed)events.report(s);});}
    void error(Throwable e){
        if(closed||failed)return;
        failed=true;
        Log.e(TAG,"Render failure",e);
        ui.post(()->{if(!closed)events.failed();});
    }
    static void checkGl(){
        int e=glGetError();
        if(e!=GL_NO_ERROR)throw new IllegalStateException("GL error "+e);
    }
    int texture(int type,int width,int height,int filter){
        glGenTextures(1,id,0);int tex=id[0];
        glBindTexture(type,tex);
        glTexParameteri(type,GL_TEXTURE_MIN_FILTER,filter);
        glTexParameteri(type,GL_TEXTURE_MAG_FILTER,filter);
        glTexParameteri(type,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(type,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        if(type==GL_TEXTURE_2D)glTexImage2D(type,0,GL_RGBA,width,height,0,GL_RGBA,GL_UNSIGNED_BYTE,null);
        return tex;
    }
    int shader(int kind,int res)throws Exception{
        int shader=glCreateShader(kind);
        try(InputStream r=ctx.getResources().openRawResource(res)){
            glShaderSource(shader,new String(r.readAllBytes(),StandardCharsets.UTF_8));
        }
        glCompileShader(shader);
        glGetShaderiv(shader,GL_COMPILE_STATUS,id,0);
        if(id[0]==0)throw new IllegalStateException(glGetShaderInfoLog(shader));
        return shader;
    }
    int program(int frag)throws Exception{
        int vs=shader(GL_VERTEX_SHADER,R.raw.cinema_vertex),fs=shader(GL_FRAGMENT_SHADER,frag);
        int p=glCreateProgram();
        glAttachShader(p,vs);glAttachShader(p,fs);
        glBindAttribLocation(p,0,"p");
        glLinkProgram(p);
        glDeleteShader(vs);glDeleteShader(fs);
        glGetProgramiv(p,GL_LINK_STATUS,id,0);
        if(id[0]==0)throw new IllegalStateException(glGetProgramInfoLog(p));
        return p;
    }
    void draw(int program){
        glUniformMatrix4fv(glGetUniformLocation(program,"transform"),1,false,transform,0);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0,2,GL_FLOAT,false,0,quad);
        glDrawArrays(GL_TRIANGLE_STRIP,0,4);
    }
    void releaseNetwork(){
        if(network!=0)NativeEngine.destroySr(network);
        network=0;in=out=null;
    }
    void close(){
        if(closed)return;
        closed=true;
        worker.post(()->{
            try{
                if(decoder!=null)decoder.release();
                if(input!=null){input.setOnFrameAvailableListener(null);input.release();}
                releaseNetwork();
                if(display!=EGL_NO_DISPLAY){
                    eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
                    if(window!=EGL_NO_SURFACE)eglDestroySurface(display,window);
                    if(context!=EGL_NO_CONTEXT)eglDestroyContext(display,context);
                    eglTerminate(display);
                    eglReleaseThread();
                }
            }finally{thread.quit();}
        });
    }
}
