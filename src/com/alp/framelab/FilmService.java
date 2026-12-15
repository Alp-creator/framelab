package com.alp.framelab;

import android.app.*;
import android.content.*;
import android.content.pm.ServiceInfo;
import android.net.Uri;
import android.os.*;
import android.provider.DocumentsContract;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/**
 * Film mode: converts one video file into a 2x MP4 in the background (foreground service with a partial
 * wake lock, so the screen can be off). The work itself happens in native/film.h; this class creates the
 * output files in the chosen folder, shows the progress and pauses briefly when the tablet gets too hot.
 */
public class FilmService extends Service {
    static final String STOP="stop";
    static volatile boolean running=false;
    static volatile String state="";    // one-line status for FilmActivity
    static volatile String report="";   // the native report of the last job
    static volatile double fraction=0;  // 0..1
    private volatile long job=0;
    private PowerManager.WakeLock wake;
    private NotificationManager nm;
    private long lastNotify=0,startedAt=0;

    @Override public IBinder onBind(Intent i){return null;}

    @Override public int onStartCommand(Intent i,int flags,int id){
        if(i!=null&&STOP.equals(i.getAction())){long j=job;if(j!=0){NativeEngine.filmCancel(j);state="Stopping… the file stays playable up to this point.";}return START_NOT_STICKY;}
        if(i==null||running)return START_NOT_STICKY;
        Uri input=i.getParcelableExtra("input",Uri.class),folder=i.getParcelableExtra("folder",Uri.class);
        // Test hook (debuggable builds, see MainActivity): plain files in the app's own folder, no pickers.
        final String inputPath=i.getStringExtra("inputPath"),outputDir=i.getStringExtra("outputDir");
        if((input==null||folder==null)&&(inputPath==null||outputDir==null)){stopSelf();return START_NOT_STICKY;}
        running=true;fraction=0;report="";state="Preparing the network on the NPU…";
        nm=getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("film","FrameLab film conversion",NotificationManager.IMPORTANCE_LOW));
        int type=Build.VERSION.SDK_INT>=35?ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING:ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC;
        startForeground(9,notification(state,0,true),type);
        wake=getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"FrameLab:film");
        wake.acquire(8*3600*1000L);
        final String name=i.getStringExtra("name"),model=i.getStringExtra("model");
        final double start=i.getDoubleExtra("start",0),seconds=i.getDoubleExtra("seconds",0);
        final boolean plain=i.getBooleanExtra("plain",false);
        new Thread(()->work(input,folder,inputPath,outputDir,name==null?"video":name,start,seconds,model==null?"":model,plain),"FrameLab-film").start();
        return START_NOT_STICKY;
    }

    private void work(Uri input,Uri folder,String inputPath,String outputDir,String name,double start,double seconds,String model,boolean plain){
        String result;boolean ok=false;Uri out=null;java.io.File outFile=null;
        final ContentResolver cr=getContentResolver();
        try{
            final boolean files=inputPath!=null&&outputDir!=null;
            final Uri dir=files?null:DocumentsContract.buildDocumentUriUsingTree(folder,DocumentsContract.getTreeDocumentId(folder));
            final String base=baseName(name)+(plain?"-2x-bilinear":"-4k")+(seconds>0?"-sample":"");
            ParcelFileDescriptor in,o;
            if(files){
                outFile=new java.io.File(outputDir,base+".mp4");
                in=ParcelFileDescriptor.open(new java.io.File(inputPath),ParcelFileDescriptor.MODE_READ_ONLY);
                o=ParcelFileDescriptor.open(outFile,ParcelFileDescriptor.MODE_READ_WRITE|ParcelFileDescriptor.MODE_CREATE|ParcelFileDescriptor.MODE_TRUNCATE);
            }else{
                out=DocumentsContract.createDocument(cr,dir,"video/mp4",base+".mp4");
                if(out==null)throw new IllegalStateException("Cannot create the output file in the chosen folder.");
                in=cr.openFileDescriptor(input,"r");o=cr.openFileDescriptor(out,"rw");
            }
            if(in==null||o==null)throw new IllegalStateException("Cannot open the video or the output file.");
            job=NativeEngine.filmCreate();startedAt=SystemClock.elapsedRealtime();
            report=NativeEngine.filmTranscode(job,in.detachFd(),o.detachFd(),start,seconds,model,plain,0,getCodeCacheDir().getPath(),new NativeEngine.FilmListener(){
                @Override public void progress(long frames,double position,double length,double fps,double npuMs){onProgress(position,length,fps,npuMs);}
                @Override public int openSubtitle(String language,int number){
                    final String srt=base+"."+language+(number>1?"."+number:"")+".srt";
                    try{
                        if(files)return ParcelFileDescriptor.open(new java.io.File(outputDir,srt),ParcelFileDescriptor.MODE_WRITE_ONLY|ParcelFileDescriptor.MODE_CREATE|ParcelFileDescriptor.MODE_TRUNCATE).detachFd();
                        Uri s=DocumentsContract.createDocument(cr,dir,"application/x-subrip",srt);
                        if(s==null)return -1;
                        ParcelFileDescriptor p=cr.openFileDescriptor(s,"w");return p==null?-1:p.detachFd();
                    }catch(Exception e){android.util.Log.w("FrameLab","subtitle file",e);return -1;}
                }
            });
            ok=true;result=(report.contains("stopped early")?"Stopped: ":"Done: ")+base+".mp4 · "+summary(report);
        }catch(Throwable e){
            android.util.Log.e("FrameLab","film conversion failed",e);
            String m=String.valueOf(e.getMessage());report=m;result="Failed: "+m.split("\n")[0];
            if(fraction==0){
                if(out!=null)try{DocumentsContract.deleteDocument(cr,out);}catch(Exception ignored){}
                if(outFile!=null)outFile.delete();
            }
        }finally{
            long j=job;job=0;if(j!=0)NativeEngine.filmDestroy(j);
        }
        android.util.Log.i("FrameLab","film: "+result+"\n"+report);
        try(FileOutputStream f=openFileOutput("film-report.txt",MODE_PRIVATE)){f.write(report.getBytes(StandardCharsets.UTF_8));}catch(Exception ignored){}
        if(ok&&!report.contains("stopped early"))fraction=1;
        state=result;running=false;
        nm.notify(10,notification(result,-1,false)); // its own id: stays after the service has stopped
        stopForeground(STOP_FOREGROUND_REMOVE);
        if(wake!=null&&wake.isHeld())wake.release();
        stopSelf();
    }

    /** Called about once a second from the encoding thread. Too hot: pause the pipeline in short steps. */
    private void onProgress(double position,double length,double fps,double npuMs){
        fraction=length>0?Math.min(1,position/length):0;
        double elapsed=(SystemClock.elapsedRealtime()-startedAt)/1000.0,rate=position/Math.max(1e-3,elapsed);
        int thermal=getSystemService(PowerManager.class).getCurrentThermalStatus();
        boolean hot=thermal>=PowerManager.THERMAL_STATUS_SEVERE;
        state=String.format(Locale.US,"%.1f%% · %s of %s · %.0f fps · NPU %.1f ms · %s left%s",100*fraction,time(position),time(length),fps,npuMs,
            rate>0?time((length-position)/rate):"--",hot?" · cooling down":"");
        long now=SystemClock.elapsedRealtime();
        if(now-lastNotify>5000){lastNotify=now;nm.notify(9,notification(state,(int)(100*fraction),true));}
        if(hot)SystemClock.sleep(thermal>=PowerManager.THERMAL_STATUS_CRITICAL?4000:1500);
    }

    private Notification notification(String text,int percent,boolean ongoing){
        PendingIntent open=PendingIntent.getActivity(this,3,new Intent(this,FilmActivity.class),PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder b=new Notification.Builder(this,"film").setSmallIcon(android.R.drawable.ic_menu_upload)
            .setContentTitle(ongoing?"FrameLab · converting to 4K":"FrameLab · 4K conversion").setContentText(text)
            .setStyle(new Notification.BigTextStyle().bigText(text)).setContentIntent(open).setOngoing(ongoing).setOnlyAlertOnce(true);
        if(ongoing){
            b.setProgress(100,Math.max(0,percent),false);
            PendingIntent stop=PendingIntent.getService(this,4,new Intent(this,FilmService.class).setAction(STOP),PendingIntent.FLAG_IMMUTABLE);
            b.addAction(new Notification.Action.Builder(null,"Stop",stop).build());
        }
        return b.build();
    }

    @Override public void onTimeout(int startId,int foregroundServiceType){long j=job;if(j!=0)NativeEngine.filmCancel(j);} // Android 15+ time limit
    @Override public void onDestroy(){long j=job;if(j!=0)NativeEngine.filmCancel(j);super.onDestroy();}

    static String baseName(String name){
        int dot=name.lastIndexOf('.');String b=dot>0?name.substring(0,dot):name;
        return b.replaceAll("[\\\\/:*?\"<>|]","_").trim();
    }
    static String time(double s){
        if(!(s>=0)||s>1e7)return "--";long t=Math.round(s);
        return t>=3600?String.format(Locale.US,"%d:%02d:%02d",t/3600,t/60%60,t%60):String.format(Locale.US,"%d:%02d",t/60,t%60);
    }
    /** The "frames: …" line of the native report. */
    static String summary(String report){
        for(String line:report.split("\n"))if(line.startsWith("frames:"))return line.substring(8);
        return "";
    }
}
