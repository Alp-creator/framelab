package com.alp.framelab;

import android.app.*;
import android.content.*;
import android.database.Cursor;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.media.*;
import android.net.Uri;
import android.os.*;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.util.Log;
import android.view.*;
import android.widget.*;
import java.util.*;
import static com.alp.framelab.CinemaHome.*;
import static com.alp.framelab.CinemaSpec.*;

/** A local movie player. MediaPlayer owns the clock, audio track and decoding. */
public final class CinemaActivity extends Activity implements SurfaceHolder.Callback {
    final Handler main=new Handler(Looper.getMainLooper());
    final AudioAttributes audio=new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE).build();
    final String[] choices={"Otomatik","GPU","Orijinal","Karşılaştır"};
    FrameLayout root,controls;
    SurfaceView output;
    TextView title,stats,clock,notice,subtitle;
    Button play,quality,tracks;
    SeekBar seek;
    Uri source;
    String name;
    SharedPreferences prefs;
    CinemaSpec spec;
    CinemaRenderer renderer;
    MediaPlayer player;
    AudioManager sound;
    AudioFocusRequest focus;
    boolean started,prepared,playing,dragging,completed,resumeOnFocus,forceDirect,active,demo;
    boolean requestedPlay=true;
    int position,duration,mode,audioIndex=-1,textIndex=-1;
    long lastSaved;
    final Runnable hide=()->{if(playing&&!dragging)controls.setVisibility(View.GONE);};
    final Runnable tick=new Runnable(){public void run(){
        if(!prepared||player==null)return;
        if(!dragging&&!completed){
            position=clamp(player.getCurrentPosition(),duration);
            seek.setProgress(position);
            showTime(position);
            long now=SystemClock.elapsedRealtime();
            if(playing&&now-lastSaved>10000){save();lastSaved=now;}
        }
        main.postDelayed(this,450);
    }};

    @Override public void onCreate(Bundle state){
        super.onCreate(state);
        source=getIntent().getData();
        demo=Uri.parse("android.resource://"+getPackageName()+"/"+R.raw.motion).equals(source);
        if(source==null||(!demo&&!"content".equals(source.getScheme()))){finish();return;}
        prefs=getSharedPreferences(PREFS,0);
        mode=Math.max(AUTO,Math.min(SPLIT,prefs.getInt("mode",AUTO)));
        if(demo)mode=AUTO;
        if(!demo&&source.toString().equals(prefs.getString("last","")))position=prefs.getInt("position",0);
        if(state!=null){position=state.getInt("position",position);requestedPlay=state.getBoolean("play",true);}
        sound=getSystemService(AudioManager.class);
        focus=new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN).setAudioAttributes(audio)
            .setOnAudioFocusChangeListener(change->{
                if(change==AudioManager.AUDIOFOCUS_GAIN&&resumeOnFocus&&active){
                    resumeOnFocus=false;startVideo();
                }else if(change<0){
                    resumeOnFocus=change!=AudioManager.AUDIOFOCUS_LOSS&&playing;
                    if(playing)pauseVideo();
                }
            }).build();
        makeControls();
        immersive();
        new Thread(()->{
            try{
                String label=demo?"Hareket testi":displayName();
                CinemaSpec meta=demo?new CinemaSpec(1920,1080,0,1,1,24,false):readSpec();
                main.post(()->{
                    if(isDestroyed()||isFinishing())return;
                    spec=meta;name=label;
                    title.setText(name+"   ·   "+spec.srcW+" × "+spec.srcH);
                    if(started)attach();
                });
            }catch(Exception e){
                Log.w(CinemaRenderer.TAG,"Video metadata unavailable",e);
                main.post(()->error("Film açılamadı. Dosyayı yeniden seç veya başka bir MP4 ya da MKV dene."));
            }
        },"Film-info").start();
    }

    String displayName(){
        try(Cursor c=getContentResolver().query(source,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
            if(c!=null&&c.moveToFirst()&&c.getString(0)!=null)return c.getString(0);
        }catch(Exception ignored){}
        return "Film";
    }
    CinemaSpec readSpec()throws Exception{
        MediaExtractor ex=new MediaExtractor();
        try{
            ex.setDataSource(this,source,null);
            for(int i=0;i<ex.getTrackCount();i++){
                MediaFormat f=ex.getTrackFormat(i);
                String type=f.getString(MediaFormat.KEY_MIME);
                if(type==null||!type.startsWith("video/"))continue;
                int w=f.getInteger(MediaFormat.KEY_WIDTH),h=f.getInteger(MediaFormat.KEY_HEIGHT);
                int cw=f.getInteger(MediaFormat.KEY_CROP_RIGHT,w-1)-f.getInteger(MediaFormat.KEY_CROP_LEFT,0)+1;
                int ch=f.getInteger(MediaFormat.KEY_CROP_BOTTOM,h-1)-f.getInteger(MediaFormat.KEY_CROP_TOP,0)+1;
                int transfer=f.getInteger(MediaFormat.KEY_COLOR_TRANSFER,0);
                boolean hdr=transfer==MediaFormat.COLOR_TRANSFER_ST2084||transfer==MediaFormat.COLOR_TRANSFER_HLG||
                    f.containsKey(MediaFormat.KEY_HDR_STATIC_INFO)||type.equals("video/dolby-vision");
                Number rate=f.getNumber(MediaFormat.KEY_FRAME_RATE,0);
                return new CinemaSpec(cw,ch,f.getInteger(MediaFormat.KEY_ROTATION,0),
                    f.getInteger(MediaFormat.KEY_PIXEL_ASPECT_RATIO_WIDTH,1),f.getInteger(MediaFormat.KEY_PIXEL_ASPECT_RATIO_HEIGHT,1),
                    rate.doubleValue(),hdr);
            }
            throw new IllegalArgumentException("No video");
        }finally{ex.release();}
    }
    boolean direct(){return forceDirect||spec.direct;}
    void attach(){
        if(output!=null||spec==null||!started)return;
        output=new SurfaceView(this);
        output.setBackgroundColor(Color.TRANSPARENT);
        output.getHolder().addCallback(this);
        if(!direct())output.getHolder().setFixedSize(spec.outW,spec.outH);
        root.addView(output,0,new FrameLayout.LayoutParams(MATCH,MATCH,Gravity.CENTER));
        fit();
        quality.setEnabled(!direct());
        quality.setText(direct()?"Orijinal":choices[mode]);
        notice.setText(direct()?"Film açılıyor…":"4K oynatıcı hazırlanıyor…");
        notice.setVisibility(View.VISIBLE);
        stats.setText(!direct()?"":forceDirect?"Orijinal   ·   Filtre kullanılamıyor":spec.hdr?"Orijinal   ·   HDR":"Orijinal   ·   Yüksek çözünürlük");
    }
    void fit(){
        if(output==null||root.getWidth()<=0||root.getHeight()<=0)return;
        int[] box=spec.fit(root.getWidth(),root.getHeight());
        ViewGroup.LayoutParams lp=output.getLayoutParams();
        if(lp.width!=box[0]||lp.height!=box[1]){
            lp.width=box[0];lp.height=box[1];output.setLayoutParams(lp);
        }
    }
    @Override public void surfaceCreated(SurfaceHolder holder){}
    @Override public void surfaceChanged(SurfaceHolder holder,int format,int w,int h){
        if(!started||output==null||holder!=output.getHolder()||renderer!=null||player!=null)return;
        if(direct()){prepare(holder.getSurface());return;}
        renderer=new CinemaRenderer(this,spec,holder.getSurface(),mode,new CinemaRenderer.Events(){
            public void ready(Surface surface){prepare(surface);}
            public void report(String info){stats.setText(info);}
            public void failed(){fallback();}
        });
    }
    @Override public void surfaceDestroyed(SurfaceHolder holder){
        if(output!=null&&holder==output.getHolder())release();
    }
    void fallback(){
        if(forceDirect||spec.direct){error("Video çıkışı başlatılamadı.");return;}
        forceDirect=true;
        detach();
        attach();
        Toast.makeText(this,"İyileştirme açılamadı. Özgün görüntüyle oynatılıyor.",Toast.LENGTH_LONG).show();
    }
    void prepare(Surface surface){
        if(!started||!surface.isValid()||player!=null)return;
        MediaPlayer mp=player=new MediaPlayer();
        try{
            mp.setAudioAttributes(audio);
            mp.setSurface(surface);
            mp.setOnErrorListener((p,what,extra)->{
                if(player==p){
                    Log.e(CinemaRenderer.TAG,"Decoder error "+what+" / "+extra);
                    if(!direct())main.post(()->{if(player==p)fallback();});
                    else error("Android bu dosyayı oynatamadı. Video veya ses biçimi desteklenmiyor olabilir.");
                }
                return true;
            });
            mp.setOnPreparedListener(p->{
                if(player!=p)return;
                if(p.getVideoWidth()<1||p.getVideoHeight()<1){error("Bu dosyanın video kodlayıcısı desteklenmiyor.");return;}
                duration=Math.max(0,p.getDuration());
                position=clamp(position,duration);
                if(position>=duration-800)position=0;
                prepared=true;completed=false;
                notice.setVisibility(View.GONE);
                play.setEnabled(true);seek.setEnabled(duration>0);seek.setMax(duration);
                tracks.setEnabled(p.getTrackInfo().length>1);
                if(position>0)p.seekTo(position,MediaPlayer.SEEK_CLOSEST);
                if(audioIndex>=0)select(audioIndex);
                if(textIndex>=0)select(textIndex);
                save();
                Log.i(CinemaRenderer.TAG,"PLAYER prepared durationMs="+duration+" demo="+demo);
                if(requestedPlay&&active)startVideo();
                main.removeCallbacks(tick);main.post(tick);
            });
            mp.setOnTimedTextListener((p,t)->{
                if(p==player)subtitle.setText(t==null?"":t.getText());
            });
            mp.setOnCompletionListener(p->{
                if(player!=p)return;
                completed=true;position=0;playing=requestedPlay=false;save();
                seek.setProgress(duration);showTime(duration);subtitle.setText("");
                updatePlay();showControls();abandon();
            });
            mp.setDataSource(this,source);
            mp.prepareAsync();
        }catch(Exception e){
            Log.w(CinemaRenderer.TAG,"Cannot prepare player",e);
            error("Film açılamadı. Dosyaya erişimi ve video biçimini kontrol et.");
        }
    }
    void save(){
        if(!demo&&prepared&&name!=null)prefs.edit().putString("last",source.toString())
            .putString("title",name).putInt("position",position).apply();
    }
    void startVideo(){
        if(!prepared||player==null||!active)return;
        if(!demo&&sound.requestAudioFocus(focus)!=AudioManager.AUDIOFOCUS_REQUEST_GRANTED){
            Toast.makeText(this,"Ses başka bir uygulamada. Tekrar oynatmayı dene.",Toast.LENGTH_SHORT).show();return;
        }
        if(completed){seekTo(0);completed=false;}
        if(renderer!=null)renderer.discontinuity();
        player.start();playing=requestedPlay=true;
        updatePlay();showControls();
    }
    void pauseVideo(){
        if(!prepared||player==null)return;
        if(playing){player.pause();position=clamp(player.getCurrentPosition(),duration);}
        playing=false;save();updatePlay();showControls();
    }
    void toggle(){
        if(!prepared)return;
        if(playing){requestedPlay=false;resumeOnFocus=false;pauseVideo();abandon();}
        else startVideo();
    }
    void seekTo(long ms){
        if(!prepared||duration==0)return;
        completed=false;position=clamp(ms,duration);seek.setProgress(position);showTime(position);
        if(renderer!=null)renderer.discontinuity();
        player.seekTo(position,MediaPlayer.SEEK_CLOSEST);
        subtitle.setText("");showControls();
    }
    void abandon(){if(!demo)sound.abandonAudioFocusRequest(focus);}
    void release(){
        main.removeCallbacks(tick);main.removeCallbacks(hide);
        if(player!=null){
            if(prepared&&!completed)try{position=clamp(player.getCurrentPosition(),duration);}catch(IllegalStateException ignored){}
            save();
            player.release();player=null;
        }
        if(renderer!=null){renderer.close();renderer=null;}
        playing=prepared=dragging=false;
        abandon();updatePlay();
        play.setEnabled(false);tracks.setEnabled(false);seek.setEnabled(false);
    }
    void detach(){
        release();
        if(output!=null){
            output.getHolder().removeCallback(this);
            root.removeView(output);output=null;
        }
    }
    @Override protected void onStart(){super.onStart();started=true;if(root!=null)attach();}
    @Override protected void onResume(){
        super.onResume();active=true;
        if(prepared&&requestedPlay&&!playing)startVideo();
    }
    @Override protected void onPause(){
        active=false;resumeOnFocus=false;
        if(playing)pauseVideo();
        if(sound!=null)abandon();
        super.onPause();
    }
    @Override protected void onStop(){
        started=false;if(root!=null)detach();
        super.onStop();
    }
    @Override protected void onSaveInstanceState(Bundle out){
        super.onSaveInstanceState(out);
        out.putInt("position",position);out.putBoolean("play",requestedPlay);
    }
    @Override protected void onDestroy(){main.removeCallbacksAndMessages(null);super.onDestroy();}
    void error(String message){
        if(isFinishing()||isDestroyed())return;
        requestedPlay=false;
        detach();
        Log.e(CinemaRenderer.TAG,"Playback stopped: "+message);
        new AlertDialog.Builder(this).setTitle("Film oynatılamadı").setMessage(message)
            .setPositiveButton("Kapat",(d,w)->finish()).setOnCancelListener(d->finish()).show();
    }

    void makeControls(){
        root=new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);
        root.setOnClickListener(v->{
            if(controls.getVisibility()==View.VISIBLE&&playing){controls.setVisibility(View.GONE);main.removeCallbacks(hide);}
            else showControls();
        });
        root.addOnLayoutChangeListener((v,l,t,r,b,ol,ot,or,ob)->fit());
        setContentView(root);
        notice=label("Film açılıyor…",17,Color.WHITE);
        notice.setGravity(Gravity.CENTER);
        root.addView(notice,new FrameLayout.LayoutParams(WRAP,WRAP,Gravity.CENTER));
        subtitle=label("",21,Color.WHITE);
        subtitle.setGravity(Gravity.CENTER);
        subtitle.setShadowLayer(5,1,2,Color.BLACK);
        FrameLayout.LayoutParams caption=new FrameLayout.LayoutParams(MATCH,WRAP,Gravity.BOTTOM);
        caption.bottomMargin=dp(48);root.addView(subtitle,caption);

        controls=new FrameLayout(this);root.addView(controls,new FrameLayout.LayoutParams(MATCH,MATCH));
        LinearLayout top=new LinearLayout(this);
        top.setGravity(Gravity.CENTER_VERTICAL);
        top.setPadding(dp(18),dp(20),dp(18),dp(38));
        top.setBackground(new GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM,new int[]{0xe609101a,0x0009101a}));
        top.addView(button("Geri",false,v->finish()),new LinearLayout.LayoutParams(dp(70),dp(46)));
        LinearLayout header=new LinearLayout(this);header.setOrientation(LinearLayout.VERTICAL);
        header.setPadding(dp(16),0,dp(10),0);
        title=label("FrameLab",18,Color.WHITE);title.setSingleLine(true);title.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        title.setTypeface(Typeface.DEFAULT_BOLD);header.addView(title);
        stats=label("Video bilgileri okunuyor",13,MINT);
        header.addView(stats);
        top.addView(header,new LinearLayout.LayoutParams(0,WRAP,1));
        tracks=button("Ses ve altyazı",false,v->trackMenu());
        tracks.setEnabled(false);
        top.addView(tracks,new LinearLayout.LayoutParams(WRAP,dp(46)));
        controls.addView(top,new FrameLayout.LayoutParams(MATCH,WRAP,Gravity.TOP));

        LinearLayout bar=new LinearLayout(this);bar.setOrientation(LinearLayout.VERTICAL);
        bar.setBackground(new GradientDrawable(GradientDrawable.Orientation.BOTTOM_TOP,new int[]{0xf009101a,0xcc09101a,0x0009101a}));
        bar.setPadding(dp(24),dp(30),dp(24),dp(22));
        LinearLayout progress=new LinearLayout(this);
        progress.setGravity(Gravity.CENTER_VERTICAL);
        seek=new SeekBar(this);seek.setEnabled(false);
        seek.setThumbTintList(android.content.res.ColorStateList.valueOf(MINT));
        seek.setProgressTintList(android.content.res.ColorStateList.valueOf(MINT));
        seek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener(){
            public void onStartTrackingTouch(SeekBar bar){dragging=true;main.removeCallbacks(hide);}
            public void onProgressChanged(SeekBar bar,int value,boolean touch){if(touch)showTime(value);}
            public void onStopTrackingTouch(SeekBar bar){dragging=false;seekTo(bar.getProgress());}
        });
        progress.addView(seek,new LinearLayout.LayoutParams(0,dp(44),1));
        clock=label("00:00   /   00:00",14,Color.WHITE);clock.setTypeface(Typeface.MONOSPACE);
        progress.addView(clock);bar.addView(progress);
        HorizontalScrollView horizontal=new HorizontalScrollView(this);
        horizontal.setHorizontalScrollBarEnabled(false);horizontal.setFillViewport(true);
        LinearLayout buttons=new LinearLayout(this);buttons.setGravity(Gravity.CENTER_VERTICAL);
        horizontal.addView(buttons);
        addButton(buttons,button("−10 sn",false,v->seekTo((long)position-10000)),84);
        play=button("Oynat",true,v->toggle());play.setEnabled(false);addButton(buttons,play,104);
        addButton(buttons,button("+10 sn",false,v->seekTo((long)position+10000)),84);
        buttons.addView(new Space(this),new LinearLayout.LayoutParams(0,1,1));
        quality=button(choices[mode],false,v->modeMenu());
        addButton(buttons,quality,138);
        bar.addView(horizontal);
        controls.addView(bar,new FrameLayout.LayoutParams(MATCH,WRAP,Gravity.BOTTOM));
    }
    void modeMenu(){
        main.removeCallbacks(hide);
        new AlertDialog.Builder(this).setTitle("Görüntü")
            .setSingleChoiceItems(new String[]{"Otomatik   ·   NPU ve GPU","GPU   ·   Hafif keskinleştirme","Orijinal   ·   Filtresiz",
                "Karşılaştır   ·   Solda orijinal, sağda iyileştirme"},mode,(d,i)->{
                    mode=i;quality.setText(choices[mode]);
                    if(renderer!=null)renderer.mode(mode);
                    if(!demo)prefs.edit().putInt("mode",mode==SPLIT?AUTO:mode).apply();
                    d.dismiss();
                }).setOnDismissListener(d->showControls()).show();
    }
    void trackMenu(){
        if(!prepared)return;
        main.removeCallbacks(hide);
        List<String> labels=new ArrayList<>();List<Integer> ids=new ArrayList<>();
        MediaPlayer.TrackInfo[] info=player.getTrackInfo();
        for(int i=0;i<info.length;i++){
            int type=info[i].getTrackType();
            String kind=type==MediaPlayer.TrackInfo.MEDIA_TRACK_TYPE_AUDIO?"Ses":
                type==MediaPlayer.TrackInfo.MEDIA_TRACK_TYPE_TIMEDTEXT?"Altyazı":null;
            if(kind==null)continue;
            String language=info[i].getLanguage();
            if(language==null||language.equals("und"))language="Kanal "+(i+1);
            else{
                String local=Locale.forLanguageTag(language).getDisplayLanguage(Locale.forLanguageTag("tr"));
                if(!local.isEmpty())language=local;
            }
            ids.add(i);
            labels.add((player.getSelectedTrack(type)==i?"✓   ":"")+kind+"   ·   "+language);
        }
        if(textIndex>=0){ids.add(-1);labels.add("Altyazıyı kapat");}
        AlertDialog.Builder dialog=new AlertDialog.Builder(this).setTitle("Ses ve altyazı");
        if(ids.isEmpty())dialog.setMessage("Android bu videoda seçilebilir bir ses veya altyazı bulamadı.");
        else dialog.setItems(labels.toArray(new String[0]),(d,i)->select(ids.get(i)));
        dialog.setNegativeButton("Kapat",null).setOnDismissListener(d->showControls()).show();
    }
    void select(int index){
        if(!prepared)return;
        try{
            if(index<0){
                if(textIndex>=0)player.deselectTrack(textIndex);
                subtitle.setText("");textIndex=-1;return;
            }
            int type=player.getTrackInfo()[index].getTrackType();
            player.selectTrack(index);
            if(type==MediaPlayer.TrackInfo.MEDIA_TRACK_TYPE_AUDIO)audioIndex=index;else textIndex=index;
        }catch(RuntimeException e){Toast.makeText(this,"Bu kanal desteklenmiyor.",Toast.LENGTH_SHORT).show();}
    }
    void updatePlay(){
        play.setText(playing?"Duraklat":completed?"Tekrar":"Oynat");
        root.setKeepScreenOn(playing);
    }
    void showControls(){
        controls.setVisibility(View.VISIBLE);main.removeCallbacks(hide);
        if(playing)main.postDelayed(hide,3500);
    }
    void showTime(int ms){clock.setText(CinemaSpec.time(ms)+"   /   "+CinemaSpec.time(duration));}
    @Override public boolean onKeyDown(int key,KeyEvent event){
        if(key==KeyEvent.KEYCODE_SPACE||key==KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE){toggle();return true;}
        if(key==KeyEvent.KEYCODE_MEDIA_REWIND){seekTo((long)position-10000);return true;}
        if(key==KeyEvent.KEYCODE_MEDIA_FAST_FORWARD){seekTo((long)position+10000);return true;}
        return super.onKeyDown(key,event);
    }
    void immersive(){
        WindowInsetsController c=getWindow().getInsetsController();
        if(c!=null){
            c.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            c.hide(WindowInsets.Type.systemBars());
        }
    }
    @Override public void onWindowFocusChanged(boolean hasFocus){
        super.onWindowFocusChanged(hasFocus);if(hasFocus)immersive();
    }
    void addButton(LinearLayout row,Button b,int width){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(dp(width),dp(48));
        lp.rightMargin=dp(8);row.addView(b,lp);
    }
    Button button(String text,boolean primary,View.OnClickListener click){
        Button b=new Button(this);b.setBackground(CinemaHome.pill(this,primary?MINT:0xcf253243,14));
        b.setAllCaps(false);b.setTextColor(primary?INK:Color.WHITE);b.setText(text);
        b.setTextSize(14);b.setPadding(dp(8),0,dp(8),0);
        b.setOnClickListener(click);return b;
    }
    TextView label(String text,int size,int color){
        TextView t=new TextView(this);t.setTextSize(size);t.setTextColor(color);t.setText(text);return t;
    }
    int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
}
