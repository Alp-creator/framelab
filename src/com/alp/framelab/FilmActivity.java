package com.alp.framelab;

import android.app.*;
import android.content.*;
import android.database.Cursor;
import android.graphics.Color;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.*;
import android.provider.OpenableColumns;
import android.view.View;
import android.widget.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Film 4K: choose a video and an output folder, then convert the whole video or a 20-second sample. */
public class FilmActivity extends Activity {
    static final int PICK_VIDEO=51,PICK_FOLDER=52;
    TextView info,folderLabel,status;Spinner quality;Button sample,whole,stop;
    Uri video,folder;String videoName="video";double duration=0;boolean videoOk=false;
    final List<String> modelNames=new ArrayList<>();final List<Double> modelFps=new ArrayList<>();
    final Handler ui=new Handler(Looper.getMainLooper());
    final Runnable tick=new Runnable(){public void run(){refresh();ui.postDelayed(this,1000);}};

    @Override public void onCreate(Bundle state){
        super.onCreate(state);
        ScrollView scroll=new ScrollView(this);LinearLayout root=new LinearLayout(this);root.setOrientation(1);root.setPadding(32,48,32,48);root.setBackgroundColor(Color.rgb(15,23,35));scroll.addView(root);setContentView(scroll);
        label(root,"Film 4K",32,Color.WHITE);
        label(root,"x2 AI upscaling of a video file, up to 1920×1080 → 3840×2160 • Experimental 0.6",17,0xff66ddc5);
        label(root,"Each frame is decoded, a neural network on the NPU restores the detail and the result is encoded as HEVC (H.265) at twice the width and height. Audio tracks are copied unchanged; subtitles are saved as .srt files next to the video, where players and TVs find them. Everything runs on this tablet, with the screen on or off.\n\nA 2-hour film takes roughly 1 to 1.5 hours and about 9 GB per hour of video. Keep the tablet charging. When it gets very hot the conversion pauses briefly.",16,0xffd4dce8);
        button(root,"1 · Choose a video",v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("video/*"),PICK_VIDEO));
        button(root,"Seçilen filmi şimdi izle",v->{if(video!=null)CinemaHome.open(this,video);else Toast.makeText(this,"Önce bir film seç.",Toast.LENGTH_SHORT).show();});
        info=label(root,"No video chosen.",15,0xffaebdce);
        button(root,"2 · Choose the output folder",v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE),PICK_FOLDER));
        folderLabel=label(root,"No output folder chosen.",15,0xffaebdce);
        quality=new Spinner(this);root.addView(quality);
        List<String> entries=new ArrayList<>();
        try{
            for(String line:NativeEngine.filmModels().split("\n")){
                if(line.isEmpty())continue;String name=line.split("\t")[0];
                boolean film=name.startsWith("film");
                modelNames.add(name);modelFps.add(film?(name.contains("8")?37.0:47.0):(name.equals("sr8")?110.0:100.0));
                entries.add((film?"Film network "+name+(modelNames.size()==1?" · best quality":""):"Game network "+name+" · fast")+String.format(Locale.US," · ~%.0f fps",modelFps.get(modelFps.size()-1)));
            }
        }catch(Throwable e){entries.add("(networks unavailable: "+e.getMessage()+")");}
        modelNames.add("");modelFps.add(110.0);entries.add("No AI · plain bilinear x2, for comparison");
        quality.setAdapter(new ArrayAdapter<String>(this,android.R.layout.simple_spinner_dropdown_item,entries));
        quality.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener(){public void onNothingSelected(AdapterView<?> p){} public void onItemSelected(AdapterView<?> p,View v,int pos,long id){describe();}});
        sample=button(root,"3 · Make a 20-second sample",v->start(true));
        whole=button(root,"Convert the whole video",v->start(false));
        stop=button(root,"Stop",v->startService(new Intent(this,FilmService.class).setAction(FilmService.STOP)));
        status=label(root,"",16,0xffffd27d);
        String saved=getPreferences(0).getString("folder",null);
        if(saved!=null){Uri u=Uri.parse(saved);for(UriPermission p:getContentResolver().getPersistedUriPermissions())if(p.getUri().equals(u)&&p.isWritePermission()){folder=u;folderLabel.setText("Output: "+u.getLastPathSegment());}}
        if(checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)!=android.content.pm.PackageManager.PERMISSION_GRANTED)requestPermissions(new String[]{android.Manifest.permission.POST_NOTIFICATIONS},1);
    }
    @Override protected void onResume(){super.onResume();ui.post(tick);}
    @Override protected void onPause(){super.onPause();ui.removeCallbacks(tick);}

    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(result!=RESULT_OK||data==null||data.getData()==null)return;
        Uri u=data.getData();
        if(request==PICK_VIDEO){
            try{getContentResolver().takePersistableUriPermission(u,Intent.FLAG_GRANT_READ_URI_PERMISSION);}catch(SecurityException ignored){}
            video=u;describe();
        }else if(request==PICK_FOLDER){
            getContentResolver().takePersistableUriPermission(u,Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
            folder=u;getPreferences(0).edit().putString("folder",u.toString()).apply();folderLabel.setText("Output: "+u.getLastPathSegment());describe();
        }
    }

    /** What the chosen video holds, and what converting it will take. */
    void describe(){
        if(video==null)return;
        StringBuilder s=new StringBuilder();videoOk=false;
        try(Cursor c=getContentResolver().query(video,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){if(c!=null&&c.moveToFirst())videoName=c.getString(0);}catch(Exception ignored){}
        MediaExtractor ex=new MediaExtractor();
        try{
            ex.setDataSource(this,video,null);
            int w=0,h=0,audio=0,subs=0;double fps=24;
            for(int t=0;t<ex.getTrackCount();t++){
                MediaFormat f=ex.getTrackFormat(t);String mime=f.getString(MediaFormat.KEY_MIME);if(mime==null)continue;
                if(mime.startsWith("video/")&&w==0){w=f.getInteger(MediaFormat.KEY_WIDTH);h=f.getInteger(MediaFormat.KEY_HEIGHT);
                    if(f.containsKey(MediaFormat.KEY_DURATION))duration=f.getLong(MediaFormat.KEY_DURATION)/1e6;
                    if(f.containsKey(MediaFormat.KEY_FRAME_RATE))try{fps=f.getInteger(MediaFormat.KEY_FRAME_RATE);}catch(ClassCastException e){fps=f.getFloat(MediaFormat.KEY_FRAME_RATE);}
                    s.append(String.format(Locale.US,"%s\n%d×%d · %.3g fps · %s · %s → %d×%d HEVC",videoName,w,h,fps,FilmService.time(duration),mime.substring(6),2*w,2*h));}
                else if(mime.startsWith("audio/"))audio++;
                else if(mime.startsWith("text/")||mime.equals("application/x-subrip"))subs++;
            }
            s.append(String.format(Locale.US,"\n%d audio track%s (copied) · %d subtitle track%s (saved as .srt)",audio,audio==1?"":"s",subs,subs==1?"":"s"));
            if(w==0)s.append("\nNo video track found.");
            else if(w>1920||h>1088)s.append("\nToo large: only videos up to 1920×1088 can be doubled to 4K.");
            else{
                videoOk=true;int sel=Math.max(0,quality.getSelectedItemPosition());double speed=sel<modelFps.size()?modelFps.get(sel):40;
                double gb=duration*(20e6*fps/24+400e3)/8/1e9;long free=new StatFs(Environment.getExternalStorageDirectory().getPath()).getAvailableBytes();
                s.append(String.format(Locale.US,"\nWhole video: about %s and %.1f GB (%.1f GB free)",FilmService.time(duration*fps/speed),gb,free/1e9));
                if(gb*1e9>free)s.append(" · not enough space");
            }
        }catch(Exception e){s.append("Cannot read this video: ").append(e.getMessage());}
        finally{ex.release();}
        info.setText(s.toString());refresh();
    }

    void start(boolean sampleOnly){
        if(FilmService.running){Toast.makeText(this,"A conversion is already running.",Toast.LENGTH_LONG).show();return;}
        if(video==null||!videoOk){Toast.makeText(this,"Choose a video up to 1920×1080 first.",Toast.LENGTH_LONG).show();return;}
        if(folder==null){Toast.makeText(this,"Choose the output folder first.",Toast.LENGTH_LONG).show();return;}
        int sel=Math.max(0,quality.getSelectedItemPosition());String model=sel<modelNames.size()?modelNames.get(sel):"";boolean plain=model.isEmpty();
        double start=sampleOnly?Math.floor(Math.min(300,duration*0.25)):0,seconds=sampleOnly?20:0;
        Intent i=new Intent(this,FilmService.class).putExtra("input",video).putExtra("folder",folder).putExtra("name",videoName)
            .putExtra("start",start).putExtra("seconds",seconds).putExtra("model",plain?modelNames.get(0):model).putExtra("plain",plain);
        FilmService.state="Starting…";startForegroundService(i);refresh();
    }

    void refresh(){
        boolean busy=FilmService.running;
        sample.setEnabled(!busy);whole.setEnabled(!busy);stop.setEnabled(busy);
        status.setText(FilmService.state.isEmpty()?(busy?"Running…":""):FilmService.state);
    }
    TextView label(LinearLayout root,String text,int sp,int color){TextView t=new TextView(this);t.setText(text);t.setTextSize(sp);t.setTextColor(color);t.setPadding(0,10,0,16);root.addView(t);return t;}
    Button button(LinearLayout root,String text,View.OnClickListener listener){Button b=new Button(this);b.setText(text);b.setAllCaps(false);b.setOnClickListener(listener);root.addView(b,new LinearLayout.LayoutParams(-1,-2));return b;}
}
