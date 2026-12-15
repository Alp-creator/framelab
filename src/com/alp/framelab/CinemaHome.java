package com.alp.framelab;

import android.app.Activity;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.*;
import android.net.Uri;
import android.text.TextUtils;
import android.view.*;
import android.widget.*;

/** Playback is independent of the accessibility / projection features used by games. */
final class CinemaHome {
    static final int PICK=82, MINT=0xff83efce, INK=0xff0b111c, MUTED=0xffadbbcc;
    static final String PREFS="cinema";
    static final int MATCH=-1,WRAP=-2;
    private final MainActivity host;
    private final SharedPreferences prefs;
    Button resume;
    TextView previous;
    LinearLayout classic;

    CinemaHome(MainActivity host){
        this.host=host;
        prefs=host.getSharedPreferences(PREFS,0);
        ScrollView scroll=new ScrollView(host);
        scroll.setBackgroundColor(INK);
        scroll.setFillViewport(true);
        FrameLayout wrap=new FrameLayout(host);
        scroll.addView(wrap);
        LinearLayout content=column();
        int gap=dp(22);
        content.setPadding(gap,dp(42),gap,dp(40));
        FrameLayout.LayoutParams size=new FrameLayout.LayoutParams(MATCH,WRAP,Gravity.TOP|Gravity.CENTER_HORIZONTAL);
        wrap.addView(content,size);
        wrap.addOnLayoutChangeListener((v,l,t,r,b,ol,ot,or,ob)->{
            int width=Math.min(dp(760),r-l);
            if(width>0&&size.width!=width){size.width=width;content.setLayoutParams(size);}
        });
        host.setContentView(scroll);
        LinearLayout brand=row();
        brand.addView(txt("FrameLab",24,Color.WHITE,true),new LinearLayout.LayoutParams(0,WRAP,1));
        TextView version=txt("DENEYSEL    /    0.6",11,MUTED,true);
        version.setLetterSpacing(.1f);
        brand.addView(version);
        content.addView(brand);
        LinearLayout card=column();
        card.setBackground(new GradientDrawable(GradientDrawable.Orientation.TL_BR,new int[]{0xff163b40,0xff112532,0xff132031}));
        ((GradientDrawable)card.getBackground()).setCornerRadius(dp(24));
        card.setPadding(gap,gap,gap,gap);
        add(content,card,22,WRAP);
        TextView eyebrow=txt("SİNEMA     /     4K",12,MINT,true);
        eyebrow.setLetterSpacing(.14f);
        card.addView(eyebrow);
        add(card,txt("İzlerken iyileştir",32,Color.WHITE,true),9,WRAP);
        add(card,txt("Telefondaki veya tabletteki bir filmi aç. FrameLab, videoyu oynarken 4K’ya kadar yükseltir. Yeni dosya oluşturmaz.",16,0xffccdae5,false),6,WRAP);
        LinearLayout actions=row();
        actions.addView(btn("Film seç",true,v->pick()),new LinearLayout.LayoutParams(0,dp(52),1));
        LinearLayout.LayoutParams demo=new LinearLayout.LayoutParams(0,dp(52),1);
        demo.leftMargin=dp(10);
        actions.addView(btn("12 sn test",false,v->sample(host)),demo);
        add(card,actions,20,WRAP);
        previous=txt("",14,MUTED,false);
        previous.setSingleLine(true);
        previous.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        add(content,previous,18,WRAP);
        resume=btn("Devam et",false,v->{
            String uri=prefs.getString("last","");
            if(!uri.isEmpty())open(host,Uri.parse(uri));
        });
        add(content,resume,8,50);
        refresh();
        add(content,txt("1080p SDR filmlerde hedef 3840 × 2160. Görünen çözünürlüğü ekranın belirler. HDR ve daha büyük videolar özgün kalitede oynatılır.",14,MUTED,false),18,WRAP);
        add(content,txt("Diğer araçlar",18,Color.WHITE,true),26,WRAP);
        add(content,btn("Film 4K   ·   Yeni dosya oluştur",false,v->host.startActivity(new Intent(host,FilmActivity.class))),12,52);
        Button advanced=btn("Oyun ve NPU araçlarını göster",false,v->{
            boolean open=classic.getVisibility()!=View.VISIBLE;
            classic.setVisibility(open?View.VISIBLE:View.GONE);
            ((Button)v).setText(open?"Oyun ve NPU araçlarını gizle":"Oyun ve NPU araçlarını göster");
            if(open)scroll.post(()->scroll.smoothScrollTo(0,classic.getTop()-dp(60)));
        });
        add(content,advanced,9,52);
        classic=column();
        classic.setVisibility(View.GONE);
        add(content,classic,14,WRAP);
    }
    void refresh(){
        boolean saved=!prefs.getString("last","").isEmpty();
        previous.setVisibility(saved?View.VISIBLE:View.GONE);
        resume.setVisibility(saved?View.VISIBLE:View.GONE);
        previous.setText("Son film   ·   "+prefs.getString("title",""));
        int pos=prefs.getInt("position",0);
        resume.setText(pos>0?"Devam et   ·   "+CinemaSpec.time(pos):"Son filmi aç");
    }
    void pick(){
        host.startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .setType("video/*").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION),PICK);
    }
    void selected(Uri uri){
        try{host.getContentResolver().takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION);}
        catch(SecurityException ignored){}
        open(host,uri);
    }
    static void open(Activity a,Uri u){a.startActivity(new Intent(a,CinemaActivity.class).setData(u));}
    static void sample(Activity a){open(a,Uri.parse("android.resource://"+a.getPackageName()+"/"+R.raw.motion));}
    int dp(int d){return Math.round(d*host.getResources().getDisplayMetrics().density);}
    LinearLayout column(){LinearLayout l=new LinearLayout(host);l.setOrientation(LinearLayout.VERTICAL);return l;}
    LinearLayout row(){LinearLayout l=new LinearLayout(host);l.setGravity(Gravity.CENTER_VERTICAL);return l;}
    void add(LinearLayout root,View view,int margin,int height){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(MATCH,height>0?dp(height):height);
        lp.topMargin=dp(margin);root.addView(view,lp);
    }
    TextView txt(String s,int sp,int color,boolean bold){
        TextView t=new TextView(host);t.setText(s);t.setTextSize(sp);t.setTextColor(color);
        t.setLineSpacing(dp(2),1);if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);return t;
    }
    static Drawable pill(Context c,int color,int radius){
        GradientDrawable bg=new GradientDrawable();
        bg.setCornerRadius(radius*c.getResources().getDisplayMetrics().density);
        bg.setColor(color);
        return new RippleDrawable(android.content.res.ColorStateList.valueOf(0x338ca6ac),bg,null);
    }
    Button btn(String s,boolean primary,View.OnClickListener click){
        Button b=new Button(host);b.setAllCaps(false);b.setText(s);
        b.setPadding(dp(8),0,dp(8),0);b.setTextSize(15);
        b.setTextColor(primary?INK:Color.WHITE);
        b.setBackground(pill(host,primary?MINT:0xff203044,14));
        b.setOnClickListener(click);return b;
    }
}
