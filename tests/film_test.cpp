// On-device measurements and checks for the 1080p -> 4K film pipeline (native/film.h).
//
//   film-test run IN OUT [options]          convert a video file into a 2x MP4 (the real pipeline)
//                                           --start S --seconds N   only this segment of the source
//                                           --plain                 bilinear only (A/B reference), --model NAME
//                                           --reencode-audio        force the AAC re-encode path, --bitrate BPS
//   film-test probe FILE                    tracks, sample counts, timestamps and bit rates of a file
//   film-test degrade IN OUTBASE [BPS,...] [EVERY DUMP]  half-size H.264 copies (2x2 average) for training;
//                                           DUMP: raw full-size luma of every EVERY-th frame
//   film-test frames FILE OUT [--every N] [--start S] [--seconds T]   raw luma of decoded frames
//   film-test make10 IN OUT START SECONDS   a 10-bit HEVC (Main10) test clip from an 8-bit video
//   film-test selftest                      compose step against a double-precision reference (luma and chroma)
//   film-test npu [W H]                     NPU time of candidate network sizes at WxH (default 1920x1080), random weights
//   film-test enc [seconds] [variant]       HEVC 3840x2160 encoder speed: compose + encode a moving test picture, no NPU
//                                           variant: plain | rate | rate-bg | rate-rt | all (default: all, 20 s each)
//   film-test pipe MODEL [seconds] [variant]  the whole pipeline on a moving 1080p test picture: NPU + compose + encode + MP4
//                                           MODEL: sr16 | sr8 | layer widths such as 1,32,32,32,32,32,4 (random weights)
//
// Variants: plain = codec defaults; rate = operating-rate 1000 (run as fast as possible);
//           rate-bg = rate + priority 1 (best effort); rate-rt = rate + priority 0 (realtime).
//
//   aarch64-linux-android34-clang++ -std=c++17 -O3 -static-libstdc++ tests/film_test.cpp -lneuralnetworks -landroid -lmediandk -o film-test
#include "../native/sr.h"
#include "../native/film.h"
#include <android/thermal.h>
#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <cstdio>
#include <memory>
#include <random>

static const char* kDir="/data/local/tmp";

static std::string cacheDir(){std::string d=std::string(kDir)+"/film-cache";mkdir(d.c_str(),0700);return d;}
static double bootMs(){timespec t{};clock_gettime(CLOCK_BOOTTIME,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
static int64_t pts(long i,double fps){return int64_t(std::llround(i*1e6/fps));}

static std::vector<int> widths(const std::string& s){
    std::vector<int> v;size_t p=0;
    while(p<s.size()){size_t q=s.find(',',p);if(q==std::string::npos)q=s.size();v.push_back(std::stoi(s.substr(p,q-p)));p=q+1;}
    if(v.size()<2||v.front()!=1||v.back()!=4)throw std::runtime_error("layer widths must start with 1 and end with 4: "+s);
    return v;
}

// A network of the given widths with random weights: same graph, same cost as a trained one.
struct RandomModel{
    std::string name,info="random weights";
    std::vector<std::vector<float>> w,b,qs;std::vector<std::vector<int8_t>> qw;std::vector<std::vector<int32_t>> qb;
    std::vector<srmodel::Layer> layers;srmodel::Model model{};
    explicit RandomModel(const std::vector<int>& ch){
        uint32_t s=4242;auto rnd=[&]{s=s*1664525u+1013904223u;return double(int(s>>8)%20001-10000)/10000.0;};
        const int L=int(ch.size())-1;w.resize(L);b.resize(L);qs.resize(L);qw.resize(L);qb.resize(L);
        float inScale=1.f/255;int macs=0;
        for(int l=0;l<L;l++){
            const int cin=ch[l],cout=ch[l+1],k=9*cin;const bool last=l==L-1;
            const double a=std::sqrt(2.0/k)*std::sqrt(3.0)*(last?0.05:1.0); // uniform with He-init spread
            w[l].resize(size_t(cout)*k);for(float& v:w[l])v=float(rnd()*a);
            b[l].assign(cout,last?0.f:0.02f);
            qs[l].resize(cout);qw[l].resize(w[l].size());qb[l].resize(cout);
            const float outScale=last?1.f/255:4.f/255;
            for(int c=0;c<cout;c++){
                float mx=1e-8f;for(int i=0;i<k;i++)mx=std::max(mx,std::fabs(w[l][size_t(c)*k+i]));
                qs[l][c]=mx/127;
                for(int i=0;i<k;i++)qw[l][size_t(c)*k+i]=int8_t(std::lround(w[l][size_t(c)*k+i]/qs[l][c]));
                qb[l][c]=int32_t(std::lround(b[l][c]/(inScale*qs[l][c])));
            }
            layers.push_back({cin,cout,!last,w[l].data(),b[l].data(),qw[l].data(),qs[l].data(),qb[l].data(),outScale,last?128:0});
            inScale=outScale;macs+=9*cin*cout;
        }
        for(size_t i=0;i<ch.size();i++)name+=(i?",":"")+std::to_string(ch[i]);
        model={name.c_str(),L,layers.data(),macs,info.c_str()};
    }
    RandomModel(const RandomModel&)=delete;
};

// A moving test picture: pans across a larger image of gradients, rings, edges, text-like strokes and noise.
struct Pattern{
    int W,H,BW,BH;std::vector<uint8_t> y,u,v;
    Pattern(int w,int h):W(w),H(h),BW(w+640),BH(h+360),y(size_t(BW)*BH),u(size_t(BW/2)*(BH/2)),v(u.size()){
        sr::testPattern(y.data(),BW,BH);
        for(int j=0;j<BH/2;j++)for(int i=0;i<BW/2;i++){
            u[size_t(j)*(BW/2)+i]=uint8_t(128+60*std::sin(i*0.021)*std::cos(j*0.017)+(((i/40)+(j/40))%2?25:-25));
            v[size_t(j)*(BW/2)+i]=uint8_t(std::clamp(128+70*std::cos(i*0.013+j*0.009)+((i%53)<3?-60:0),0.0,255.0));
        }
    }
    film::Frame frame(long i)const{
        const int dx=int((i*4)%640)&~1,dy=int((i*2)%360)&~1;
        film::Frame f;f.width=W;f.height=H;f.y=y.data()+size_t(dy)*BW+dx;f.yStride=BW;
        f.u=u.data()+size_t(dy/2)*(BW/2)+dx/2;f.v=v.data()+size_t(dy/2)*(BW/2)+dx/2;f.uvStride=BW/2;f.uvStep=1;
        return f;
    }
};

struct Thermal{
    AThermalManager* m=AThermal_acquireManager();
    ~Thermal(){if(m)AThermal_releaseManager(m);}
    int status()const{return m?int(AThermal_getCurrentThermalStatus(m)):-1;}
    float headroom()const{return m?AThermal_getThermalHeadroom(m,0):NAN;}
};

static film::EncoderOptions variant(const std::string& v){
    film::EncoderOptions o;
    if(v=="rate"||v=="rate-bg"||v=="rate-rt")o.operatingRate=1000;
    else if(v!="plain")throw std::runtime_error("unknown variant "+v);
    if(v=="rate-bg")o.priority=1;
    if(v=="rate-rt")o.priority=0;
    return o;
}
static int openOut(const std::string& path){int fd=open(path.c_str(),O_CREAT|O_TRUNC|O_RDWR,0644);if(fd<0)throw std::runtime_error("cannot write "+path);return fd;}

// ------------------------------------------------------------------------------------------ selftest

static int selftest(){
    std::mt19937 rng(7);std::uniform_int_distribution<int> byte(0,255);int failures=0;
    const int sizes[][2]={{37,23},{64,16},{1920,1080}};
    for(auto& s:sizes){
        const int W=s[0],H=s[1];
        std::vector<uint8_t> lr(size_t(W)*H),det(size_t(W)*H*4),ai(size_t(4)*W*H),plain(ai.size());
        for(auto& v:lr)v=uint8_t(byte(rng));
        for(size_t i=0;i<det.size();i++)det[i]=uint8_t(i%97==0?(i%2?0:255):128+(byte(rng)-128)/3);
        for(int x=0;x<W;x+=5)lr[x]=255; // hard edges for the clamp
        std::vector<uint16_t> tmp;
        film::composeLuma(lr.data(),W,W,H,det.data(),ai.data(),2*W,0,H,tmp);
        film::composeLuma(lr.data(),W,W,H,nullptr,plain.data(),2*W,0,H,tmp);
        long bad=0,badPlain=0;
        for(int Y=0;Y<2*H;Y++)for(int X=0;X<2*W;X++){
            const double sx=X*0.5-0.25,sy=Y*0.5-0.25;const int x0=int(std::floor(sx)),y0=int(std::floor(sy));const double fx=sx-x0,fy=sy-y0;
            auto at=[&](int x,int y){return double(lr[size_t(std::clamp(y,0,H-1))*W+std::clamp(x,0,W-1)]);};
            const double base=(at(x0,y0)*(1-fx)+at(x0+1,y0)*fx)*(1-fy)+(at(x0,y0+1)*(1-fx)+at(x0+1,y0+1)*fx)*fy;
            const int d=int(det[(size_t(Y/2)*W+X/2)*4+(Y%2)*2+X%2])-128;
            const int ref=int(std::clamp(std::floor(base+d+0.5),0.0,255.0)),refPlain=int(std::clamp(std::floor(base+0.5),0.0,255.0));
            bad+=ai[size_t(Y)*2*W+X]!=ref;badPlain+=plain[size_t(Y)*2*W+X]!=refPlain;
        }
        // Chroma, planar and interleaved output.
        const int w=(W+1)/2,h=(H+1)/2;
        std::vector<uint8_t> c(size_t(w)*h),outP(size_t(4)*w*h),outI(size_t(8)*w*h);
        for(auto& v:c)v=uint8_t(byte(rng));
        film::composeChroma(c.data(),1,w,w,h,outP.data(),1,2*w,0,2*h,tmp);
        film::composeChroma(c.data(),1,w,w,h,outI.data()+1,2,4*w,0,2*h,tmp);
        long badC=0;
        for(int q=0;q<2*h;q++)for(int p=0;p<2*w;p++){
            const double sx=p*0.5-0.125,sy=q*0.5-0.25;const int x0=int(std::floor(sx)),y0=int(std::floor(sy));const double fx=sx-x0,fy=sy-y0;
            auto at=[&](int x,int y){return double(c[size_t(std::clamp(y,0,h-1))*w+std::clamp(x,0,w-1)]);};
            const double val=(at(x0,y0)*(1-fx)+at(x0+1,y0)*fx)*(1-fy)+(at(x0,y0+1)*(1-fx)+at(x0+1,y0+1)*fx)*fy;
            const int ref=int(std::floor(val+0.5));
            badC+=(outP[size_t(q)*2*w+p]!=ref)+(outI[size_t(q)*4*w+2*p+1]!=ref);
        }
        std::printf("%4dx%-4d luma AI: %ld wrong, luma bilinear: %ld wrong, chroma: %ld wrong\n",W,H,bad,badPlain,badC);
        failures+=bad+badPlain+badC>0;
    }
    // Speed of one full 1080p -> 4K compose on the pool used by the pipeline.
    Pattern pat(1920,1080);film::Pool pool(3);
    std::vector<uint8_t> det(size_t(1920)*1080*4,130),Y(size_t(3840)*2160),UV(size_t(3840)*1080);
    film::Planes o;o.y=Y.data();o.yStride=3840;o.u=UV.data();o.v=UV.data()+1;o.uvStride=3840;o.uvStep=2;
    std::vector<double> t;for(int i=0;i<20;i++){double t0=film::nowMs();film::compose(pool,pat.frame(i),det.data(),o);t.push_back(film::nowMs()-t0);}
    std::printf("compose 1920x1080 -> 3840x2160 (NV12) on %d threads: %.2f ms per frame\n",pool.size(),sr::median(t));
    std::printf(failures?"SELFTEST FAILED\n":"selftest OK\n");
    return failures?1:0;
}

// ------------------------------------------------------------------------------------------ NPU sweep

static int npuSweep(int W,int H){
    auto devs=sr::accelerators();
    std::printf("accelerators:");for(auto& d:devs)std::printf(" %s",d.name.c_str());std::printf("\nint8 per-channel graphs at %dx%d -> %dx%d\n",W,H,2*W,2*H);
    const char* shapes[]={"1,16,16,16,4","1,24,24,24,24,4","1,32,32,32,32,32,4","1,32,32,32,32,32,32,32,4","1,48,48,48,48,48,4","1,64,64,64,64,4"};
    for(const char* s:shapes){
        RandomModel m(widths(s));bool ran=false;
        for(auto& d:devs){
            try{
                sr::Net net(m.model,sr::Q8_CHANNEL,W,H,d,cacheDir());
                if(!net.supported){std::printf("%-28s %s: %s, not supported\n",s,d.name.c_str(),net.log.c_str());continue;}
                double mean=0;int worst=0;const double bad=net.verify(&mean,&worst,96);
                sr::testPattern(net.in,W,H);
                std::vector<double> t,hw;for(int i=0;i<12;i++){t.push_back(net.run());hw.push_back(net.hwMs);}
                t.erase(t.begin(),t.begin()+2);hw.erase(hw.begin(),hw.begin()+2);
                const double ms=sr::median(t);
                std::printf("%-28s %6d MAC/px  %-16s compile %6.0f ms  %7.2f ms (hw %6.2f)  %6.1f fps  err mean %.3f max %d %s\n",
                    s,m.model.macsPerPixel,d.name.c_str(),net.compileMs,ms,sr::median(hw),1000/ms,mean,worst,bad<=0.01&&mean<=1.0?"OK":"WRONG");
                std::fflush(stdout);ran=true;break;
            }catch(const std::exception& e){std::printf("%-28s %s: %s\n",s,d.name.c_str(),e.what());}
        }
        if(!ran)std::printf("%-28s no accelerator ran it\n",s);
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ encoder speed

static int encBench(double seconds,const std::string& which){
    Pattern pat(1920,1080);film::Pool pool(3);
    std::vector<std::string> list=which=="all"?std::vector<std::string>{"plain","rate","rate-bg","rate-rt"}:std::vector<std::string>{which};
    for(auto& v:list){
        const std::string path=std::string(kDir)+"/film-enc-"+v+".mp4";const int fd=openOut(path);
        try{
            film::Mp4Writer mp4(fd);const int track=mp4.reserve();film::Encoder enc(variant(v),mp4,track);
            std::printf("%-8s %s, colour format %d, stride %d, slice height %d%s%s\n",v.c_str(),enc.name.c_str(),enc.colorFormat,enc.stride,enc.sliceHeight,enc.note.empty()?"":", ",enc.note.c_str());
            const double t0=film::nowMs();double composeMs=0;long i=0;
            for(;film::nowMs()-t0<seconds*1000;i++){
                film::Planes p;if(!enc.begin(p))throw std::runtime_error("no encoder input buffer within 2 s");
                const double c0=film::nowMs();film::compose(pool,pat.frame(i),nullptr,p);composeMs+=film::nowMs()-c0;
                enc.submit(pts(i,24));
            }
            enc.finish(pts(i,24));const double el=(film::nowMs()-t0)/1000;mp4.finish();
            std::printf("%-8s %ld frames in %.1f s = %.1f fps | compose %.1f ms | waiting for the encoder %.1f ms per frame | %.1f Mbit/s | %s\n",
                v.c_str(),enc.frames,el,enc.frames/el,composeMs/std::max(1L,i),enc.waitMs/std::max(1L,i),enc.bytes*8/(enc.frames/24.0)/1e6,path.c_str());
            std::fflush(stdout);
        }catch(const std::exception& e){std::printf("%-8s FAILED: %s\n",v.c_str(),e.what());}
        close(fd);
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ whole pipeline

static int pipeBench(const std::string& spec,double seconds,const std::string& v){
    const int W=1920,H=1080,cw=W/2,ch=H/2;const double fps=24;
    const srmodel::Model* model=spec.find(',')==std::string::npos?film::findModel(spec):nullptr;std::unique_ptr<RandomModel> random;
    if(!model){random=std::make_unique<RandomModel>(widths(spec));model=&random->model;}
    std::unique_ptr<sr::Net> net[2];
    for(auto& d:sr::accelerators()){
        try{
            auto n=std::make_unique<sr::Net>(*model,sr::Q8_CHANNEL,W,H,d,cacheDir());
            if(!n->supported)continue;
            double mean=0;int worst=0;if(n->verify(&mean,&worst,96)>0.01||mean>1.0)continue;
            net[0]=std::move(n);net[1]=std::make_unique<sr::Net>(*model,sr::Q8_CHANNEL,W,H,d,cacheDir());break;
        }catch(const std::exception& e){std::printf("%s: %s\n",d.name.c_str(),e.what());}
    }
    if(!net[0])throw std::runtime_error("no accelerator runs "+spec);
    std::printf("model %s (%d MAC/px) on %s, two NPU buffers\n",model->name,model->macsPerPixel,net[0]->dev.name.c_str());

    Pattern pat(W,H);film::Pool pool(3);Thermal thermal;
    const std::string path=std::string(kDir)+"/film-pipe.mp4";const int fd=openOut(path);
    film::Mp4Writer mp4(fd);const int track=mp4.reserve();film::Encoder enc(variant(v),mp4,track);
    std::printf("encoder %s (%s), colour format %d, stride %d, slice height %d%s%s\n",enc.name.c_str(),v.c_str(),enc.colorFormat,enc.stride,enc.sliceHeight,enc.note.empty()?"":", ",enc.note.c_str());

    // NPU thread: copies the "decoded" frame into a free NPU buffer and runs the network on it.
    struct Slot{long frame=-1;bool ready=false;double npuMs=0,hwMs=0;std::vector<uint8_t> u,v;};
    Slot slot[2];for(auto& s:slot){s.u.resize(size_t(cw)*ch);s.v.resize(s.u.size());}
    std::mutex m;std::condition_variable cv;bool stop=false;std::string npuError;
    std::thread npu([&]{
        try{
            for(long i=0;;i++){
                const int s=int(i&1);
                {std::unique_lock<std::mutex> l(m);cv.wait(l,[&]{return stop||!slot[s].ready;});if(stop)return;}
                const film::Frame f=pat.frame(i);
                for(int y=0;y<H;y++)std::memcpy(net[s]->in+size_t(y)*W,f.y+size_t(y)*f.yStride,W);
                for(int y=0;y<ch;y++){std::memcpy(slot[s].u.data()+size_t(y)*cw,f.u+size_t(y)*f.uvStride,cw);std::memcpy(slot[s].v.data()+size_t(y)*cw,f.v+size_t(y)*f.uvStride,cw);}
                const double ms=net[s]->run();
                {std::lock_guard<std::mutex> l(m);slot[s].frame=i;slot[s].npuMs=ms;slot[s].hwMs=net[s]->hwMs;slot[s].ready=true;}
                cv.notify_all();
            }
        }catch(const std::exception& e){std::lock_guard<std::mutex> l(m);npuError=e.what();stop=true;cv.notify_all();}
    });

    // This thread: compose the 4K frame straight into the encoder's buffer, then encode.
    const double start=film::nowMs(),bootStart=bootMs();
    double winStart=start,winBoot=bootStart;long winFrames=0;double npuSum=0,hwSum=0,composeSum=0,npuWaitSum=0,encWaitBase=0;
    double allNpu=0,allCompose=0,allNpuWait=0;long i=0;
    std::printf("   time    fps | NPU ms (hw) | waiting for NPU | compose ms | waiting for encoder | thermal status / headroom | suspended\n");
    try{
        for(;film::nowMs()-start<seconds*1000;i++){
            const int s=int(i&1);const double w0=film::nowMs();
            {std::unique_lock<std::mutex> l(m);cv.wait(l,[&]{return stop||(slot[s].ready&&slot[s].frame==i);});if(stop)throw std::runtime_error("NPU: "+npuError);}
            const double w1=film::nowMs();
            film::Planes p;if(!enc.begin(p))throw std::runtime_error("no encoder input buffer within 2 s");
            film::Frame f;f.y=net[s]->in;f.yStride=W;f.u=slot[s].u.data();f.v=slot[s].v.data();f.uvStride=cw;f.uvStep=1;f.width=W;f.height=H;
            const double c0=film::nowMs();film::compose(pool,f,net[s]->out,p);const double c1=film::nowMs();
            enc.submit(pts(i,fps));
            const double npuMs=slot[s].npuMs,hwMs=slot[s].hwMs;
            {std::lock_guard<std::mutex> l(m);slot[s].ready=false;}
            cv.notify_all();
            winFrames++;npuSum+=npuMs;hwSum+=hwMs;composeSum+=c1-c0;npuWaitSum+=w1-w0;allNpu+=npuMs;allCompose+=c1-c0;allNpuWait+=w1-w0;
            const double now=film::nowMs();
            if(now-winStart>=10000){
                const double boot=bootMs(),suspended=std::max(0.0,(boot-winBoot)-(now-winStart));
                std::printf("%6.0f s %6.1f | %5.2f (%5.2f) | %15.2f | %10.2f | %19.2f | %d / %.2f | %.1f s\n",(now-start)/1000,winFrames*1000/(now-winStart),
                    npuSum/winFrames,hwSum/winFrames,npuWaitSum/winFrames,composeSum/winFrames,(enc.waitMs-encWaitBase)/winFrames,thermal.status(),thermal.headroom(),suspended/1000);
                std::fflush(stdout);
                winStart=now;winBoot=boot;winFrames=0;npuSum=hwSum=composeSum=npuWaitSum=0;encWaitBase=enc.waitMs;
            }
        }
    }catch(...){{std::lock_guard<std::mutex> l(m);stop=true;}cv.notify_all();npu.join();throw;}
    {std::lock_guard<std::mutex> l(m);stop=true;}cv.notify_all();npu.join();
    enc.finish(pts(i,fps));const double el=(film::nowMs()-start)/1000;mp4.finish();close(fd);
    struct stat st{};stat(path.c_str(),&st);
    std::printf("\n%ld frames in %.1f s = %.1f fps (a 2-hour 24 fps film: %.1f hours) | NPU %.2f ms | compose %.2f ms | waiting for NPU %.2f ms | encoder wait %.2f ms\n",
        enc.frames,el,enc.frames/el,2*24/(enc.frames/el),allNpu/std::max(1L,i),allCompose/std::max(1L,i),allNpuWait/std::max(1L,i),enc.waitMs/std::max(1L,i));
    std::printf("wrote %s: %.1f MB, %.1f Mbit/s at 24 fps\n",path.c_str(),st.st_size/1e6,enc.bytes*8/(enc.frames/fps)/1e6);
    return 0;
}

// ------------------------------------------------------------------------------------------ real files

static std::string hms(double s){
    if(!(s>=0)||s>1e7)return "--:--:--";
    char b[32];const long t=long(s+0.5);std::snprintf(b,sizeof b,"%ld:%02ld:%02ld",t/3600,t/60%60,t%60);return b;
}

static int probe(const char* path){
    const int fd=open(path,O_RDONLY);if(fd<0)throw std::runtime_error(std::string("cannot read ")+path);
    struct stat st{};fstat(fd,&st);
    AMediaExtractor* ex=AMediaExtractor_new();
    film::check(AMediaExtractor_setDataSourceFd(ex,fd,0,st.st_size),"open");
    const size_t n=AMediaExtractor_getTrackCount(ex);
    struct Stat{bool video=false;long samples=0,sync=0;int64_t first=INT64_MAX,last=INT64_MIN;long long bytes=0;std::vector<int64_t> times;};
    std::vector<Stat> s(n);
    for(size_t i=0;i<n;i++){
        AMediaFormat* f=AMediaExtractor_getTrackFormat(ex,i);const char* m=nullptr;AMediaFormat_getString(f,AMEDIAFORMAT_KEY_MIME,&m);
        s[i].video=m&&std::string(m).rfind("video/",0)==0;
        std::printf("track %zu: %s\n",i,AMediaFormat_toString(f));AMediaFormat_delete(f);
        AMediaExtractor_selectTrack(ex,i);
    }
    const double t0=film::nowMs();
    for(;;){
        const int ti=AMediaExtractor_getSampleTrackIndex(ex);if(ti<0)break;
        Stat& x=s[size_t(ti)];const int64_t t=AMediaExtractor_getSampleTime(ex);
        x.samples++;x.sync+=(AMediaExtractor_getSampleFlags(ex)&AMEDIAEXTRACTOR_SAMPLE_FLAG_SYNC)?1:0;
        x.first=std::min(x.first,t);x.last=std::max(x.last,t);x.bytes+=std::max<ssize_t>(0,AMediaExtractor_getSampleSize(ex));
        if(x.video)x.times.push_back(t);
        AMediaExtractor_advance(ex);
    }
    for(size_t i=0;i<n;i++){
        Stat& x=s[i];if(!x.samples){std::printf("track %zu: no samples\n",i);continue;}
        const double span=(x.last-x.first)/1e6;
        std::printf("track %zu: %ld samples (%ld sync), %.3f .. %.3f s, %.2f Mbit/s",i,x.samples,x.sync,x.first/1e6,x.last/1e6,span>0?x.bytes*8/span/1e6:0.0);
        if(x.video&&x.times.size()>2){
            std::sort(x.times.begin(),x.times.end());std::vector<int64_t> d;
            for(size_t k=1;k<x.times.size();k++)d.push_back(x.times[k]-x.times[k-1]);
            const int64_t maxGap=*std::max_element(d.begin(),d.end());const long dup=long(std::count(d.begin(),d.end(),0));
            std::nth_element(d.begin(),d.begin()+d.size()/2,d.end());
            std::printf(", frame interval %.3f ms (%.3f fps), largest gap %.1f ms, duplicate times %ld",d[d.size()/2]/1e3,1e6/d[d.size()/2],maxGap/1e3,dup);
        }
        std::printf("\n");
    }
    std::printf("read in %.1f s\n",(film::nowMs()-t0)/1000);
    AMediaExtractor_delete(ex);close(fd);return 0;
}

// Ctrl-C, kill, or the adb connection closing (SIGHUP): stop and close the MP4 so it stays playable.
static std::atomic<bool> gStop{false};
static void onStopSignal(int){gStop.store(true);}

static int runFile(int argc,char** argv){
    film::Options o;o.cacheDir=cacheDir();
    std::signal(SIGINT,onStopSignal);std::signal(SIGTERM,onStopSignal);
    struct sigaction hup{};sigaction(SIGHUP,nullptr,&hup);
    if(hup.sa_handler!=SIG_IGN)std::signal(SIGHUP,onStopSignal); // under nohup the job keeps running instead
    std::signal(SIGPIPE,SIG_IGN); // output to a closed adb shell must not end the process
    o.cancel=&gStop;
    for(int i=4;i<argc;i++){
        const std::string a=argv[i];
        if(a=="--start"&&i+1<argc)o.start=std::atof(argv[++i]);
        else if(a=="--seconds"&&i+1<argc)o.seconds=std::atof(argv[++i]);
        else if(a=="--plain")o.plain=true;
        else if(a=="--steady")o.steady=true;
        else if(a=="--reencode-audio")o.reencodeAudio=true;
        else if(a=="--bitrate"&&i+1<argc)o.bitrate=std::atoi(argv[++i]);
        else if(a=="--model"&&i+1<argc){
            const std::string name=argv[++i];
            if(!(o.model=film::findModel(name)))throw std::runtime_error("unknown model "+name);
        }else throw std::runtime_error("unknown option "+a);
    }
    std::string base=argv[3];if(base.size()>4&&base.compare(base.size()-4,4,".mp4")==0)base.resize(base.size()-4);
    o.openSubtitle=[&](const std::string& language,int number){ // film.tur.srt, film.tur.2.srt, film.eng.srt
        const std::string path=base+"."+language+(number>1?"."+std::to_string(number):"")+".srt";
        return open(path.c_str(),O_CREAT|O_TRUNC|O_WRONLY,0644);
    };
    Thermal thermal;const double t0=film::nowMs();double lastPrint=0;
    o.progress=[&](const film::Progress& p){
        const double now=film::nowMs();if(now-lastPrint<10000)return;lastPrint=now;
        const double rate=p.position/std::max(1e-3,(now-t0)/1000); // seconds of film per second
        std::printf("%5.1f%%  %s / %s  %5.1f fps  NPU %5.2f ms  compose %4.2f ms  left %s  thermal %d\n",100*p.position/std::max(1e-3,p.length),
            hms(p.position).c_str(),hms(p.length).c_str(),p.fps,p.npuMs,p.composeMs,hms((p.length-p.position)/std::max(1e-6,rate)).c_str(),thermal.status());
        std::fflush(stdout);
    };
    const int in=open(argv[2],O_RDONLY);if(in<0)throw std::runtime_error(std::string("cannot read ")+argv[2]);
    const int out=openOut(argv[3]);
    int rc=0;
    try{std::printf("%s",film::transcode(in,out,o).c_str());}
    catch(const std::exception& e){std::printf("FAILED: %s\n",e.what());rc=1;}
    close(in);close(out);
    struct stat st{};stat(argv[3],&st);
    std::printf("wrote %s: %.1f MB in %s\n",argv[3],st.st_size/1e6,hms((film::nowMs()-t0)/1000).c_str());
    return rc;
}

// Raw luma dumps for the PC tools: OUT holds W*H bytes per frame, OUT.txt "W H" and then "index pts" per
// frame, index = frame number from the timestamp (the same in a file and its half-size copies).
struct LumaDump{
    FILE* raw=nullptr;FILE* txt=nullptr;bool header=false;
    explicit LumaDump(const std::string& path){
        if(path.empty())return;
        raw=std::fopen(path.c_str(),"wb");txt=std::fopen((path+".txt").c_str(),"w");
        if(!raw||!txt)throw std::runtime_error("cannot write "+path);
    }
    ~LumaDump(){if(raw)std::fclose(raw);if(txt)std::fclose(txt);}
    void add(long index,int64_t pts,const uint8_t* y,int row,int W,int H){
        if(!raw)return;
        if(!header){std::fprintf(txt,"%d %d\n",W,H);header=true;}
        for(int r=0;r<H;r++)std::fwrite(y+size_t(r)*row,1,size_t(W),raw);
        std::fprintf(txt,"%ld %lld\n",index,(long long)pts);
    }
};

// Decodes FILE and dumps the luma of every EVERY-th frame (by frame number) inside [start, start+seconds).
static int dumpFrames(int argc,char** argv){
    const char* in=argv[2];const std::string outPath=argv[3];long every=1;double start=0,seconds=0;
    for(int i=4;i+1<argc;i+=2){const std::string a=argv[i];if(a=="--every")every=std::atol(argv[i+1]);else if(a=="--start")start=std::atof(argv[i+1]);else if(a=="--seconds")seconds=std::atof(argv[i+1]);else throw std::runtime_error("unknown option "+a);}
    const int fd=open(in,O_RDONLY);if(fd<0)throw std::runtime_error(std::string("cannot read ")+in);
    struct stat st{};fstat(fd,&st);
    AMediaExtractor* ex=AMediaExtractor_new();film::check(AMediaExtractor_setDataSourceFd(ex,fd,0,st.st_size),"open");
    int video=-1;AMediaFormat* vf=nullptr;std::string mime;
    for(size_t i=0;i<AMediaExtractor_getTrackCount(ex)&&video<0;i++){
        AMediaFormat* f=AMediaExtractor_getTrackFormat(ex,i);const char* m=nullptr;AMediaFormat_getString(f,AMEDIAFORMAT_KEY_MIME,&m);
        if(m&&std::string(m).rfind("video/",0)==0){video=int(i);vf=f;mime=m;}else AMediaFormat_delete(f);
    }
    if(video<0)throw std::runtime_error("no video track");
    AMediaExtractor_selectTrack(ex,size_t(video));
    double fps=24;{int32_t v=0;if(AMediaFormat_getInt32(vf,AMEDIAFORMAT_KEY_FRAME_RATE,&v)&&v>0)fps=v;}
    const int64_t startUs=int64_t(start*1e6),endUs=seconds>0?startUs+int64_t(seconds*1e6):INT64_MAX;
    if(startUs>0)AMediaExtractor_seekTo(ex,startUs,AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
    AMediaCodec* dec=AMediaCodec_createDecoderByType(mime.c_str());
    AMediaFormat* df=AMediaFormat_new();AMediaFormat_copy(df,vf);AMediaFormat_setInt32(df,AMEDIAFORMAT_KEY_COLOR_FORMAT,0x7F420888);
    film::check(AMediaCodec_configure(dec,df,nullptr,nullptr,0),"decoder");AMediaFormat_delete(df);film::check(AMediaCodec_start(dec),"decoder start");
    LumaDump dump(outPath);film::YuvLayout L;int cl=0,ct=0,W=0,H=0;bool inputDone=false;long dumped=0;
    // Sparse frames: jump to the key frame before each wanted frame and decode only up to it, instead of
    // decoding the whole file (12x less work at every 300th frame with 2-second key frame intervals).
    int64_t durationUs=0;AMediaFormat_getInt64(vf,AMEDIAFORMAT_KEY_DURATION,&durationUs);
    if(every>=48&&startUs==0&&endUs==INT64_MAX&&durationUs>0){
        for(long target=0;target*1e6/fps<durationUs;target+=every){
            const int64_t want=int64_t(std::llround(target*1e6/fps));
            AMediaExtractor_seekTo(ex,want,AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);AMediaCodec_flush(dec);inputDone=false;
            for(bool found=false;!found;){
                while(!inputDone){ // keep every free input buffer filled
                    const ssize_t i=AMediaCodec_dequeueInputBuffer(dec,0);
                    if(i<0)break;{
                        size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(dec,size_t(i),&cap);
                        const ssize_t n=AMediaExtractor_readSampleData(ex,b,cap);const int64_t t=AMediaExtractor_getSampleTime(ex);
                        if(n<0){AMediaCodec_queueInputBuffer(dec,size_t(i),0,0,0,AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);inputDone=true;}
                        else{AMediaCodec_queueInputBuffer(dec,size_t(i),0,size_t(n),uint64_t(std::max<int64_t>(0,t)),0);AMediaExtractor_advance(ex);}
                    }
                }
                AMediaCodecBufferInfo info{};const ssize_t o=AMediaCodec_dequeueOutputBuffer(dec,&info,5000);
                if(o==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){AMediaFormat* f=AMediaCodec_getOutputFormat(dec);L=film::yuvLayout(f);int l,t,r,b;film::cropOf(f,l,t,r,b);AMediaFormat_delete(f);cl=l;ct=t;W=(r-l+1)&~1;H=(b-t+1)&~1;continue;}
                if(o<0)continue;
                const long index=long(std::llround(info.presentationTimeUs*fps/1e6));
                if(index==target&&!(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM)){
                    size_t size=0;const uint8_t* d=AMediaCodec_getOutputBuffer(dec,size_t(o),&size)+info.offset;
                    dump.add(index,info.presentationTimeUs,d+L.y+size_t(ct)*L.yRow+cl,L.yRow,W,H);dumped++;found=true;
                }
                if(index>target||(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM))found=true; // missing frame: go on
                AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);
            }
        }
        std::printf("dumped %ld frames of %dx%d to %s (key-frame jumps)\n",dumped,W,H,outPath.c_str());
        AMediaCodec_stop(dec);AMediaCodec_delete(dec);AMediaFormat_delete(vf);AMediaExtractor_delete(ex);close(fd);
        return 0;
    }
    for(;;){
        while(!inputDone){ // keep every free input buffer filled
            const ssize_t i=AMediaCodec_dequeueInputBuffer(dec,0);
            if(i<0)break;{
                size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(dec,size_t(i),&cap);
                const ssize_t n=AMediaExtractor_readSampleData(ex,b,cap);const int64_t t=AMediaExtractor_getSampleTime(ex);
                if(n<0||(endUs!=INT64_MAX&&t>endUs+1000000)){AMediaCodec_queueInputBuffer(dec,size_t(i),0,0,0,AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);inputDone=true;}
                else{AMediaCodec_queueInputBuffer(dec,size_t(i),0,size_t(n),uint64_t(std::max<int64_t>(0,t)),0);AMediaExtractor_advance(ex);}
            }
        }
        AMediaCodecBufferInfo info{};const ssize_t o=AMediaCodec_dequeueOutputBuffer(dec,&info,5000);
        if(o==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){AMediaFormat* f=AMediaCodec_getOutputFormat(dec);L=film::yuvLayout(f);int l,t,r,b;film::cropOf(f,l,t,r,b);AMediaFormat_delete(f);cl=l;ct=t;W=(r-l+1)&~1;H=(b-t+1)&~1;continue;}
        if(o<0)continue;
        if(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM){AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);break;}
        const int64_t pts=info.presentationTimeUs;const long index=long(std::llround(pts*fps/1e6));
        if(pts>=startUs&&pts<endUs&&index%every==0){
            size_t size=0;const uint8_t* d=AMediaCodec_getOutputBuffer(dec,size_t(o),&size)+info.offset;
            dump.add(index,pts,d+L.y+size_t(ct)*L.yRow+cl,L.yRow,W,H);dumped++;
        }
        AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);
    }
    std::printf("dumped %ld frames of %dx%d to %s\n",dumped,W,H,outPath.c_str());
    AMediaCodec_stop(dec);AMediaCodec_delete(dec);AMediaFormat_delete(vf);AMediaExtractor_delete(ex);close(fd);
    return 0;
}

// Half-size copies for training and quality tests: every frame 2x2-averaged (luma and chroma) and encoded
// as H.264 at each given bit rate, with the source's timestamps. OUT gets "-<kbit>k.mp4" per bit rate.
// With DUMP, the full-size luma of every EVERY-th frame is written as well (see LumaDump).
static int degrade(const char* in,const std::string& outBase,const std::string& rates,long every=0,const std::string& dumpPath=""){
    std::vector<int> bitrates;{size_t p=0;while(p<rates.size()){size_t q=rates.find(',',p);if(q==std::string::npos)q=rates.size();bitrates.push_back(std::stoi(rates.substr(p,q-p)));p=q+1;}}
    const int fd=open(in,O_RDONLY);if(fd<0)throw std::runtime_error(std::string("cannot read ")+in);
    struct stat st{};fstat(fd,&st);
    AMediaExtractor* ex=AMediaExtractor_new();film::check(AMediaExtractor_setDataSourceFd(ex,fd,0,st.st_size),"open");
    int video=-1;AMediaFormat* vf=nullptr;std::string mime;
    for(size_t i=0;i<AMediaExtractor_getTrackCount(ex)&&video<0;i++){
        AMediaFormat* f=AMediaExtractor_getTrackFormat(ex,i);const char* m=nullptr;AMediaFormat_getString(f,AMEDIAFORMAT_KEY_MIME,&m);
        if(m&&std::string(m).rfind("video/",0)==0){video=int(i);vf=f;mime=m;}else AMediaFormat_delete(f);
    }
    if(video<0)throw std::runtime_error("no video track");
    AMediaExtractor_selectTrack(ex,size_t(video));
    double fps=24;{int32_t v=0;if(AMediaFormat_getInt32(vf,AMEDIAFORMAT_KEY_FRAME_RATE,&v)&&v>0)fps=v;}
    AMediaCodec* dec=AMediaCodec_createDecoderByType(mime.c_str());
    AMediaFormat* df=AMediaFormat_new();AMediaFormat_copy(df,vf);AMediaFormat_setInt32(df,AMEDIAFORMAT_KEY_COLOR_FORMAT,0x7F420888);
    film::check(AMediaCodec_configure(dec,df,nullptr,nullptr,0),"decoder");AMediaFormat_delete(df);film::check(AMediaCodec_start(dec),"decoder start");
    struct Out{int fd;std::unique_ptr<film::Mp4Writer> mp4;int slot;std::unique_ptr<film::Encoder> enc;std::string path;};
    std::vector<Out> outs;
    for(int b:bitrates){Out o;o.path=outBase+"-"+std::to_string(b/1000)+"k.mp4";o.fd=openOut(o.path);o.mp4=std::make_unique<film::Mp4Writer>(o.fd);o.slot=o.mp4->reserve();outs.push_back(std::move(o));}
    film::YuvLayout L;int cl=0,ct=0,W=0,H=0;bool inputDone=false;long frames=0;int64_t last=0;const double t0=film::nowMs();double lastPrint=t0;
    LumaDump dump(every>0?dumpPath:"");
    for(;;){
        while(!inputDone){ // keep every free input buffer filled
            const ssize_t i=AMediaCodec_dequeueInputBuffer(dec,0);
            if(i<0)break;{
                size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(dec,size_t(i),&cap);
                const ssize_t n=AMediaExtractor_readSampleData(ex,b,cap);
                if(n<0){AMediaCodec_queueInputBuffer(dec,size_t(i),0,0,0,AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);inputDone=true;}
                else{AMediaCodec_queueInputBuffer(dec,size_t(i),0,size_t(n),uint64_t(std::max<int64_t>(0,AMediaExtractor_getSampleTime(ex))),0);AMediaExtractor_advance(ex);}
            }
        }
        AMediaCodecBufferInfo info{};const ssize_t o=AMediaCodec_dequeueOutputBuffer(dec,&info,5000);
        if(o==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){
            AMediaFormat* f=AMediaCodec_getOutputFormat(dec);L=film::yuvLayout(f);int l,t,r,b;film::cropOf(f,l,t,r,b);AMediaFormat_delete(f);
            cl=l;ct=t;
            if(!W){
                W=(r-l+1)&~3;H=(b-t+1)&~3;
                for(size_t k=0;k<outs.size();k++){
                    film::EncoderOptions eo;eo.mime="video/avc";eo.profile=8;eo.width=W/2;eo.height=H/2;eo.fps=fps;eo.bitrate=bitrates[k];
                    if(const char* m=std::getenv("FILM_LR_MIME")){eo.mime=m;eo.profile=eo.mime=="video/hevc"?1:8;}
                    if(const char* d=std::getenv("FILM_DECLARE_FPS")){const double f=std::atof(d);eo.bitrate=int(eo.bitrate*f/eo.fps);eo.fps=f;}
                    if(const char* b=std::getenv("FILM_BITRATE_MODE"))eo.bitrateMode=std::atoi(b);
                    eo.operatingRate=1000; // offline work: as fast as the codec can (about 25% faster here)
                    outs[k].enc=std::make_unique<film::Encoder>(eo,*outs[k].mp4,outs[k].slot);
                }
                std::printf("%dx%d -> %dx%d, %s, %s\n",W,H,W/2,H/2,L.text.c_str(),outs[0].enc->name.c_str());
            }
            continue;
        }
        if(o<0)continue;
        if(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM){AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);break;}
        size_t size=0;const uint8_t* d=AMediaCodec_getOutputBuffer(dec,size_t(o),&size)+info.offset;
        if(every>0){const long index=long(std::llround(info.presentationTimeUs*fps/1e6));if(index%every==0)dump.add(index,info.presentationTimeUs,d+L.y+size_t(ct)*L.yRow+cl,L.yRow,W,H);}
        for(auto& out:outs){
            film::Planes p;if(!out.enc->begin(p))throw std::runtime_error("encoder stalled");
            for(int y=0;y<H/2;y++){
                const uint8_t* r0=d+L.y+size_t(ct+2*y)*L.yRow+cl;const uint8_t* r1=r0+L.yRow;uint8_t* q=p.y+size_t(y)*p.yStride;
                for(int x=0;x<W/2;x++)q[x]=uint8_t((r0[2*x]+r0[2*x+1]+r1[2*x]+r1[2*x+1]+2)>>2);
            }
            for(int plane=0;plane<2;plane++){
                const size_t base=plane?L.v:L.u;uint8_t* dst=plane?p.v:p.u;
                for(int y=0;y<H/4;y++){
                    const uint8_t* r0=d+base+size_t(ct/2+2*y)*L.uvRow+size_t(cl/2)*L.uvStep;const uint8_t* r1=r0+L.uvRow;uint8_t* q=dst+size_t(y)*p.uvStride;
                    for(int x=0;x<W/4;x++){const size_t a=size_t(2*x)*L.uvStep,c=a+L.uvStep;q[size_t(x)*p.uvStep]=uint8_t((r0[a]+r0[c]+r1[a]+r1[c]+2)>>2);}
                }
            }
            out.enc->submit(info.presentationTimeUs);
        }
        AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);
        frames++;last=info.presentationTimeUs;
        if(const char* m=std::getenv("FILM_MAX_FRAMES"))if(frames>=std::atol(m))break;
        const double now=film::nowMs();
        if(now-lastPrint>10000){lastPrint=now;std::printf("%ld frames, %.0f s of video, %.1f fps\n",frames,last/1e6,frames*1000/(now-t0));std::fflush(stdout);}
    }
    for(auto& out:outs){out.enc->finish(last);out.enc.reset();out.mp4->finish();close(out.fd);std::printf("wrote %s\n",out.path.c_str());}
    std::printf("%ld frames in %.0f s\n",frames,(film::nowMs()-t0)/1000);
    AMediaCodec_stop(dec);AMediaCodec_delete(dec);AMediaFormat_delete(vf);AMediaExtractor_delete(ex);close(fd);
    return 0;
}

// A 10-bit test clip: [start, start+seconds) of an 8-bit video as HEVC Main10 from P010 input, so the
// pipeline's 10-bit path can be checked without a 10-bit film at hand.
static int make10(const char* in,const char* outPath,double start,double seconds){
    const int fd=open(in,O_RDONLY);if(fd<0)throw std::runtime_error(std::string("cannot read ")+in);
    struct stat st{};fstat(fd,&st);
    AMediaExtractor* ex=AMediaExtractor_new();film::check(AMediaExtractor_setDataSourceFd(ex,fd,0,st.st_size),"open");
    int video=-1;AMediaFormat* vf=nullptr;std::string mime;
    for(size_t i=0;i<AMediaExtractor_getTrackCount(ex)&&video<0;i++){
        AMediaFormat* f=AMediaExtractor_getTrackFormat(ex,i);const char* m=nullptr;AMediaFormat_getString(f,AMEDIAFORMAT_KEY_MIME,&m);
        if(m&&std::string(m).rfind("video/",0)==0){video=int(i);vf=f;mime=m;}else AMediaFormat_delete(f);
    }
    if(video<0)throw std::runtime_error("no video track");
    AMediaExtractor_selectTrack(ex,size_t(video));
    double fps=24;{int32_t v=0;if(AMediaFormat_getInt32(vf,AMEDIAFORMAT_KEY_FRAME_RATE,&v)&&v>0)fps=v;}
    const int64_t startUs=int64_t(start*1e6),endUs=startUs+int64_t(seconds*1e6);
    AMediaExtractor_seekTo(ex,startUs,AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
    AMediaCodec* dec=AMediaCodec_createDecoderByType(mime.c_str());
    AMediaFormat* df=AMediaFormat_new();AMediaFormat_copy(df,vf);AMediaFormat_setInt32(df,AMEDIAFORMAT_KEY_COLOR_FORMAT,0x7F420888);
    film::check(AMediaCodec_configure(dec,df,nullptr,nullptr,0),"decoder");AMediaFormat_delete(df);film::check(AMediaCodec_start(dec),"decoder start");
    const int ofd=openOut(outPath);film::Mp4Writer mp4(ofd);const int slot=mp4.reserve();std::unique_ptr<film::Encoder> enc;
    film::YuvLayout L;int cl=0,ct=0,W=0,H=0;bool inputDone=false;long frames=0;int64_t last=0;std::vector<uint8_t> y,u,v;
    for(;;){
        while(!inputDone){ // keep every free input buffer filled
            const ssize_t i=AMediaCodec_dequeueInputBuffer(dec,0);
            if(i<0)break;{
                size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(dec,size_t(i),&cap);
                const ssize_t n=AMediaExtractor_readSampleData(ex,b,cap);const int64_t t=AMediaExtractor_getSampleTime(ex);
                if(n<0||t>endUs+1000000){AMediaCodec_queueInputBuffer(dec,size_t(i),0,0,0,AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);inputDone=true;}
                else{AMediaCodec_queueInputBuffer(dec,size_t(i),0,size_t(n),uint64_t(std::max<int64_t>(0,t)),0);AMediaExtractor_advance(ex);}
            }
        }
        AMediaCodecBufferInfo info{};const ssize_t o=AMediaCodec_dequeueOutputBuffer(dec,&info,5000);
        if(o==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){
            AMediaFormat* f=AMediaCodec_getOutputFormat(dec);L=film::yuvLayout(f);int l,t,r,b;film::cropOf(f,l,t,r,b);AMediaFormat_delete(f);cl=l;ct=t;
            if(!W){
                W=(r-l+1)&~1;H=(b-t+1)&~1;y.resize(size_t(W)*H);u.resize(size_t(W/2)*(H/2));v.resize(u.size());
                film::EncoderOptions eo;eo.profile=2;eo.colorFormats={54};eo.width=W;eo.height=H;eo.fps=fps;eo.bitrate=12000000;
                enc=std::make_unique<film::Encoder>(eo,mp4,slot);
                std::printf("%s, P010 stride %d, slice height %d\n",enc->name.c_str(),enc->stride,enc->sliceHeight);
            }
            continue;
        }
        if(o<0)continue;
        if(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM){AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);break;}
        const int64_t pts=info.presentationTimeUs;
        if(pts>=startUs&&pts<endUs){
            size_t size=0;const uint8_t* d=AMediaCodec_getOutputBuffer(dec,size_t(o),&size)+info.offset;
            film::copyFrame(d,L,cl,ct,W,H,y.data(),u.data(),v.data());
            film::Planes p;if(!enc->begin(p))throw std::runtime_error("encoder stalled");
            for(int r=0;r<H;r++){uint16_t* q=reinterpret_cast<uint16_t*>(p.y+size_t(r)*p.yStride);for(int x=0;x<W;x++)q[x]=uint16_t(y[size_t(r)*W+x]<<8);}
            for(int r=0;r<H/2;r++){uint8_t* q=p.u+size_t(r)*p.uvStride;for(int x=0;x<W/2;x++){
                const uint16_t cu=uint16_t(u[size_t(r)*(W/2)+x]<<8),cv=uint16_t(v[size_t(r)*(W/2)+x]<<8);
                std::memcpy(q+size_t(x)*p.uvStep,&cu,2);std::memcpy(q+size_t(x)*p.uvStep+2,&cv,2);}}
            enc->submit(pts-startUs);frames++;last=pts-startUs;
        }
        AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);
    }
    if(enc)enc->finish(last);enc.reset();mp4.finish();close(ofd);
    std::printf("wrote %ld frames to %s\n",frames,outPath);
    AMediaCodec_stop(dec);AMediaCodec_delete(dec);AMediaFormat_delete(vf);AMediaExtractor_delete(ex);close(fd);
    return 0;
}

// How many samples the AAC encoder delays the sound: a click goes through the encoder and the decoder
// (without any delay hint) and comes out that much later. AudioTranscoder moves its timestamps by it.
static int aacDelay(int rate,int channels){
    const int click=rate/2,total=rate*3;
    std::vector<int16_t> pcm(size_t(total)*channels,0);for(int c=0;c<channels;c++)pcm[size_t(click)*channels+c]=30000;
    AMediaCodec* enc=AMediaCodec_createEncoderByType("audio/mp4a-latm");AMediaFormat* f=AMediaFormat_new();
    AMediaFormat_setString(f,AMEDIAFORMAT_KEY_MIME,"audio/mp4a-latm");AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_SAMPLE_RATE,rate);AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_CHANNEL_COUNT,channels);
    AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_BIT_RATE,192000);AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_AAC_PROFILE,2);
    film::check(AMediaCodec_configure(enc,f,nullptr,nullptr,AMEDIACODEC_CONFIGURE_FLAG_ENCODE),"encoder");AMediaFormat_delete(f);film::check(AMediaCodec_start(enc),"encoder start");
    std::vector<std::vector<uint8_t>> packets;AMediaFormat* out=nullptr;size_t fed=0;bool eos=false,done=false;
    while(!done){
        if(!eos){const ssize_t i=AMediaCodec_dequeueInputBuffer(enc,1000);if(i>=0){size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(enc,size_t(i),&cap);
            const size_t n=std::min(cap/(2*size_t(channels)),size_t(total)-fed);std::memcpy(b,pcm.data()+fed*channels,n*channels*2);
            AMediaCodec_queueInputBuffer(enc,size_t(i),0,n*channels*2,uint64_t(fed*1000000/rate),fed+n>=size_t(total)?AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM:0);fed+=n;eos=fed>=size_t(total);}}
        AMediaCodecBufferInfo info{};const ssize_t o=AMediaCodec_dequeueOutputBuffer(enc,&info,1000);
        if(o==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){out=AMediaCodec_getOutputFormat(enc);continue;}
        if(o<0)continue;
        size_t size=0;uint8_t* d=AMediaCodec_getOutputBuffer(enc,size_t(o),&size);
        if(!(info.flags&AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG)&&info.size>0)packets.emplace_back(d+info.offset,d+info.offset+info.size);
        AMediaCodec_releaseOutputBuffer(enc,size_t(o),false);done=info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM;
    }
    std::printf("encoder output format: %s\n",out?AMediaFormat_toString(out):"?");
    AMediaCodec* dec=AMediaCodec_createDecoderByType("audio/mp4a-latm");AMediaFormat* df=AMediaFormat_new();AMediaFormat_copy(df,out);
    film::check(AMediaCodec_configure(dec,df,nullptr,nullptr,0),"decoder");AMediaFormat_delete(df);film::check(AMediaCodec_start(dec),"decoder start");
    std::vector<int16_t> back;size_t next=0;eos=false;done=false;
    while(!done){
        if(!eos){const ssize_t i=AMediaCodec_dequeueInputBuffer(dec,1000);if(i>=0){size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(dec,size_t(i),&cap);
            if(next<packets.size()){std::memcpy(b,packets[next].data(),packets[next].size());AMediaCodec_queueInputBuffer(dec,size_t(i),0,packets[next].size(),uint64_t(next*1024*1000000/rate),0);next++;}
            else{AMediaCodec_queueInputBuffer(dec,size_t(i),0,0,0,AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);eos=true;}}}
        AMediaCodecBufferInfo info{};const ssize_t o=AMediaCodec_dequeueOutputBuffer(dec,&info,1000);
        if(o<0)continue;
        size_t size=0;const uint8_t* d=AMediaCodec_getOutputBuffer(dec,size_t(o),&size);
        const int16_t* s=reinterpret_cast<const int16_t*>(d+info.offset);back.insert(back.end(),s,s+info.size/2);
        AMediaCodec_releaseOutputBuffer(dec,size_t(o),false);done=info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM;
    }
    size_t peak=0;for(size_t k=0;k<back.size()/channels;k++)if(std::abs(back[k*channels])>std::abs(back[peak*channels]))peak=k;
    std::printf("%d Hz %d ch: %zu packets, %zu samples back, click at %d came out at %zu: delay %ld samples (%.1f ms)\n",rate,channels,packets.size(),back.size()/channels,click,peak,long(peak)-click,(long(peak)-click)*1000.0/rate);
    AMediaCodec_stop(enc);AMediaCodec_delete(enc);AMediaCodec_stop(dec);AMediaCodec_delete(dec);if(out)AMediaFormat_delete(out);
    return 0;
}

int main(int argc,char** argv){
    try{
        const std::string mode=argc>1?argv[1]:"";
        if(mode=="aacdelay")return aacDelay(argc>2?std::atoi(argv[2]):44100,argc>3?std::atoi(argv[3]):2);
        if(mode=="make10"&&argc>5)return make10(argv[2],argv[3],std::atof(argv[4]),std::atof(argv[5]));
        if(mode=="run"&&argc>3)return runFile(argc,argv);
        if(mode=="degrade"&&argc>3)return degrade(argv[2],argv[3],argc>4?argv[4]:"750000",argc>6?std::atol(argv[5]):0,argc>6?argv[6]:"");
        if(mode=="frames"&&argc>3)return dumpFrames(argc,argv);
        if(mode=="probe"&&argc>2)return probe(argv[2]);
        if(mode=="selftest")return selftest();
        if(mode=="npu")return npuSweep(argc>3?std::atoi(argv[2]):1920,argc>3?std::atoi(argv[3]):1080);
        if(mode=="enc")return encBench(argc>2?std::atof(argv[2]):20,argc>3?argv[3]:"all");
        if(mode=="pipe"&&argc>2)return pipeBench(argv[2],argc>3?std::atof(argv[3]):60,argc>4?argv[4]:"plain");
        std::printf("usage: film-test run IN OUT [--start S] [--seconds N] [--plain] [--model NAME] [--reencode-audio] [--bitrate BPS]\n"
                    "       film-test probe FILE | selftest | npu [W H] | enc [seconds] [plain|rate|rate-bg|rate-rt|all] | pipe MODEL [seconds] [variant]\n");
        return 2;
    }catch(const std::exception& e){std::printf("FAILED: %s\n",e.what());return 1;}
}
