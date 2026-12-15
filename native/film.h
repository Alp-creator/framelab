#pragma once
// The 1080p -> 4K film pipeline:
//
//   file -> extractor -> decoder (VPU) -> luma to the NPU (sr.h) -> CPU compose straight into the encoder's
//   input buffer -> HEVC encoder (VPU) -> MP4, with the audio and subtitle tracks carried alongside.
//
// Three threads: the reader feeds the decoder and copies audio/subtitles, the NPU thread takes decoded
// frames and runs the network, the encoding thread composes and encodes. Two NPU buffers let the network
// work on one frame while the previous one is composed.
//
// The compose step is exact integer arithmetic: the luma base is the same half-pixel bilinear x2 the
// training uses (tools/train_sr.py, up2), so the device output can be checked bit for bit against the
// PC simulation. Chroma is resampled x2 for MPEG-2 (left) chroma siting on both sides.
#include "sr.h"
#if __has_include("film_model.h")
#include "film_model.h" // networks trained on film (tools/train_sr.py --namespace filmmodel)
#define FILM_HAS_FILM_MODELS 1
#endif
#include <media/NdkMediaCodec.h>
#include <media/NdkMediaExtractor.h>
#include <media/NdkMediaFormat.h>
#include <media/NdkMediaMuxer.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace film {

inline double nowMs(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
inline void check(media_status_t s,const char* what){if(s!=AMEDIA_OK)throw std::runtime_error(std::string(what)+": media status "+std::to_string(int(s)));}

// A network by name; "" is the default for films: the first film model, or the game model before one exists.
inline const srmodel::Model* findModel(const std::string& name){
#ifdef FILM_HAS_FILM_MODELS
    for(int i=0;i<filmmodel::MODEL_COUNT;i++)if(name.empty()||name==filmmodel::MODELS[i]->name)return filmmodel::MODELS[i];
#endif
    for(int i=0;i<srmodel::MODEL_COUNT;i++)if(name.empty()||name==srmodel::MODELS[i]->name)return srmodel::MODELS[i];
    return nullptr;
}

// ------------------------------------------------------------------------------------------ thread pool

// Fixed helper threads; run() also works on the calling thread and returns when every index is done.
class Pool{
public:
    explicit Pool(int helpers){for(int i=0;i<helpers;i++)threads.emplace_back([this]{loop();});}
    ~Pool(){{std::lock_guard<std::mutex> l(m);quit=true;}wake.notify_all();for(auto& t:threads)t.join();}
    Pool(const Pool&)=delete;
    int size()const{return int(threads.size())+1;}
    void run(int n,const std::function<void(int)>& fn){
        {std::lock_guard<std::mutex> l(m);job.store(&fn);count.store(n);next.store(0);left=n;generation++;}
        wake.notify_all();
        work();
        std::unique_lock<std::mutex> l(m);done.wait(l,[&]{return left==0;});
        job.store(nullptr);
    }
private:
    std::vector<std::thread> threads;std::mutex m;std::condition_variable wake,done;
    std::atomic<const std::function<void(int)>*> job{nullptr};std::atomic<int> count{0},next{0};
    int left=0;unsigned generation=0;bool quit=false;
    void work(){
        for(;;){
            const int i=next.fetch_add(1);if(i>=count.load())return;
            (*job.load())(i);
            std::lock_guard<std::mutex> l(m);if(--left==0)done.notify_all();
        }
    }
    void loop(){
        unsigned seen=0;
        for(;;){
            {std::unique_lock<std::mutex> l(m);wake.wait(l,[&]{return quit||generation!=seen;});if(quit)return;seen=generation;}
            work();
        }
    }
};

// ------------------------------------------------------------------------------------------ compose

// A low-res frame: luma W x H, chroma ceil(W/2) x ceil(H/2), planar (uvStep 1) or interleaved (uvStep 2).
struct Frame{const uint8_t* y=nullptr;const uint8_t* u=nullptr;const uint8_t* v=nullptr;int yStride=0,uvStride=0,uvStep=1,width=0,height=0;};
// The encoder's input buffer: luma 2W x 2H, chroma W x H, same layout conventions.
struct Planes{uint8_t* y=nullptr;uint8_t* u=nullptr;uint8_t* v=nullptr;int yStride=0,uvStride=0,uvStep=1;};

// Luma x2 for low-res rows [y0,y1) -> output rows [2*y0, 2*y1):
//   out(2y+dy, 2x+dx) = bilinear(lr)(2y+dy, 2x+dx) + detail[(y*W+x)*4 + 2*dy+dx] - 128
// Bilinear with half-pixel centres and edge clamp has the weights 9,3,3,1 / 16, so the sum is an exact
// integer: out = clamp((9a+3b+3c+d + 16*(q-128) + 8) >> 4). detail == nullptr: plain bilinear.
inline void composeLuma(const uint8_t* lr,int lrStride,int W,int H,const uint8_t* detail,uint8_t* out,int outStride,int y0,int y1,std::vector<uint16_t>& tmp){
    tmp.resize(2*size_t(W)+4);
    uint16_t* top=tmp.data()+1;uint16_t* bot=top+W+2; // one clamp entry on each side
    auto px=[](int v){return uint8_t(v<0?0:std::min(v>>4,255));};
    for(int y=y0;y<y1;y++){
        const uint8_t* c=lr+size_t(y)*lrStride;
        const uint8_t* up=lr+size_t(y>0?y-1:0)*lrStride;
        const uint8_t* dn=lr+size_t(y<H-1?y+1:H-1)*lrStride;
        int x=0;
#if defined(__aarch64__)
        for(;x+16<=W;x+=16){ // vertical 3:1 sums for the upper (top) and lower (bot) output row
            uint8x16_t vc=vld1q_u8(c+x),vu=vld1q_u8(up+x),vd=vld1q_u8(dn+x);
            uint16x8_t lo=vmulq_n_u16(vmovl_u8(vget_low_u8(vc)),3),hi=vmulq_n_u16(vmovl_u8(vget_high_u8(vc)),3);
            vst1q_u16(top+x,vaddw_u8(lo,vget_low_u8(vu)));vst1q_u16(top+x+8,vaddw_u8(hi,vget_high_u8(vu)));
            vst1q_u16(bot+x,vaddw_u8(lo,vget_low_u8(vd)));vst1q_u16(bot+x+8,vaddw_u8(hi,vget_high_u8(vd)));
        }
#endif
        for(;x<W;x++){top[x]=uint16_t(3*c[x]+up[x]);bot[x]=uint16_t(3*c[x]+dn[x]);}
        top[-1]=top[0];top[W]=top[W-1];bot[-1]=bot[0];bot[W]=bot[W-1];
        const uint8_t* q=detail?detail+size_t(y)*W*4:nullptr;
        uint8_t* o0=out+size_t(2*y)*outStride;uint8_t* o1=o0+outStride;
        x=0;
#if defined(__aarch64__)
        const int16x8_t bias=vdupq_n_s16(-2040); // 16*(-128) + 8 (rounding)
        // Horizontal 3:1 with the left (even column) or right (odd column) neighbour, plus the detail.
        auto pair=[&](const uint16_t* t,uint8x8_t qa,uint8x8_t qb,uint8x8_t& ra,uint8x8_t& rb){
            const uint16x8_t m3=vmulq_n_u16(vld1q_u16(t),3);
            const int16x8_t a=vaddq_s16(vreinterpretq_s16_u16(vaddq_u16(vaddq_u16(m3,vld1q_u16(t-1)),vshll_n_u8(qa,4))),bias);
            const int16x8_t b=vaddq_s16(vreinterpretq_s16_u16(vaddq_u16(vaddq_u16(m3,vld1q_u16(t+1)),vshll_n_u8(qb,4))),bias);
            ra=vqshrun_n_s16(a,4);rb=vqshrun_n_s16(b,4); // >>4 with saturation to 0..255
        };
        for(;x+16<=W;x+=16){
            uint8x16x4_t p;
            if(q)p=vld4q_u8(q+4*size_t(x));else p.val[0]=p.val[1]=p.val[2]=p.val[3]=vdupq_n_u8(128);
            uint8x8_t a0,b0,a1,b1,c0,d0,c1,d1;
            pair(top+x,vget_low_u8(p.val[0]),vget_low_u8(p.val[1]),a0,b0);
            pair(top+x+8,vget_high_u8(p.val[0]),vget_high_u8(p.val[1]),a1,b1);
            pair(bot+x,vget_low_u8(p.val[2]),vget_low_u8(p.val[3]),c0,d0);
            pair(bot+x+8,vget_high_u8(p.val[2]),vget_high_u8(p.val[3]),c1,d1);
            vst2q_u8(o0+2*size_t(x),(uint8x16x2_t{{vcombine_u8(a0,a1),vcombine_u8(b0,b1)}}));
            vst2q_u8(o1+2*size_t(x),(uint8x16x2_t{{vcombine_u8(c0,c1),vcombine_u8(d0,d1)}}));
        }
#endif
        for(;x<W;x++){
            const int q0=q?q[4*x]:128,q1=q?q[4*x+1]:128,q2=q?q[4*x+2]:128,q3=q?q[4*x+3]:128;
            o0[2*x]=px(3*top[x]+top[x-1]+16*q0-2040);o0[2*x+1]=px(3*top[x]+top[x+1]+16*q1-2040);
            o1[2*x]=px(3*bot[x]+bot[x-1]+16*q2-2040);o1[2*x+1]=px(3*bot[x]+bot[x+1]+16*q3-2040);
        }
    }
}

// One chroma plane x2, output rows [r0,r1). MPEG-2 (left) siting at input and output gives every output
// sample exact weights: horizontally 1/8,7/8 (even) and 5/8,3/8 (odd); vertically 1/4,3/4 and 3/4,1/4.
// Plain centre-sited resampling would shift colour edges by a quarter pixel.
inline void composeChroma(const uint8_t* in,int inStep,int inStride,int w,int h,uint8_t* out,int outStep,int outStride,int r0,int r1,std::vector<uint16_t>& tmp){
    tmp.resize(size_t(w)+2);uint16_t* v=tmp.data()+1;
    for(int r=r0;r<r1;r++){
        const int n=r>>1;
        const uint8_t* a=in+size_t(n)*inStride;                                        // weight 3/4
        const uint8_t* b=in+size_t(std::clamp(r&1?n+1:n-1,0,h-1))*inStride;           // weight 1/4
        for(int i=0;i<w;i++)v[i]=uint16_t(3*a[size_t(i)*inStep]+b[size_t(i)*inStep]);
        v[-1]=v[0];v[w]=v[w-1];
        uint8_t* o=out+size_t(r)*outStride;
        if(outStep==1){
            for(int m=0;m<w;m++){o[2*m]=uint8_t((v[m-1]+7*v[m]+16)>>5);o[2*m+1]=uint8_t((5*v[m]+3*v[m+1]+16)>>5);}
        }else{
            for(int m=0;m<w;m++){o[size_t(2*m)*outStep]=uint8_t((v[m-1]+7*v[m]+16)>>5);o[size_t(2*m+1)*outStep]=uint8_t((5*v[m]+3*v[m+1]+16)>>5);}
        }
    }
}

// One 2x frame into the encoder's buffer: luma = bilinear + AI detail (nullptr: bilinear only), chroma x2.
inline void compose(Pool& pool,const Frame& f,const uint8_t* detail,const Planes& o,int bands=24){
    const int W=f.width,H=f.height,cw=(W+1)/2,ch=(H+1)/2;
    pool.run(2*bands,[&](int i){
        thread_local std::vector<uint16_t> tmp;
        if(i<bands){composeLuma(f.y,f.yStride,W,H,detail,o.y,o.yStride,H*i/bands,H*(i+1)/bands,tmp);return;}
        const int k=i-bands,r0=2*ch*k/bands,r1=2*ch*(k+1)/bands;
        composeChroma(f.u,f.uvStep,f.uvStride,cw,ch,o.u,o.uvStep,o.uvStride,r0,r1,tmp);
        composeChroma(f.v,f.uvStep,f.uvStride,cw,ch,o.v,o.uvStep,o.uvStride,r0,r1,tmp);
    });
}

// ------------------------------------------------------------------------------------------ MP4 output

// AMediaMuxer shared by several threads. Tracks are added in reservation order (video first) once every
// reserved track has its format; samples written before that wait in memory.
class Mp4Writer{
public:
    explicit Mp4Writer(int fd){m=AMediaMuxer_new(fd,AMEDIAMUXER_OUTPUT_FORMAT_MPEG_4);if(!m)throw std::runtime_error("MP4 muxer");}
    ~Mp4Writer(){try{finish();}catch(...){}}
    Mp4Writer(const Mp4Writer&)=delete;
    int reserve(){std::lock_guard<std::mutex> l(mu);slots.emplace_back();return int(slots.size())-1;}
    void setFormat(int slot,AMediaFormat* f){
        std::lock_guard<std::mutex> l(mu);
        if(started)throw std::runtime_error("track format after the MP4 has started");
        slots[slot].format=AMediaFormat_new();AMediaFormat_copy(slots[slot].format,f);
        for(auto& s:slots)if(!s.format)return;
        for(auto& s:slots){
            const ssize_t t=AMediaMuxer_addTrack(m,s.format);
            if(t<0)throw std::runtime_error("the MP4 muxer rejected "+std::string(AMediaFormat_toString(s.format)));
            s.track=int(t);
        }
        check(AMediaMuxer_start(m),"muxer start");started=true;
        for(auto& p:pending)put(p.slot,p.data.data(),p.info);
        pending.clear();pending.shrink_to_fit();
    }
    void write(int slot,const uint8_t* data,const AMediaCodecBufferInfo& info){
        std::lock_guard<std::mutex> l(mu);
        if(!started){Pending p{slot,std::vector<uint8_t>(data+info.offset,data+info.offset+info.size),info};p.info.offset=0;pending.push_back(std::move(p));return;}
        put(slot,data,info);
    }
    bool running(){std::lock_guard<std::mutex> l(mu);return started;}
    void finish(){
        std::lock_guard<std::mutex> l(mu);
        if(!m)return;
        const media_status_t s=started?AMediaMuxer_stop(m):AMEDIA_OK;
        AMediaMuxer_delete(m);m=nullptr;
        for(auto& t:slots)if(t.format){AMediaFormat_delete(t.format);t.format=nullptr;}
        check(s,"muxer stop");
    }
    // Whether the MP4 muxer takes this track as it is (tried on a throwaway file in dir).
    static bool accepts(AMediaFormat* f,const std::string& dir){
        const std::string path=dir+"/mp4-probe.mp4";
        const int fd=open(path.c_str(),O_CREAT|O_TRUNC|O_RDWR,0600);if(fd<0)return false;
        AMediaMuxer* t=AMediaMuxer_new(fd,AMEDIAMUXER_OUTPUT_FORMAT_MPEG_4);
        const bool ok=t&&AMediaMuxer_addTrack(t,f)>=0;
        if(t)AMediaMuxer_delete(t);
        close(fd);unlink(path.c_str());
        return ok;
    }
private:
    struct Slot{AMediaFormat* format=nullptr;int track=-1;};
    struct Pending{int slot;std::vector<uint8_t> data;AMediaCodecBufferInfo info;};
    std::mutex mu;AMediaMuxer* m=nullptr;std::vector<Slot> slots;std::vector<Pending> pending;bool started=false;
    void put(int slot,const uint8_t* data,const AMediaCodecBufferInfo& info){check(AMediaMuxer_writeSampleData(m,size_t(slots[slot].track),data,&info),"write sample");}
};

// ------------------------------------------------------------------------------------------ HEVC encoder

struct EncoderOptions{
    std::string mime="video/hevc";int profile=1; // HEVC Main (H.264 High: "video/avc", 8; HEVC Main10: 2)
    std::vector<int> colorFormats{21,19};        // input layouts to try: NV12, I420 (P010: 54, 16-bit samples)
    int width=3840,height=2160;double fps=24;int bitrate=20000000;int iFrameSeconds=2;
    int operatingRate=0; // > 0: ask the codec to run at this many frames per second
    int priority=-1;     // 0 realtime, 1 best effort, -1 codec default
    int colorStandard=1,colorRange=2,colorTransfer=3; // BT.709, limited range, SDR video
    int sarWidth=0,sarHeight=0;                       // pixel aspect ratio, 0: square
    int bitrateMode=1;                                // 1 VBR, 2 CBR
};

// Hardware video encoder (HEVC by default) fed through its input buffers (NV12 or I420), writing the
// MP4's video track.
class Encoder{
public:
    std::string name,inputFormat,outputFormat,note;int colorFormat=0,stride=0,sliceHeight=0;
    long frames=0;long long bytes=0;double waitMs=0;

    Encoder(const EncoderOptions& o,Mp4Writer& w,int slot):opt(o),out(w),slot(slot){
        std::string why;
        for(int attempt=0;attempt<2&&!codec;attempt++){
            if(attempt==1){if(opt.operatingRate<=0&&opt.priority<0)break;opt.operatingRate=0;opt.priority=-1;note="operating-rate/priority rejected, codec defaults used";}
            for(int cf:opt.colorFormats){
                const char* preferred=opt.mime=="video/hevc"?"c2.mtk.hevc.encoder":opt.mime=="video/avc"?"c2.mtk.avc.encoder":"";
                AMediaCodec* c=*preferred?AMediaCodec_createCodecByName(preferred):nullptr;
                if(!c)c=AMediaCodec_createEncoderByType(opt.mime.c_str());
                if(!c)throw std::runtime_error("no "+opt.mime+" encoder on this device");
                AMediaFormat* f=format(cf);
                const media_status_t s=AMediaCodec_configure(c,f,nullptr,nullptr,AMEDIACODEC_CONFIGURE_FLAG_ENCODE);
                AMediaFormat_delete(f);
                if(s==AMEDIA_OK){codec=c;colorFormat=cf;break;}
                why+=" colour format "+std::to_string(cf)+" status "+std::to_string(int(s))+";";
                AMediaCodec_delete(c);
            }
        }
        if(!codec)throw std::runtime_error("the "+opt.mime+" encoder rejected the settings:"+why);
        char* n=nullptr;if(AMediaCodec_getName(codec,&n)==AMEDIA_OK&&n){name=n;AMediaCodec_releaseName(codec,n);}
        check(AMediaCodec_start(codec),"encoder start");
        const int bytes=colorFormat==54?2:1;
        stride=opt.width*bytes;sliceHeight=opt.height;
        if(AMediaFormat* in=AMediaCodec_getInputFormat(codec)){
            int32_t v=0;
            if(AMediaFormat_getInt32(in,AMEDIAFORMAT_KEY_STRIDE,&v)&&v>=opt.width)stride=v<opt.width*bytes?v*bytes:v; // stride in bytes
            if(AMediaFormat_getInt32(in,AMEDIAFORMAT_KEY_SLICE_HEIGHT,&v)&&v>=opt.height)sliceHeight=v;
            inputFormat=AMediaFormat_toString(in);AMediaFormat_delete(in);
        }
    }
    ~Encoder(){if(codec){AMediaCodec_stop(codec);AMediaCodec_delete(codec);}}
    Encoder(const Encoder&)=delete;
    const EncoderOptions& options()const{return opt;}

    // Waits for a free input buffer, passing finished output to the MP4 meanwhile. false on timeout.
    bool begin(Planes& p,int64_t timeoutUs=2000000){
        const double t0=nowMs();
        for(int64_t waited=0;;waited+=5000){
            drain(0);
            const ssize_t i=AMediaCodec_dequeueInputBuffer(codec,5000);
            if(i>=0){
                size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(codec,size_t(i),&cap);
                if(!b||cap<frameBytes())throw std::runtime_error("encoder input buffer too small: "+std::to_string(cap));
                inIndex=i;p.y=b;p.yStride=stride;p.u=b+size_t(stride)*sliceHeight;
                if(colorFormat==21){p.v=p.u+1;p.uvStride=stride;p.uvStep=2;}
                else if(colorFormat==54){p.v=p.u+2;p.uvStride=stride;p.uvStep=4;} // P010: strides and steps in bytes
                else{p.uvStride=stride/2;p.v=p.u+size_t(p.uvStride)*(sliceHeight/2);p.uvStep=1;}
                waitMs+=nowMs()-t0;return true;
            }
            if(i!=AMEDIACODEC_INFO_TRY_AGAIN_LATER)throw std::runtime_error("encoder input: status "+std::to_string(int(i)));
            if(waited>=timeoutUs){waitMs+=nowMs()-t0;return false;}
        }
    }
    void submit(int64_t ptsUs){
        check(AMediaCodec_queueInputBuffer(codec,size_t(inIndex),0,frameBytes(),uint64_t(ptsUs),0),"encoder queue");inIndex=-1;
    }
    // End of stream: drains everything into the MP4.
    void finish(int64_t lastPtsUs){
        for(int tries=0;;tries++){
            drain(0);
            const ssize_t i=AMediaCodec_dequeueInputBuffer(codec,10000);
            if(i>=0){check(AMediaCodec_queueInputBuffer(codec,size_t(i),0,0,uint64_t(lastPtsUs),AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM),"encoder end");break;}
            if(tries>500)throw std::runtime_error("encoder never freed an input buffer for the end of stream");
        }
        drain(10000,true);
    }

private:
    EncoderOptions opt;Mp4Writer& out;int slot;AMediaCodec* codec=nullptr;ssize_t inIndex=-1;
    size_t frameBytes()const{return size_t(stride)*sliceHeight*3/2;}
    AMediaFormat* format(int cf)const{
        AMediaFormat* f=AMediaFormat_new();
        AMediaFormat_setString(f,AMEDIAFORMAT_KEY_MIME,opt.mime.c_str());
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_WIDTH,opt.width);AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_HEIGHT,opt.height);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_COLOR_FORMAT,cf);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_BIT_RATE,opt.bitrate);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_BITRATE_MODE,opt.bitrateMode);
        if(opt.fps==std::floor(opt.fps))AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_FRAME_RATE,int(opt.fps));
        else AMediaFormat_setFloat(f,AMEDIAFORMAT_KEY_FRAME_RATE,float(opt.fps));
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_I_FRAME_INTERVAL,opt.iFrameSeconds);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_PROFILE,opt.profile);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_COLOR_STANDARD,opt.colorStandard);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_COLOR_RANGE,opt.colorRange);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_COLOR_TRANSFER,opt.colorTransfer);
        if(opt.sarWidth>0&&opt.sarHeight>0){AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_SAR_WIDTH,opt.sarWidth);AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_SAR_HEIGHT,opt.sarHeight);}
        if(opt.operatingRate>0)AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_OPERATING_RATE,opt.operatingRate);
        if(opt.priority>=0)AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_PRIORITY,opt.priority);
        return f;
    }
    void drain(int64_t timeoutUs,bool untilEnd=false){
        const double deadline=nowMs()+10000;
        for(;;){
            AMediaCodecBufferInfo info{};
            const ssize_t i=AMediaCodec_dequeueOutputBuffer(codec,&info,timeoutUs);
            if(i==AMEDIACODEC_INFO_TRY_AGAIN_LATER){
                if(!untilEnd)return;
                if(nowMs()>deadline)throw std::runtime_error("the encoder did not finish the stream within 10 s");
                continue;
            }
            if(i==AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED)continue;
            if(i==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){
                AMediaFormat* f=AMediaCodec_getOutputFormat(codec);outputFormat=AMediaFormat_toString(f);
                AMediaFormat_setString(f,AMEDIAFORMAT_KEY_LANGUAGE,"und");
                out.setFormat(slot,f);AMediaFormat_delete(f);continue;
            }
            if(i<0)throw std::runtime_error("encoder output: status "+std::to_string(int(i)));
            size_t size=0;uint8_t* data=AMediaCodec_getOutputBuffer(codec,size_t(i),&size);
            if(!(info.flags&AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG)&&info.size>0){out.write(slot,data,info);bytes+=info.size;frames++;}
            AMediaCodec_releaseOutputBuffer(codec,size_t(i),false);
            if(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM)return;
        }
    }
};

// ------------------------------------------------------------------------------------------ audio re-encode

// Audio the MP4 muxer cannot take as it is (AC-3, E-AC-3, ...): decoded on the device, encoded as AAC-LC.
// Timestamps continue from the first decoded sample by sample count. Up to 5.1 channels.
// The AAC encoder delays the sound by 2048 samples (measured: film-test aacdelay, 44.1/48 kHz, stereo and
// 5.1), and the MP4 carries no hint to trim it, so the timestamps move earlier by that much and the
// packets that would start before zero (encoder priming) are left out.
class AudioTranscoder{
public:
    int slot=-1;std::string describe;
    AudioTranscoder(AMediaFormat* src,Mp4Writer& w,int64_t shiftUs):out(w),shift(shiftUs){
        const char* mime=nullptr;AMediaFormat_getString(src,AMEDIAFORMAT_KEY_MIME,&mime);
        const std::string m=mime?mime:"?";
        const char* lang=nullptr;if(AMediaFormat_getString(src,AMEDIAFORMAT_KEY_LANGUAGE,&lang)&&lang)language=lang;
        dec=AMediaCodec_createDecoderByType(m.c_str());
        if(!dec)throw std::runtime_error("no decoder for "+m);
        AMediaFormat* f=AMediaFormat_new();AMediaFormat_copy(f,src);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_PCM_ENCODING,2); // 16-bit PCM
        AMediaFormat_setInt32(f,"max-output-channel-count",6);
        const media_status_t s=AMediaCodec_configure(dec,f,nullptr,nullptr,0);AMediaFormat_delete(f);
        if(s!=AMEDIA_OK){AMediaCodec_delete(dec);dec=nullptr;throw std::runtime_error("the "+m+" decoder rejected the track");}
        check(AMediaCodec_start(dec),"audio decoder start");
        describe=m+" -> AAC";
        char* n=nullptr;if(AMediaCodec_getName(dec,&n)==AMEDIA_OK&&n){describe=m+" ("+n+") -> AAC";AMediaCodec_releaseName(dec,n);}
    }
    ~AudioTranscoder(){
        if(enc){AMediaCodec_stop(enc);AMediaCodec_delete(enc);}
        if(dec){AMediaCodec_stop(dec);AMediaCodec_delete(dec);}
    }
    AudioTranscoder(const AudioTranscoder&)=delete;

    // One compressed sample at its source time.
    void feed(const uint8_t* data,size_t size,int64_t ptsUs){
        const double deadline=nowMs()+5000;
        for(;;){
            pump(0);
            const ssize_t i=AMediaCodec_dequeueInputBuffer(dec,5000);
            if(i>=0){
                size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(dec,size_t(i),&cap);
                if(size>cap)throw std::runtime_error("audio sample larger than the decoder's buffer");
                std::memcpy(b,data,size);
                check(AMediaCodec_queueInputBuffer(dec,size_t(i),0,size,uint64_t(ptsUs),0),"audio decoder queue");
                break;
            }
            if(nowMs()>deadline)throw std::runtime_error("the audio decoder stopped taking input");
        }
        pump(0);
    }
    // End of the stream: everything through the decoder and the encoder into the MP4.
    void finish(){
        const double deadline=nowMs()+10000;
        for(;;){
            pump(0);
            const ssize_t i=AMediaCodec_dequeueInputBuffer(dec,5000);
            if(i>=0){check(AMediaCodec_queueInputBuffer(dec,size_t(i),0,0,0,AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM),"audio decoder end");break;}
            if(nowMs()>deadline)throw std::runtime_error("the audio decoder never took the end of stream");
        }
        while(!decEnded){pump(5000);if(nowMs()>deadline)throw std::runtime_error("the audio decoder did not finish");}
        if(!enc)return; // nothing was decoded
        while(!encEnded){feedEncoder(true);drainEncoder(5000);if(nowMs()>deadline)throw std::runtime_error("the AAC encoder did not finish");}
    }

private:
    static constexpr int kEncoderDelay=2048; // samples
    Mp4Writer& out;int64_t shift;AMediaCodec* dec=nullptr;AMediaCodec* enc=nullptr;std::string language="und";
    int channels=0,rate=0,encoding=2;bool decEnded=false,encEnded=false,eosQueued=false;
    std::vector<int16_t> fifo;size_t fifoRead=0;int64_t basePts=-1,consumed=0;

    void pump(int64_t timeoutUs){
        for(;;){ // decoder output -> PCM FIFO
            AMediaCodecBufferInfo info{};const ssize_t i=AMediaCodec_dequeueOutputBuffer(dec,&info,timeoutUs);timeoutUs=0;
            if(i==AMEDIACODEC_INFO_TRY_AGAIN_LATER)break;
            if(i==AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED)continue;
            if(i==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){
                AMediaFormat* f=AMediaCodec_getOutputFormat(dec);int32_t v=0;
                if(AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_CHANNEL_COUNT,&v))channels=v;
                if(AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_SAMPLE_RATE,&v))rate=v;
                encoding=2;if(AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_PCM_ENCODING,&v))encoding=v;
                AMediaFormat_delete(f);
                if(enc&&channels>0)continue; // first format wins; the AAC encoder keeps its settings
                continue;
            }
            if(i<0)throw std::runtime_error("audio decoder output: status "+std::to_string(int(i)));
            size_t size=0;const uint8_t* d=AMediaCodec_getOutputBuffer(dec,size_t(i),&size);
            if(info.size>0&&channels>0&&channels<=8){
                d+=info.offset;
                if(basePts<0)basePts=std::max<int64_t>(0,info.presentationTimeUs-shift);
                if(encoding==4){const float* fl=reinterpret_cast<const float*>(d);for(int k=0;k<info.size/4;k++)fifo.push_back(int16_t(std::clamp(std::lround(fl[k]*32767.0),-32768L,32767L)));}
                else{const int16_t* s=reinterpret_cast<const int16_t*>(d);fifo.insert(fifo.end(),s,s+info.size/2);}
            }
            AMediaCodec_releaseOutputBuffer(dec,size_t(i),false);
            if(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM){decEnded=true;break;}
        }
        if(!enc&&channels>0&&rate>0&&!fifo.empty())openEncoder();
        if(enc){feedEncoder(false);drainEncoder(0);}
    }
    void openEncoder(){
        if(channels>6)throw std::runtime_error("audio with "+std::to_string(channels)+" channels after decoding (AAC here takes up to 6)");
        enc=AMediaCodec_createEncoderByType("audio/mp4a-latm");
        if(!enc)throw std::runtime_error("no AAC encoder");
        AMediaFormat* f=AMediaFormat_new();
        AMediaFormat_setString(f,AMEDIAFORMAT_KEY_MIME,"audio/mp4a-latm");
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_CHANNEL_COUNT,channels);AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_SAMPLE_RATE,rate);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_BIT_RATE,channels<=2?192000:384000);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_AAC_PROFILE,2); // AAC-LC
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_MAX_INPUT_SIZE,65536);
        const media_status_t s=AMediaCodec_configure(enc,f,nullptr,nullptr,AMEDIACODEC_CONFIGURE_FLAG_ENCODE);AMediaFormat_delete(f);
        if(s!=AMEDIA_OK){AMediaCodec_delete(enc);enc=nullptr;throw std::runtime_error("the AAC encoder rejected "+std::to_string(channels)+" ch "+std::to_string(rate)+" Hz");}
        check(AMediaCodec_start(enc),"AAC encoder start");
        describe+=", "+std::to_string(channels)+" ch "+std::to_string(rate)+" Hz";
    }
    void feedEncoder(bool end){
        while(!eosQueued){
            const size_t frames=(fifo.size()-fifoRead)/size_t(channels);
            if(!end&&frames<1024)break; // whole AAC frames while the stream runs
            const ssize_t i=AMediaCodec_dequeueInputBuffer(enc,end?5000:0);
            if(i<0)break;
            size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(enc,size_t(i),&cap);
            const size_t n=std::min(frames,cap/(2*size_t(channels)));
            std::memcpy(b,fifo.data()+fifoRead,n*channels*2);fifoRead+=n*channels;
            const int64_t pts=basePts+consumed*1000000/rate;consumed+=int64_t(n);
            const bool last=end&&fifoRead==fifo.size();
            check(AMediaCodec_queueInputBuffer(enc,size_t(i),0,n*channels*2,uint64_t(pts),last?AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM:0),"AAC encoder queue");
            if(last)eosQueued=true;
        }
        if(fifoRead>(1u<<20)){fifo.erase(fifo.begin(),fifo.begin()+fifoRead);fifoRead=0;}
    }
    void drainEncoder(int64_t timeoutUs){
        for(;;){
            AMediaCodecBufferInfo info{};const ssize_t i=AMediaCodec_dequeueOutputBuffer(enc,&info,timeoutUs);timeoutUs=0;
            if(i==AMEDIACODEC_INFO_TRY_AGAIN_LATER)return;
            if(i==AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED)continue;
            if(i==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){
                AMediaFormat* f=AMediaCodec_getOutputFormat(enc);AMediaFormat_setString(f,AMEDIAFORMAT_KEY_LANGUAGE,language.c_str());
                out.setFormat(slot,f);AMediaFormat_delete(f);continue;
            }
            if(i<0)throw std::runtime_error("AAC encoder output: status "+std::to_string(int(i)));
            size_t size=0;uint8_t* data=AMediaCodec_getOutputBuffer(enc,size_t(i),&size);
            info.presentationTimeUs-=int64_t(kEncoderDelay)*1000000/rate;
            if(!(info.flags&AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG)&&info.size>0&&info.presentationTimeUs>=0)out.write(slot,data,info);
            AMediaCodec_releaseOutputBuffer(enc,size_t(i),false);
            if(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM){encEnded=true;return;}
        }
    }
};

// ------------------------------------------------------------------------------------------ subtitles

// Subtitle tracks the MP4 muxer cannot hold (3GPP timed text from MP4, SubRip from Matroska) become SubRip
// (.srt) files next to the video, which players and TVs pick up by name.
class SrtWriter{
public:
    SrtWriter(int fd,bool timedText):fd(fd),tx3g(timedText){}
    ~SrtWriter(){try{finish(-1);}catch(...){}}
    SrtWriter(const SrtWriter&)=delete;
    int cues()const{return n;}
    // One subtitle sample at output time t; durationUs <= 0: it lasts until the next sample (at most 7 s).
    void add(int64_t t,int64_t durationUs,const uint8_t* d,size_t size){
        const std::string text=tx3g?timedText(d,size):clean(std::string(reinterpret_cast<const char*>(d),size));
        if(open){emit(openStart,std::min(t,openStart+kMaxUs),openText);open=false;}
        if(text.empty())return; // an empty sample clears the screen
        if(durationUs>0)emit(t,t+durationUs,text);
        else{open=true;openStart=t;openText=text;}
    }
    void finish(int64_t endUs){
        if(fd<0)return;
        if(open){emit(openStart,endUs>openStart?std::min(endUs,openStart+kMaxUs):openStart+kMaxUs,openText);open=false;}
        flush();close(fd);fd=-1;
    }
private:
    static constexpr int64_t kMaxUs=7000000;
    int fd;bool tx3g;bool open=false;int64_t openStart=0;std::string openText,buf;int n=0;
    static std::string clean(std::string s){
        std::string o;for(char c:s)if(c!='\r'&&c!='\0')o+=c;
        while(!o.empty()&&(o.back()=='\n'||o.back()==' '))o.pop_back();
        return o;
    }
    // 3GPP timed text sample: 16-bit big-endian length, the text (UTF-8, or UTF-16 BE after a BOM), style boxes.
    static std::string timedText(const uint8_t* d,size_t size){
        if(size<2)return "";
        const size_t len=std::min<size_t>((size_t(d[0])<<8)|d[1],size-2);const uint8_t* s=d+2;
        if(len>=2&&s[0]==0xFE&&s[1]==0xFF){
            std::string u;
            for(size_t i=2;i+1<len;i+=2){
                uint32_t c=(uint32_t(s[i])<<8)|s[i+1];
                if(c>=0xD800&&c<0xDC00&&i+3<len){const uint32_t lo=(uint32_t(s[i+2])<<8)|s[i+3];c=0x10000+((c-0xD800)<<10)+(lo-0xDC00);i+=2;}
                if(c<0x80)u+=char(c);
                else if(c<0x800){u+=char(0xC0|(c>>6));u+=char(0x80|(c&63));}
                else if(c<0x10000){u+=char(0xE0|(c>>12));u+=char(0x80|((c>>6)&63));u+=char(0x80|(c&63));}
                else{u+=char(0xF0|(c>>18));u+=char(0x80|((c>>12)&63));u+=char(0x80|((c>>6)&63));u+=char(0x80|(c&63));}
            }
            return clean(u);
        }
        return clean(std::string(reinterpret_cast<const char*>(s),len));
    }
    static std::string stamp(int64_t us){
        const int64_t ms=std::max<int64_t>(0,(us+500)/1000);char b[32];
        std::snprintf(b,sizeof b,"%02lld:%02lld:%02lld,%03lld",(long long)(ms/3600000),(long long)(ms/60000%60),(long long)(ms/1000%60),(long long)(ms%1000));
        return b;
    }
    void emit(int64_t a,int64_t b,const std::string& text){
        n++;buf+=std::to_string(n)+"\n"+stamp(a)+" --> "+stamp(b)+"\n"+text+"\n\n";
        if(buf.size()>65536)flush();
    }
    void flush(){
        size_t done=0;
        while(done<buf.size()){const ssize_t w=::write(fd,buf.data()+done,buf.size()-done);if(w<=0)throw std::runtime_error("cannot write the subtitle file");done+=size_t(w);}
        buf.clear();
    }
};

// ------------------------------------------------------------------------------------------ decoder output

// Where the planes of one decoder output buffer are, from its output format. Offsets, rows and steps are
// in bytes; bytes is 2 for 10-bit video (P010: the value in the upper bits of a little-endian 16-bit word).
struct YuvLayout{size_t y=0,u=0,v=0;int yRow=0,uvRow=0,uvStep=1,bitDepth=8,bytes=1;std::string text;};
inline YuvLayout yuvLayout(AMediaFormat* f){
    YuvLayout L;void* data=nullptr;size_t size=0;
    if(AMediaFormat_getBuffer(f,"image-data",&data,&size)&&data&&size>=104){ // MediaImage2
        const uint32_t* p=static_cast<const uint32_t*>(data);
        const int bytes=std::max(1,int(p[5])/8);
        if(p[0]==1&&p[1]==3&&int32_t(p[7])==bytes&&p[12]==p[17]&&p[13]==p[18]){
            L.bitDepth=int(p[4]);L.bytes=bytes;L.y=p[6];L.yRow=int(p[8]);L.u=p[11];L.uvStep=int(p[12]);L.uvRow=int(p[13]);L.v=p[16];
            L.text="image-data, "+std::to_string(L.bitDepth)+"-bit "+std::string(L.uvStep==2*bytes?"semi-planar":"planar")+", luma row "+std::to_string(L.yRow);
        }
    }
    if(L.text.empty()){
        int32_t cf=0,stride=0,slice=0,w=0,h=0;
        AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_COLOR_FORMAT,&cf);AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_WIDTH,&w);AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_HEIGHT,&h);
        if(!AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_STRIDE,&stride)||stride<w)stride=w;
        if(!AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_SLICE_HEIGHT,&slice)||slice<h)slice=h;
        if(cf==54){L.bitDepth=10;L.bytes=2;if(stride<2*w)stride*=2;} // P010: the stride is in bytes
        L.yRow=stride;L.u=size_t(stride)*slice;
        if(cf==19){L.uvRow=stride/2;L.v=L.u+size_t(L.uvRow)*(slice/2);L.uvStep=1;}
        else if(cf==21||cf==0x7F420888){L.uvRow=stride;L.v=L.u+1;L.uvStep=2;}
        else if(cf==54){L.uvRow=stride;L.v=L.u+2;L.uvStep=4;}
        else throw std::runtime_error("unsupported decoder output colour format "+std::to_string(cf));
        L.text="colour format "+std::to_string(cf)+", luma row "+std::to_string(stride);
    }
    if(L.bitDepth!=8&&L.bitDepth!=10)throw std::runtime_error(std::to_string(L.bitDepth)+"-bit video is not supported");
    return L;
}
// One decoded buffer into 8-bit planes: luma W x H, chroma (W/2) x (H/2) each. 10-bit video is rounded.
inline void copyFrame(const uint8_t* d,const YuvLayout& L,int cl,int ct,int W,int H,uint8_t* y,uint8_t* u,uint8_t* v){
    auto eight=[](const uint8_t* p){return uint8_t(std::min(255u,((unsigned(p[0])|(unsigned(p[1])<<8))+128)>>8));};
    const size_t b=size_t(L.bytes);
    for(int r=0;r<H;r++){
        const uint8_t* s=d+L.y+size_t(ct+r)*L.yRow+size_t(cl)*b;uint8_t* o=y+size_t(r)*W;
        if(b==1)std::memcpy(o,s,size_t(W));else for(int x=0;x<W;x++)o[x]=eight(s+2*size_t(x));
    }
    const int cw=W/2,ch=H/2;
    for(int r=0;r<ch;r++){
        const uint8_t* su=d+L.u+size_t(ct/2+r)*L.uvRow+size_t(cl/2)*L.uvStep;const uint8_t* sv=d+L.v+size_t(ct/2+r)*L.uvRow+size_t(cl/2)*L.uvStep;
        uint8_t* du=u+size_t(r)*cw;uint8_t* dv=v+size_t(r)*cw;
        if(b==1&&L.uvStep==1){std::memcpy(du,su,size_t(cw));std::memcpy(dv,sv,size_t(cw));}
        else if(b==1)for(int x=0;x<cw;x++){du[x]=su[size_t(x)*L.uvStep];dv[x]=sv[size_t(x)*L.uvStep];}
        else for(int x=0;x<cw;x++){du[x]=eight(su+size_t(x)*L.uvStep);dv[x]=eight(sv+size_t(x)*L.uvStep);}
    }
}
inline void cropOf(AMediaFormat* f,int& l,int& t,int& r,int& b){
    int32_t w=0,h=0;AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_WIDTH,&w);AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_HEIGHT,&h);
    l=0;t=0;r=w-1;b=h-1;int32_t a=0,c=0,d=0,e=0;
    if(AMediaFormat_getRect(f,AMEDIAFORMAT_KEY_DISPLAY_CROP,&a,&c,&d,&e)&&d>a&&e>c){l=a;t=c;r=d;b=e;return;}
    if(AMediaFormat_getInt32(f,"crop-left",&a))l=a;
    if(AMediaFormat_getInt32(f,"crop-top",&a))t=a;
    if(AMediaFormat_getInt32(f,"crop-right",&a))r=a;
    if(AMediaFormat_getInt32(f,"crop-bottom",&a))b=a;
}

// An NPU graph of the model for WxH on the first accelerator that runs it correctly (checked against the
// CPU reference of the same int8 arithmetic).
inline std::unique_ptr<sr::Net> makeNet(const srmodel::Model& model,int W,int H,const std::string& cache,const std::string& device=""){
    std::string why;
    for(auto& d:sr::accelerators()){
        if(!device.empty()&&d.name!=device)continue;
        try{
            auto n=std::make_unique<sr::Net>(model,sr::Q8_CHANNEL,W,H,d,cache);
            if(!n->supported){why+=d.name+": "+n->log+"; ";continue;}
            double mean=0;int worst=0;
            if(n->verify(&mean,&worst,96)>0.01||mean>1.0){why+=d.name+": results differ from the CPU reference; ";continue;}
            return n;
        }catch(const std::exception& e){why+=d.name+": "+e.what()+"; ";}
    }
    throw std::runtime_error("no NPU runs the "+std::string(model.name)+" network at "+std::to_string(W)+"x"+std::to_string(H)+": "+why);
}

// ------------------------------------------------------------------------------------------ whole job

struct Progress{long frames=0;double position=0,length=0,fps=0,npuMs=0,composeMs=0;};
struct Options{
    double start=0,seconds=0;            // segment of the source in seconds; seconds 0: to the end
    bool plain=false;                    // bilinear only, no NPU (the A/B reference)
    bool steady=false;                   // flicker reduction: average the detail with the previous frame's where nothing moved
    bool reencodeAudio=false;            // force the AAC re-encode path (testing)
    int bitrate=0;                       // video bits per second; 0: 20 Mbit/s at 24 fps, scaled with the frame rate
    const srmodel::Model* model=nullptr; // network; nullptr: findModel("")
    std::string cacheDir;                // NNAPI compilation cache and scratch files
    // Opens a SubRip file for one subtitle track (language code, n-th track of that language); -1: skip it.
    std::function<int(const std::string& language,int number)> openSubtitle;
    std::function<void(const Progress&)> progress; // about once per second, from the encoding thread
    const std::atomic<bool>* cancel=nullptr;       // stops early; the MP4 stays playable
};

// Converts a video file into a 2x MP4 (HEVC), copying the audio and subtitle tracks the MP4 can hold.
// Returns a report; throws with the reason on failure (after closing what was written).
inline std::string transcode(int inFd,int outFd,const Options& opt){
    std::ostringstream log;
    struct stat st{};if(fstat(inFd,&st)!=0)throw std::runtime_error("cannot read the input file");
    std::unique_ptr<AMediaExtractor,void(*)(AMediaExtractor*)> ex(AMediaExtractor_new(),[](AMediaExtractor* e){AMediaExtractor_delete(e);});
    check(AMediaExtractor_setDataSourceFd(ex.get(),inFd,0,st.st_size),"open the input (unsupported container?)");

    struct Track{size_t index=0;std::string mime;AMediaFormat* format=nullptr;enum{SKIP,VIDEO,COPY,AAC,SRT} kind=SKIP;int slot=-1;
                 std::unique_ptr<AudioTranscoder> aac;std::unique_ptr<SrtWriter> srt;std::string note;};
    std::vector<Track> tracks(AMediaExtractor_getTrackCount(ex.get()));
    struct Formats{std::vector<Track>& t;~Formats(){for(auto& x:t)if(x.format)AMediaFormat_delete(x.format);}} formatsGuard{tracks};
    int video=-1;
    for(size_t i=0;i<tracks.size();i++){
        tracks[i].index=i;tracks[i].format=AMediaExtractor_getTrackFormat(ex.get(),i);
        const char* m=nullptr;AMediaFormat_getString(tracks[i].format,AMEDIAFORMAT_KEY_MIME,&m);tracks[i].mime=m?m:"?";
        if(video<0&&tracks[i].mime.rfind("video/",0)==0){video=int(i);tracks[i].kind=Track::VIDEO;}
    }
    if(video<0)throw std::runtime_error("the file has no video track");
    AMediaFormat* vf=tracks[video].format;
    int64_t durationUs=0;AMediaFormat_getInt64(vf,AMEDIAFORMAT_KEY_DURATION,&durationUs);
    double fps=24;{int32_t i=0;float fl=0;if(AMediaFormat_getInt32(vf,AMEDIAFORMAT_KEY_FRAME_RATE,&i)&&i>0)fps=i;else if(AMediaFormat_getFloat(vf,AMEDIAFORMAT_KEY_FRAME_RATE,&fl)&&fl>0)fps=fl;}
    const int64_t startUs=int64_t(std::llround(opt.start*1e6));
    const int64_t endUs=opt.seconds>0?startUs+int64_t(std::llround(opt.seconds*1e6)):INT64_MAX;
    const double length=std::max(0.0,(std::min<double>(double(endUs),double(durationUs))-startUs)/1e6);
    const bool segment=opt.start>0||opt.seconds>0;
    const srmodel::Model& model=opt.model?*opt.model:*findModel("");
    log<<"input: "<<tracks[video].mime<<", "<<std::fixed<<std::setprecision(3)<<fps<<" fps, "<<std::setprecision(1)<<durationUs/1e6<<" s";
    if(segment)log<<" (segment "<<opt.start<<" s + "<<length<<" s)";
    log<<"\n";
    // Some tracks start before zero (AAC priming in an MP4 edit list: the first audio frame at -23 ms).
    // MP4 output needs times >= 0, so a file read from the start moves later by that much as a whole and
    // every track keeps its exact relation. Output time = source time - shift.
    int64_t lead=0;
    if(startUs==0){
        std::unique_ptr<AMediaExtractor,void(*)(AMediaExtractor*)> pre(AMediaExtractor_new(),[](AMediaExtractor* e){AMediaExtractor_delete(e);});
        if(AMediaExtractor_setDataSourceFd(pre.get(),inFd,0,st.st_size)==AMEDIA_OK){
            for(auto& t:tracks)AMediaExtractor_selectTrack(pre.get(),t.index);
            int64_t first=0;
            for(int i=0;i<2000&&AMediaExtractor_getSampleTrackIndex(pre.get())>=0;i++){first=std::min(first,AMediaExtractor_getSampleTime(pre.get()));AMediaExtractor_advance(pre.get());}
            lead=std::min<int64_t>(-first,2000000);
        }
        if(lead>0)log<<"some tracks start "<<lead/1000.0<<" ms before zero: the whole file moves "<<lead/1000.0<<" ms later\n";
    }
    const int64_t shift=startUs-lead;

    // Output tracks: video first, then the audio and subtitle tracks the MP4 can hold.
    Mp4Writer out(outFd);
    tracks[video].slot=out.reserve();
    std::vector<std::string> subtitleLanguages;
    for(auto& t:tracks){
        if(t.kind==Track::VIDEO)continue;
        const bool audio=t.mime.rfind("audio/",0)==0;
        const bool timedText=t.mime=="text/3gpp-tt",subrip=t.mime=="application/x-subrip";
        const char* lang=nullptr;AMediaFormat_getString(t.format,AMEDIAFORMAT_KEY_LANGUAGE,&lang);
        if(audio){
            if(!opt.reencodeAudio&&Mp4Writer::accepts(t.format,opt.cacheDir)){t.kind=Track::COPY;t.note="copied";}
            else{
                try{t.aac=std::make_unique<AudioTranscoder>(t.format,out,shift);t.kind=Track::AAC;t.note="re-encoded: "+t.aac->describe;}
                catch(const std::exception& e){t.note=std::string("left out: ")+e.what();}
            }
        }else if(timedText||subrip){ // Android's MP4 muxer takes no text tracks: SubRip files instead
            const std::string l=lang&&*lang&&std::string(lang)!="und"?lang:"sub";
            const int number=int(std::count(subtitleLanguages.begin(),subtitleLanguages.end(),l))+1;
            const int fd=opt.openSubtitle?opt.openSubtitle(l,number):-1;
            if(fd>=0){subtitleLanguages.push_back(l);t.srt=std::make_unique<SrtWriter>(fd,timedText);t.kind=Track::SRT;t.note="written as a SubRip file ("+l+(number>1?" #"+std::to_string(number):"")+")";}
            else t.note="left out (no subtitle file)";
        }else t.note="left out ("+t.mime+")";
        if(t.kind==Track::COPY){t.slot=out.reserve();out.setFormat(t.slot,t.format);}
        if(t.kind==Track::AAC){t.slot=out.reserve();t.aac->slot=t.slot;}
        log<<"track "<<t.index<<": "<<t.mime<<(lang?std::string(" (")+lang+")":"")<<" "<<t.note<<"\n";
    }
    for(auto& t:tracks)if(t.kind!=Track::SKIP)check(AMediaExtractor_selectTrack(ex.get(),t.index),"select track");
    if(startUs>0)check(AMediaExtractor_seekTo(ex.get(),startUs,AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC),"seek");

    std::unique_ptr<AMediaCodec,void(*)(AMediaCodec*)> dec(AMediaCodec_createDecoderByType(tracks[video].mime.c_str()),[](AMediaCodec* c){if(c){AMediaCodec_stop(c);AMediaCodec_delete(c);}});
    if(!dec)throw std::runtime_error("no decoder for "+tracks[video].mime);
    {
        AMediaFormat* f=AMediaFormat_new();AMediaFormat_copy(f,vf);
        AMediaFormat_setInt32(f,AMEDIAFORMAT_KEY_COLOR_FORMAT,0x7F420888); // flexible YUV 4:2:0 in byte buffers
        const media_status_t s=AMediaCodec_configure(dec.get(),f,nullptr,nullptr,0);AMediaFormat_delete(f);
        check(s,"video decoder configure");check(AMediaCodec_start(dec.get()),"video decoder start");
        char* n=nullptr;if(AMediaCodec_getName(dec.get(),&n)==AMEDIA_OK&&n){log<<"decoder: "<<n<<"\n";AMediaCodec_releaseName(dec.get(),n);}
    }

    // Shared between the three threads.
    struct Slot{long frame=-1;bool ready=false,fallback=false;int64_t pts=0;double npuMs=0;std::vector<uint8_t> y,u,v;};
    Slot slot[2];std::unique_ptr<sr::Net> net[2];bool rebuild[2]={false,false};
    std::mutex m;std::condition_variable cv;bool stop=false,decodeDone=false;std::string error;
    int W=0,H=0;int32_t colorStandard=0,colorRange=0,colorTransfer=0;long npuFailures=0,fallbackFrames=0;std::string layoutText;
    auto fail=[&](const std::string& e){std::lock_guard<std::mutex> l(m);if(error.empty())error=e;stop=true;cv.notify_all();};
    auto stopped=[&]{std::lock_guard<std::mutex> l(m);return stop;};
    auto cancelled=[&]{return opt.cancel&&opt.cancel->load();};

    // Reader: compressed video into the decoder, audio into the MP4, subtitles into their files.
    std::thread reader([&]{
        std::unique_ptr<AMediaFormat,void(*)(AMediaFormat*)> sampleFormat(AMediaFormat_new(),[](AMediaFormat* f){AMediaFormat_delete(f);});
        int64_t lastTime=0;
        try{
            std::vector<uint8_t> buf(1<<16);
            for(;;){
                if(stopped()||cancelled())break;
                const int ti=AMediaExtractor_getSampleTrackIndex(ex.get());
                if(ti<0)break;
                const int64_t t=AMediaExtractor_getSampleTime(ex.get());
                Track& tr=tracks[size_t(ti)];
                if(tr.kind==Track::VIDEO){
                    if(endUs!=INT64_MAX&&t>endUs+1000000)break; // a second past the end covers reordered frames
                    ssize_t i=-1;
                    while((i=AMediaCodec_dequeueInputBuffer(dec.get(),10000))<0){
                        if(i!=AMEDIACODEC_INFO_TRY_AGAIN_LATER)throw std::runtime_error("video decoder input: status "+std::to_string(int(i)));
                        if(stopped()||cancelled())return;
                    }
                    size_t cap=0;uint8_t* b=AMediaCodec_getInputBuffer(dec.get(),size_t(i),&cap);
                    const ssize_t n=AMediaExtractor_readSampleData(ex.get(),b,cap);
                    check(AMediaCodec_queueInputBuffer(dec.get(),size_t(i),0,size_t(std::max<ssize_t>(n,0)),uint64_t(std::max<int64_t>(t,0)),0),"video decoder queue");
                }else if(t-shift>=0&&t<endUs&&tr.kind!=Track::SKIP){
                    const ssize_t size=AMediaExtractor_getSampleSize(ex.get());
                    if(size>0){
                        if(size_t(size)>buf.size())buf.resize(size_t(size));
                        const ssize_t n=AMediaExtractor_readSampleData(ex.get(),buf.data(),buf.size());
                        if(n>0){
                            if(tr.kind==Track::COPY){
                                AMediaCodecBufferInfo info{0,int32_t(n),t-shift,(AMediaExtractor_getSampleFlags(ex.get())&AMEDIAEXTRACTOR_SAMPLE_FLAG_SYNC)?1u:0u};
                                out.write(tr.slot,buf.data(),info);
                            }else if(tr.kind==Track::AAC)tr.aac->feed(buf.data(),size_t(n),t);
                            else{
                                int64_t d=0;
                                if(AMediaExtractor_getSampleFormat(ex.get(),sampleFormat.get())!=AMEDIA_OK||!AMediaFormat_getInt64(sampleFormat.get(),AMEDIAFORMAT_KEY_DURATION,&d))d=0;
                                tr.srt->add(t-shift,d,buf.data(),size_t(n));
                            }
                        }
                    }
                    lastTime=std::max(lastTime,t-shift);
                }
                AMediaExtractor_advance(ex.get());
            }
            for(auto& t:tracks)if(t.srt)t.srt->finish(lastTime);
            if(stopped())return;
            for(;;){ // end of stream into the decoder
                const ssize_t i=AMediaCodec_dequeueInputBuffer(dec.get(),10000);
                if(i>=0){check(AMediaCodec_queueInputBuffer(dec.get(),size_t(i),0,0,0,AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM),"video decoder end");break;}
                if(stopped())return;
            }
            for(auto& t:tracks)if(t.aac)t.aac->finish();
        }catch(const std::exception& e){fail(std::string("reading: ")+e.what());}
    });

    // NPU thread: decoded frames into an NPU buffer, network on them.
    std::thread npu([&]{
        try{
            YuvLayout L;int cl=0,ct=0;long k=0;
            for(;;){
                if(stopped())return;
                AMediaCodecBufferInfo info{};
                const ssize_t i=AMediaCodec_dequeueOutputBuffer(dec.get(),&info,10000);
                if(i==AMEDIACODEC_INFO_TRY_AGAIN_LATER||i==AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED)continue;
                if(i==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED){
                    AMediaFormat* f=AMediaCodec_getOutputFormat(dec.get());
                    int l=0,t=0,r=0,b=0;
                    try{L=yuvLayout(f);cropOf(f,l,t,r,b);}catch(...){AMediaFormat_delete(f);throw;}
                    int32_t v=0;
                    if(AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_COLOR_STANDARD,&v))colorStandard=v;
                    if(AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_COLOR_RANGE,&v))colorRange=v;
                    if(AMediaFormat_getInt32(f,AMEDIAFORMAT_KEY_COLOR_TRANSFER,&v))colorTransfer=v;
                    AMediaFormat_delete(f);
                    if(colorTransfer==6||colorTransfer==7)throw std::runtime_error("HDR video (PQ/HLG) is not supported yet");
                    const int w=(r-l+1)&~1,h=(b-t+1)&~1;
                    if(W==0){
                        if(w<64||h<64||2*w>3840||2*h>2176)throw std::runtime_error("video size "+std::to_string(w)+"x"+std::to_string(h)+" is not supported (up to 1920x1088)");
                        if(!opt.plain){net[0]=makeNet(model,w,h,opt.cacheDir);net[1]=makeNet(model,w,h,opt.cacheDir,net[0]->dev.name);}
                        for(auto& s:slot){if(opt.plain)s.y.resize(size_t(w)*h);s.u.resize(size_t(w/2)*(h/2));s.v.resize(s.u.size());}
                        std::lock_guard<std::mutex> g(m);W=w;H=h;layoutText=L.text;
                    }else if(w!=W||h!=H)throw std::runtime_error("the video size changes inside the file");
                    cl=l;ct=t;continue;
                }
                if(i<0)throw std::runtime_error("video decoder output: status "+std::to_string(int(i)));
                if(info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM){AMediaCodec_releaseOutputBuffer(dec.get(),size_t(i),false);break;}
                const int64_t pts=info.presentationTimeUs;
                if(W==0||info.size<=0||pts<startUs||pts>=endUs){AMediaCodec_releaseOutputBuffer(dec.get(),size_t(i),false);continue;}
                const int s=int(k&1);
                {std::unique_lock<std::mutex> l(m);cv.wait(l,[&]{return stop||!slot[s].ready;});if(stop){AMediaCodec_releaseOutputBuffer(dec.get(),size_t(i),false);return;}}
                if(rebuild[s]){rebuild[s]=false;net[s]=makeNet(model,W,H,opt.cacheDir,net[0]?net[0]->dev.name:"");}
                size_t size=0;const uint8_t* d=AMediaCodec_getOutputBuffer(dec.get(),size_t(i),&size)+info.offset;
                copyFrame(d,L,cl,ct,W,H,opt.plain?slot[s].y.data():net[s]->in,slot[s].u.data(),slot[s].v.data());
                AMediaCodec_releaseOutputBuffer(dec.get(),size_t(i),false);
                double ms=0;bool fallback=opt.plain;
                if(!opt.plain){
                    try{ms=net[s]->run();}
                    catch(const std::exception& e){ // this frame bilinear; the graph is rebuilt before its next use
                        fallback=true;rebuild[s]=true;
                        if(++npuFailures>10)throw std::runtime_error(std::string("the NPU keeps failing: ")+e.what());
                    }
                }
                {std::lock_guard<std::mutex> g(m);slot[s].frame=k;slot[s].pts=pts-shift;slot[s].npuMs=ms;slot[s].fallback=fallback;slot[s].ready=true;}
                cv.notify_all();k++;
            }
            std::lock_guard<std::mutex> g(m);decodeDone=true;cv.notify_all();
        }catch(const std::exception& e){fail(std::string("decoding: ")+e.what());}
    });

    // This thread: compose each 4K frame straight into the encoder's buffer, encode, report progress.
    std::unique_ptr<Encoder> enc;Pool pool(3);long k=0;int64_t lastPts=0;
    const double t0=nowMs();double lastReport=t0,npuSum=0,composeSum=0;long reportFrames=0;
    std::vector<uint8_t> prevY,prevD;bool havePrev=false; // Options::steady
    try{
        for(;;k++){
            const int s=int(k&1);
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l,[&]{return stop||decodeDone||(slot[s].ready&&slot[s].frame==k);});
                if(stop)break;
                if(!(slot[s].ready&&slot[s].frame==k))break; // all decoded frames are done
            }
            if(cancelled())break;
            if(!enc){
                EncoderOptions eo;eo.width=2*W;eo.height=2*H;eo.fps=fps;
                eo.bitrate=opt.bitrate>0?opt.bitrate:int(std::clamp(20e6*fps/24,8e6,60e6));
                if(colorStandard>0)eo.colorStandard=colorStandard;
                if(colorRange>0)eo.colorRange=colorRange;
                if(colorTransfer>0)eo.colorTransfer=colorTransfer;
                int32_t sw=0,sh=0;
                if(AMediaFormat_getInt32(vf,AMEDIAFORMAT_KEY_SAR_WIDTH,&sw)&&AMediaFormat_getInt32(vf,AMEDIAFORMAT_KEY_SAR_HEIGHT,&sh)&&sw>0&&sh>0&&sw!=sh){eo.sarWidth=sw;eo.sarHeight=sh;}
                enc=std::make_unique<Encoder>(eo,out,tracks[video].slot);
                log<<"decoded "<<W<<"x"<<H<<" ("<<layoutText<<"), colour standard "<<colorStandard<<" range "<<colorRange<<" transfer "<<colorTransfer<<" (0: not signalled)\n";
                log<<"encoder: "<<enc->name<<", "<<eo.width<<"x"<<eo.height<<", "<<eo.bitrate/1e6<<" Mbit/s, colour "<<eo.colorStandard<<"/"<<eo.colorRange<<"/"<<eo.colorTransfer;
                if(eo.sarWidth)log<<", pixel aspect "<<eo.sarWidth<<":"<<eo.sarHeight;
                log<<(enc->note.empty()?"":", "+enc->note)<<"\n";
                log<<(opt.plain?std::string("network: none (bilinear)"):"network: "+std::string(model.name)+" ("+std::to_string(model.macsPerPixel)+" MAC/px) on "+net[0]->dev.name)<<"\n";
            }
            Planes p;if(!enc->begin(p))throw std::runtime_error("no encoder input buffer within 2 s");
            Frame f;f.y=opt.plain?slot[s].y.data():net[s]->in;f.yStride=W;f.u=slot[s].u.data();f.v=slot[s].v.data();f.uvStride=W/2;f.uvStep=1;f.width=W;f.height=H;
            const double c0=nowMs();
            if(opt.steady&&!opt.plain&&!slot[s].fallback){
                // Where the low-res luma moved by at most 3 since the previous frame, the detail becomes the
                // average with that frame's (bytes 128+d, rounding up: the same as tools/film_compare.py).
                uint8_t* D=net[s]->out;const uint8_t* Y=net[s]->in;const size_t n=size_t(W)*H;
                if(prevY.size()!=n){prevY.resize(n);prevD.resize(4*n);havePrev=false;}
                if(havePrev)pool.run(16,[&](int b){
                    const size_t a=n*size_t(b)/16,e=n*size_t(b+1)/16;
                    for(size_t i=a;i<e;i++)if(std::abs(int(Y[i])-int(prevY[i]))<=3)
                        for(int c=0;c<4;c++)D[4*i+c]=uint8_t((D[4*i+c]+prevD[4*i+c]+1)>>1);
                });
                std::memcpy(prevY.data(),Y,n);std::memcpy(prevD.data(),D,4*n);havePrev=true;
            }else havePrev=false;
            compose(pool,f,(opt.plain||slot[s].fallback)?nullptr:net[s]->out,p);
            composeSum+=nowMs()-c0;npuSum+=slot[s].npuMs;reportFrames++;
            if(slot[s].fallback&&!opt.plain)fallbackFrames++;
            enc->submit(slot[s].pts);lastPts=slot[s].pts;
            {std::lock_guard<std::mutex> g(m);slot[s].ready=false;}
            cv.notify_all();
            const double now=nowMs();
            if(opt.progress&&now-lastReport>=1000){
                Progress pr;pr.frames=k+1;pr.position=(lastPts-lead)/1e6;pr.length=length;pr.fps=reportFrames*1000/(now-lastReport);pr.npuMs=npuSum/reportFrames;pr.composeMs=composeSum/reportFrames;
                opt.progress(pr);lastReport=now;npuSum=composeSum=0;reportFrames=0;
            }
        }
    }catch(const std::exception& e){fail(std::string("encoding: ")+e.what());}
    {std::lock_guard<std::mutex> g(m);if(!decodeDone||cancelled())stop=true;}
    cv.notify_all();
    reader.join();npu.join();
    try{if(enc)enc->finish(lastPts);}catch(const std::exception& e){fail(std::string("finishing the video: ")+e.what());}
    try{out.finish();}catch(const std::exception& e){fail(std::string("closing the MP4: ")+e.what());}
    const double seconds=(nowMs()-t0)/1000;
    log<<"frames: "<<(enc?enc->frames:0)<<" in "<<std::setprecision(1)<<seconds<<" s ("<<(enc?enc->frames/std::max(seconds,1e-3):0)<<" fps)";
    if(fallbackFrames)log<<", "<<fallbackFrames<<" frames bilinear after NPU errors";
    if(enc)log<<", video "<<std::setprecision(2)<<enc->bytes*8/std::max(1e-3,enc->frames/fps)/1e6<<" Mbit/s";
    log<<"\n";
    for(auto& t:tracks)if(t.srt)log<<"subtitles "<<t.index<<": "<<t.srt->cues()<<" cues\n";
    if(cancelled())log<<"stopped early on request; the file ends at "<<std::setprecision(1)<<lastPts/1e6<<" s\n";
    else if(error.empty()&&(!enc||enc->frames==0))error="no video frame was decoded";
    if(!error.empty())throw std::runtime_error(error+"\n"+log.str());
    return log.str();
}

}  // namespace film
