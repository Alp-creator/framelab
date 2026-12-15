#extension GL_OES_EGL_image_external : require
precision highp float;
uniform samplerExternalOES video;
uniform sampler2D detail;
uniform mat4 transform;
uniform vec2 lr;
uniform vec2 source;
uniform float mode;
uniform float split;
varying vec2 pos;
vec3 sampleFilm(vec2 p) {
    vec2 uv = (transform * vec4(clamp(p,0.,1.),0.,1.)).xy;
    return texture2D(video,uv).rgb;
}
float luma(vec3 rgb) {return dot(rgb,vec3(.299,.587,.114));}
void main() {
    vec3 c=sampleFilm(pos);
    // 0 = unfiltered reference, 1 = GPU filter, 2 = neural residual.
    if (pos.x>=split && mode>1.5) {
        vec2 high=floor(vec2(pos.x,1.-pos.y)*lr*2.);
        vec2 cell=floor(high*.5);
        vec2 f=high-2.*cell;
        vec4 phase=vec4((1.-f.x)*(1.-f.y),f.x*(1.-f.y),(1.-f.x)*f.y,f.x*f.y);
        float diff=dot(texture2D(detail,(cell+.5)/lr),phase)-128./255.;
        // Suppress the zero-padding boundary and cap unusually strong halos.
        vec2 border=min(cell,lr-1.-cell);
        c+=clamp(diff,-.115,.115)*smoothstep(0.,3.,min(border.x,border.y));
    } else if(pos.x>=split && mode>.5) {
        vec2 dx=vec2(1./source.x,0.),dy=vec2(0.,1./source.y);
        float a=luma(sampleFilm(pos-dx)),b=luma(sampleFilm(pos+dx));
        float d=luma(sampleFilm(pos-dy)),e=luma(sampleFilm(pos+dy));
        float y=luma(c);
        float lo=min(y,min(min(a,b),min(d,e)));
        float hi=max(y,max(max(a,b),max(d,e)));
        float edge=y-.25*(a+b+d+e);
        float gain=.58*smoothstep(.012,.065,hi-lo);
        float sharpen=clamp(edge*gain,-.035,.035);
        c+=clamp(sharpen,lo-y,hi-y);
    }
    if(split>0. && abs(pos.x-split)*lr.x*2.<2.) c=vec3(.45,.96,.81);
    gl_FragColor=vec4(c,1.);
}
