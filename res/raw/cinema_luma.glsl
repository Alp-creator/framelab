#extension GL_OES_EGL_image_external : require
precision highp float;
uniform samplerExternalOES video;
uniform mat4 transform;
uniform vec2 invLR;
varying vec2 pos;
float y(vec2 p) {
    vec2 uv = (transform * vec4(p,0.,1.)).xy;
    return dot(texture2D(video,uv).rgb,vec3(.299,.587,.114));
}
void main() {
    // glReadPixels visits the bottom row first. Give the network a top-down image.
    vec2 q = vec2(pos.x,1.-pos.y);
    vec2 dx = vec2(invLR.x,0.);
    gl_FragColor = vec4(y(q-1.5*dx),y(q-.5*dx),y(q+.5*dx),y(q+1.5*dx));
}
