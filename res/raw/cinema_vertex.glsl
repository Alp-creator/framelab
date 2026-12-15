precision highp float;
attribute vec2 p;
varying vec2 pos;
void main() {
    pos = p * .5 + .5;
    gl_Position = vec4(p, 0., 1.);
}
