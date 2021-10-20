#version 450 core

in vec2 TexCoords;

layout(location = 0) uniform sampler2D tex;

uniform int viewportWidth;
uniform int viewportHeight;

out vec4 fcolor;

const float scale = 1.0 / (2e-2);
const float angleScale = 1.0 / 30.0;

void main() {

    vec2 pos = gl_FragCoord.xy / vec2(viewportWidth, viewportHeight);
    vec4 mappedColor = vec4(0.0);
  
    float x = texture(tex, TexCoords).r;
    mappedColor = texture(cmapTex, scale * x);

    if (pos.x > 0.95) {
        fcolor = texture(cmapTex, pos.y);
    } else {
        fcolor = mappedColor;
    }
}