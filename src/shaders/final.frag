#version 450 core

out vec4 FragColor;

in vec2 TexCoords;

layout(location=0) uniform sampler2D colorAccTexture;
layout(location=1) uniform sampler2D depthAccTexture;
layout(location=2) uniform sampler2D counterTexture;

float LinearizeDepth(vec2 uv)
{
    float f = 8.0f;
    float n = 0.1f;
    float z = texture(depthAccTexture, uv).x;
    float counter = texture(counterTexture, TexCoords).r;
    z /= counter;
    return (2.0 * n) / (f + n - z * (f - n));	
}

void main()
{
    vec4 color = texture(colorAccTexture, TexCoords);
    float counter = texture(counterTexture, TexCoords).r;
    float d = texture(depthAccTexture, TexCoords).r;
    color /= counter;
    d = LinearizeDepth(TexCoords);
    FragColor = vec4(color.rgb, 1.0);
    gl_FragDepth = d;
}