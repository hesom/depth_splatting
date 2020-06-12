#version 450 core

in vec3 vColor;

layout(location=0) out vec4 FragColor;
layout(location=1) out vec4 counter;
layout(location=2) out vec4 accDepth;

void main()
{
    FragColor = vec4(vColor, 1.0f);
    counter = vec4(1.0f, 1.0f, 1.0f, 1.0f);
    float d = gl_FragCoord.z;
    accDepth = vec4(d, d, d, 1.0);
}