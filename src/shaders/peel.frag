#version 450 core

smooth in vec3 vColor;
smooth in vec3 viewPos;
flat in vec3 viewCenter;
flat in vec3 viewNormal;

layout(location=0) uniform sampler2D depthMap;
uniform int firstPass;
uniform int viewportWidth;
uniform int viewportHeight;

layout(location=0) out vec4 color;
layout(location=1) out vec4 normal;
layout(location=2) out vec4 center;
layout(location=3) out vec4 position;

float near = 0.01;
float far = 8.0;

float LinearizeDepth(float depth) 
{
    float z = depth * 2.0 - 1.0; // back to NDC 
    return (2.0 * near * far) / (far + near - z * (far - near));	
}

void main()
{
    if(firstPass != 1)
    {
        vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
        float previousDepth = texture(depthMap, uv).r;
        if(gl_FragCoord.z <= previousDepth)
        {
            discard;
        }
    }

    color = vec4(vColor, 1.0);
    normal = vec4(viewNormal, 0.0);
    center = vec4(viewCenter, 1.0);
    position = vec4(viewPos, 1.0);
}