#version 450 core
#extension GL_NV_shader_atomic_float : require

in vec3 vColor;

uniform layout(binding=0, r32f) coherent image2D depthAccTexture;
uniform layout(binding=1, rgba32f) coherent image2D colorAccTexture;

out vec4 FragColor;

void main()
{
    float tmp = imageAtomicAdd(depthAccTexture, ivec2(gl_FragCoord.xy), 0.05);
    //imageStore(depthAccTexture, ivec2(gl_FragCoord.xy), vec4(tmp + 0.05,1));
    memoryBarrier();
    float tmp2 = imageLoad(depthAccTexture, ivec2(gl_FragCoord.xy)).r;
    FragColor = vec4(vec3(tmp2), 1.0f);
}