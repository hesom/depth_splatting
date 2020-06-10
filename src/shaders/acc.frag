#version 450 core

in vec3 vColor;

uniform layout(binding=0, r32ui) coherent restrict uimage2D depthAccTexture;
uniform layout(binding=1, rgba32ui) coherent restrict uimage2D colorAccTexture;

out vec4 FragColor;

void main()
{
    uvec3 tmp = imageLoad(colorAccTexture, ivec2(gl_FragCoord.xy)).rgb;
    FragColor = vec4(vec3(tmp)/255.0f, 1.0f);

    imageStore(colorAccTexture, ivec2(gl_FragCoord.xy), uvec4(tmp + uvec3(1,1,1),1));
}