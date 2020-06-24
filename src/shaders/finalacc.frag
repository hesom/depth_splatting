#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, rgba32f) coherent restrict image2DArray depthAccTexture;
uniform layout(binding = 1, rgba32f) coherent restrict image2DArray colorAccTexture;
uniform layout(binding = 2, r32ui) coherent restrict uimage2D pointerTexture;

out vec4 fcolor;

void main(){
    ivec2 coords = ivec2(gl_FragCoord.xy);
    uint pointer = imageLoad(pointerTexture, coords).r;

    vec4 acc = vec4(0);
    for(int i = 0; i < pointer; i++){
        vec4 color = imageLoad(colorAccTexture, ivec3(coords, i));
        acc += color;
    }

    acc /= pointer;
    
    fcolor = acc;
}