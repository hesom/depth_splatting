#version 450 core

layout(points) in;

layout(points, max_vertices = 3) out;

in VertexData {
  vec3 vColor;
  vec4 vPos;
  vec3 vNormal;
  flat vec3 viewCenter;
  flat float R;
  flat vec2 vCurvature;
}
inData[];

out VertexData {
  vec3 vColor;
  vec4 vPos;
  vec3 vNormal;
  flat vec3 viewCenter;
  flat float R;
  flat vec2 vCurvature;
}
outData;

void main() {

  for (int i = 0; i < 1; i++) {
    gl_Position = gl_in[i].gl_Position;
    outData.vColor = inData[i].vColor;
    outData.vPos = inData[i].vPos;
    outData.vNormal = inData[i].vNormal;
    outData.viewCenter = inData[i].viewCenter;
    outData.R = inData[i].R;
    outData.vCurvature = inData[i].vCurvature;
    EmitVertex();
  }

  EndPrimitive();
}