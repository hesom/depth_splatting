#version 450 core

layout(points) in;

layout(line_strip, max_vertices = 6) out;

in VertexData {
  vec3 vColor;
  vec4 vPos;
  vec3 vNormal;
  flat vec3 viewCenter;
  flat float R;
  flat vec2 vCurvature;
  flat vec3 vE1;
  flat float gradIntensity;
  flat float gradSlope;
  flat vec4 cameraPos;
}
inData[];

out VertexData {
  vec3 vColor;
  vec4 vPos;
  vec3 vNormal;
  flat vec3 viewCenter;
  flat float R;
  flat vec2 vCurvature;
  flat vec3 vE1;
  flat float gradIntensity;
  flat float gradSlope;
  flat vec4 cameraPos;
}
outData;

uniform mat4 projection;

const vec3 NORMAL_COLOR = vec3(1.0, 0.0, 0.0);
const vec3 E1_COLOR = vec3(0.0, 1.0, 0.0);
const vec3 E2_COLOR = vec3(0.0, 0.0, 1.0);

const float FACTOR = 0.7;


void main() {

const vec4 EPS = 0.002 * vec4(inData[0].vNormal, 0.0); 

  // normal
  gl_Position = projection * (inData[0].vPos + EPS);
  outData.vColor = NORMAL_COLOR;
  outData.vPos = inData[0].vPos;
  outData.vNormal = inData[0].vNormal;
  outData.viewCenter = inData[0].viewCenter;
  outData.R = 0;
  outData.vCurvature = inData[0].vCurvature;
  outData.gradIntensity = inData[0].gradIntensity;
  outData.gradSlope = inData[0].gradSlope;
  outData.cameraPos = inData[0].cameraPos;
  EmitVertex();

  gl_Position = projection * (inData[0].vPos + FACTOR * inData[0].R * vec4(inData[0].vNormal, 0.0f) + EPS);
  outData.vColor = NORMAL_COLOR;
  outData.vPos = inData[0].vPos;
  outData.vNormal = inData[0].vNormal;
  outData.viewCenter = inData[0].viewCenter;
  outData.R = 0;
  outData.vCurvature = inData[0].vCurvature;
  outData.gradIntensity = inData[0].gradIntensity;
  outData.gradSlope = inData[0].gradSlope;
  outData.cameraPos = inData[0].cameraPos;
  EmitVertex();

  EndPrimitive();

  // first principal direction
  gl_Position = projection * (inData[0].vPos + EPS);
  outData.vColor = E1_COLOR;
  outData.vPos = inData[0].vPos;
  outData.vNormal = inData[0].vNormal;
  outData.viewCenter = inData[0].viewCenter;
  outData.R = 0;
  outData.vCurvature = inData[0].vCurvature;
  outData.gradIntensity = inData[0].gradIntensity;
  outData.gradSlope = inData[0].gradSlope;
  outData.cameraPos = inData[0].cameraPos;
  EmitVertex();

  gl_Position = projection * (inData[0].vPos + FACTOR * inData[0].R * vec4(inData[0].vE1, 0.0f) + EPS);
  outData.vColor = E1_COLOR;
  outData.vPos = inData[0].vPos;
  outData.vNormal = inData[0].vNormal;
  outData.viewCenter = inData[0].viewCenter;
  outData.R = 0;
  outData.vCurvature = inData[0].vCurvature;
  outData.gradIntensity = inData[0].gradIntensity;
  outData.gradSlope = inData[0].gradSlope;
  outData.cameraPos = inData[0].cameraPos;
  EmitVertex();

  EndPrimitive();

  // second principal direction

  vec3 dir = cross(inData[0].vNormal, inData[0].vE1);
  dir = normalize(dir);

  gl_Position = projection * (inData[0].vPos + EPS);
  outData.vColor = E2_COLOR;
  outData.vPos = inData[0].vPos;
  outData.vNormal = inData[0].vNormal;
  outData.viewCenter = inData[0].viewCenter;
  outData.R = 0;
  outData.vCurvature = inData[0].vCurvature;
  outData.gradIntensity = inData[0].gradIntensity;
  outData.gradSlope = inData[0].gradSlope;
  outData.cameraPos = inData[0].cameraPos;
  EmitVertex();

  gl_Position = projection * (inData[0].vPos + FACTOR * inData[0].R * vec4(dir, 0.0f) + EPS);
  outData.vColor = E2_COLOR;
  outData.vPos = inData[0].vPos;
  outData.vNormal = inData[0].vNormal;
  outData.viewCenter = inData[0].viewCenter;
  outData.R = 0;
  outData.vCurvature = inData[0].vCurvature;
  outData.gradIntensity = inData[0].gradIntensity;
  outData.gradSlope = inData[0].gradSlope;
  outData.cameraPos = inData[0].cameraPos;
  EmitVertex();

  EndPrimitive();
}