#version 450 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 offset;
layout(location = 2) in vec3 normal;
layout(location = 3) in vec3 color;
layout(location = 4) in float radius;
layout(location = 5) in vec4 covariance1;
layout(location = 6) in vec4 covariance2;
layout(location = 7) in vec2 curvature;
layout(location = 8) in vec3 e1;
layout(location = 9) in float gradIntensity;
layout(location = 10) in float gradSlope;
layout(location = 11) in vec4 cameraPos;

uniform mat4 modelview;
uniform mat4 projection;

smooth out vec4 vPos;

out VertexData {
  vec3 vColor;
  vec4 vPos;
  vec3 vNormal;
  flat vec3 viewCenter;
  flat float R;
  flat vec2 vCurvature;
  flat vec3 vE1;
  flat mat3 sigma;
  flat float gradIntensity;
  flat float gradSlope;
  flat float minUncertainty;
  flat float maxUncertainty;
  flat vec4 cameraPos;
}
outData;

mat3 extractSigma(vec4 covariance1, vec4 covariance2) {
  return mat3(covariance1.x, covariance2.x, covariance2.y, covariance2.x, covariance1.y, covariance2.z, covariance2.y,
              covariance2.z, covariance1.z);
}


mat4 rotationMatrix(vec3 axis, float angle) {
  axis = normalize(axis);
  float s = sin(angle);
  float c = cos(angle);
  float oc = 1.0 - c;

  return mat4(oc * axis.x * axis.x + c, oc * axis.x * axis.y - axis.z * s, oc * axis.z * axis.x + axis.y * s, 0.0,
              oc * axis.x * axis.y + axis.z * s, oc * axis.y * axis.y + c, oc * axis.y * axis.z - axis.x * s, 0.0,
              oc * axis.z * axis.x - axis.y * s, oc * axis.y * axis.z + axis.x * s, oc * axis.z * axis.z + c, 0.0, 0.0,
              0.0, 0.0, 1.0);
}

void main() {
  vec3 currOrientation = vec3(0.0, 0.0, 1.0); // straight to the front
  vec3 axis = cross(normal, currOrientation);
  float theta = acos(dot(currOrientation, normalize(normal)));
  mat3 sigma = extractSigma(covariance1, covariance2);
  sigma = mat3(modelview) * sigma * transpose(mat3(modelview));

  vec3 viewCenter = (modelview * vec4(offset, 1.0)).xyz;

  float R = 1.0 * radius;

  // rotate each point such that the currOrientation and the target orientation (normal) align
  mat3 rot = mat3(rotationMatrix(axis, theta));
  outData.vPos = modelview * vec4(rot * (R * aPos) + offset, 1.0);
  outData.vNormal = (inverse(transpose(modelview)) * vec4(normal, 0.0)).xyz;
  outData.viewCenter = (modelview * vec4(offset, 1.0)).xyz;
  outData.sigma = sigma;

  gl_Position = projection * outData.vPos;

  outData.vColor = color;
  outData.R = R;
  outData.vCurvature = curvature;
  outData.vE1 = (inverse(transpose(modelview)) * vec4(e1, 0.0)).xyz;
  outData.gradIntensity = gradIntensity;
  outData.gradSlope = gradSlope;
  outData.minUncertainty = covariance1.w;
  outData.maxUncertainty = covariance2.w;
  outData.cameraPos = modelview * cameraPos;
}