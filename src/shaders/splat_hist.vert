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

const float eps = 1e-2;
const float PI = 3.1415926535897932384626433832795;
float trace(mat3 A) { return A[0][0] + A[1][1] + A[2][2]; }

vec3 eigenvalues(mat3 A) {
  vec3 eigs = vec3(0);
  float p1 = pow(A[0][1], 2) + pow(A[0][2], 2) + pow(A[1][2], 2);
  if (p1 == 0) {
    eigs.x = A[0][0];
    eigs.y = A[1][1];
    eigs.z = A[2][2];
  } else {
    float q = trace(A) / 3;
    float p2 = pow(A[0][0] - q, 2) + pow(A[1][1] - q, 2) + pow(A[2][2] - q, 2) + 2 * p1;
    float p = sqrt(p2 / 6);

    mat3 B = (1 / p) * (A - q * mat3(1));
    float r = determinant(B) / 2;

    float phi = 0;
    if (r <= -1) {
      phi = PI / 3;
    } else if (r >= 1) {
      phi = 0;
    } else {
      phi = acos(r) / 3;
    }

    eigs.x = q + 2 * p * cos(phi);
    eigs.z = q + 2 * p * cos(phi + (2 * PI / 3));
    eigs.y = 3 * q - eigs.x - eigs.z;
  }

  return eigs;
}

float min3(vec3 v) { return min(min(v.x, v.y), v.z); }
float max3(vec3 v) { return max(max(v.x, v.y), v.z); }

vec3 eigenvectorFromCrossProduct(mat3 A){
  vec3 v1 = A[0];
  vec3 v2 = A[1];
  vec3 v3 = A[2];

  // check linear indepdendence
  float d1 = abs(dot(normalize(v1), normalize(v2)));
  if(d1 < 1){
    return cross(v1, v2);
  }

  float d2 = abs(dot(normalize(v1), normalize(v3)));
  if(d2 < 1){
    return cross(v1, v3);
  }

  float d3 = abs(dot(normalize(v2), normalize(v3)));
  if(d3 < 1){
    return cross(v2, v3);
  }
}

float getLargestProjectedEigenvalue(mat3 A) {
  // A = inverse(A);

  vec3 eigs = eigenvalues(A);
  mat3 A1 = A - eigs.x * mat3(1);
  mat3 A2 = A - eigs.y * mat3(1);
  mat3 A3 = A - eigs.z * mat3(1);

  vec3 v1 = eigenvectorFromCrossProduct(A1);
  vec3 v2 = eigenvectorFromCrossProduct(A2);
  vec3 v3 = eigenvectorFromCrossProduct(A3);

  v1 = eigs.x * normalize(v1);
  v2 = eigs.y * normalize(v2);
  v3 = eigs.z * normalize(v3);

  // project to camera plane
  vec3 n = vec3(0, 0, 1);
  vec3 w1 = v1 - dot(v1, n);
  vec3 w2 = v2 - dot(v2, n);
  vec3 w3 = v3 - dot(v3, n);

  vec3 norms;
  norms.x = length(w1);
  norms.y = length(w2);
  norms.z = length(w3);

  return sqrt(max3(norms));
}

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

  // float R = getLargestProjectedEigenvalue(sigma);
  float R = 1.5*radius;
  
  vec3 viewCenter = (modelview * vec4(offset, 1.0)).xyz;
  vec3 dir = normalize(viewCenter.xyz);
  //axis = cross(dir, currOrientation);
  //theta = acos(dot(currOrientation, dir));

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