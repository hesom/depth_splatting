#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

uniform layout(location = 0) sampler2D positionTexture;
uniform layout(location = 1) sampler2D viewposTexture;

uniform int viewportWidth;
uniform int viewportHeight;

uniform int iterationVis;

uniform mat4 modelview;

uniform int anisotropic;

struct Point {
  vec4 position;
  vec4 normal;
  vec4 covariance1;
  vec4 covariance2;
  vec4 color;
  float confidence;
  float radius;
};

uint idBuffer[128];

layout(std430, binding = 0) restrict readonly buffer shader_data { Point points[]; };

out vec4 fcolor;

// constants for globalized newton method
const float alpha1 = 1e-4;
const float alpha2 = 0.9;
const int p = 4;
const float beta = 0.5;
const float gamma = 1e-4;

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

void localNormalAndAverage(out vec3 n, out vec3 a, vec3 x, uint pointer) {
  a = vec3(0);
  n = vec3(0);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  float weightsSum = 0;

  const mat3 M = mat3(modelview);
  const mat3 Minv = transpose(M);

  for (int i = 0; i < pointer; i++) {

    Point p = points[idBuffer[i]];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = M * p.normal.xyz;

    float R = p.radius;

    mat3 sigma = mat3(1);

    if (anisotropic != 0) {
      sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y, p.covariance2.x, p.covariance1.y, p.covariance2.z,
                   p.covariance2.y, p.covariance2.z, p.covariance1.z);
      sigma = M * sigma * Minv;
    }

    float d = sqrt(dot(x - pos, sigma * (x - pos)));

    // float w = exp(-(d * d)/(R*R));
    // float w = 1/(d*d);
    float w = clamp(pow(1 - d / R, 4) * (4 * d / R + 1), 0.0, 1.0);
    // float w = 1/(d + 1e-6);

    if (!isnan(w) && !isinf(w)) {
      n += w * normal;
      a += w * pos;
      weightsSum += w;
    }
  }

  n = normalize(n);
  a /= weightsSum;
}

void WNP(out float W, out vec3 N, out vec3 P, vec3 x, uint pointer) {

  const mat3 M = mat3(modelview);
  const mat3 Minv = transpose(M);

  W = 0;
  N = vec3(0);
  P = vec3(0);

  for (int i = 0; i < pointer; i++) {
    Point p = points[idBuffer[i]];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = M * p.normal.xyz;

    float R = p.radius + 1e-4;
    mat3 sigma = mat3(1);

    if (anisotropic != 0) {
      sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y, p.covariance2.x, p.covariance1.y, p.covariance2.z,
                   p.covariance2.y, p.covariance2.z, p.covariance1.z);
    }
    sigma = M * sigma * Minv;
    float d = sqrt(dot(x - pos, sigma * (x - pos)));
    float w = max(pow(1 - d / R, 4) * (4 * d / R + 1), 0);
    if (w == 0)
      continue;

    W += w;
    N += w * normal;
    P += w * pos;
  }

  N /= W;
  P /= W;

  N = normalize(N);
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  uint pointer = imageLoad(pointerTexture, coords).r;

  vec3 fragWorldPos = texture(positionTexture, uv).xyz;
  vec3 fragViewPos = texture(viewposTexture, uv).xyz;
  float d0 = fragViewPos.z;

  if (pointer == 0) {
    fcolor = vec4(0);
    return;
  }

  // cache points in local storage
  float maxDist = 0;
  float minDist = 9999999.0;

  vec3 ray = -normalize(fragViewPos);

  for (int i = 0; i < pointer; i++) {
    uint id = imageLoad(indexTexture, ivec3(coords, i)).r;

    Point p = points[id];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = mat3(modelview) * p.normal.xyz;

    float d = dot(pos, normal) / (dot(ray, normal));

    vec3 intersect = d * ray;
    float dist = length(intersect);

    maxDist = max(dist, maxDist);
    minDist = min(dist, minDist);

    idBuffer[i] = id;
  }

  float dd = 0;

  // almost orthogonal projection
  vec3 l0 = vec3(0, 0, 0);
  vec3 viewDir = -normalize(fragViewPos - l0);

  vec3 x = fragViewPos;
  vec3 x0 = x;
  // for (int iter = 0; iter < 20; iter++) {
  //   vec3 a;
  //   vec3 n;
  //   localNormalAndAverage(n, a, x, pointer);
  //   float f = dot(n, x0 - a);
  //   x = x0 - f * n;

  //   float alpha = dot(x - l0, n) / dot(viewDir, n);
  //   x = l0 + alpha * viewDir;
  // }

  int numIter = 40;
  float oldF = 0;
  float oldT = minDist;
  float t_hit = 0;
  for (int iter = 0; iter < numIter; iter++) {
    float t = mix(minDist, maxDist, iter / (numIter - 1));
    x = l0 - t * viewDir;

    float w;
    vec3 n;
    vec3 a;

    WNP(w, n, a, x, pointer);

    if (w == 0)
      continue;
    float F = dot(x - a, n);
    if (F * oldF < 0) {
      t_hit = mix(oldT, t, oldF / (oldF - F));
      break;
    }
    oldF = F;
    oldT = t;
  }

  x = l0 - t_hit * viewDir;

  if(minDist == maxDist){
    Point p = points[idBuffer[0]];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = mat3(modelview) * p.normal.xyz;

    float d = dot(pos, normal) / (dot(ray, normal));

    x = d * ray;
  }else if(t_hit == 0.0){
    x = vec3(0,0,0);
  }

  dd = x.z;

  fcolor = vec4(-dd);
}