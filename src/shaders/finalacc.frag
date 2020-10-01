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
uniform int showNormals;
uniform float scale;
uniform int secondPass;
uniform float EPS;

struct Point {
  vec4 position;
  vec4 normal;
  vec4 covariance1;
  vec4 covariance2;
  vec4 color;
  vec2 curvature;
  float confidence;
  float radius;
};

uint idBuffer[128];

layout(std430, binding = 0) restrict readonly buffer shader_data { Point points[]; };

out vec4 fcolor;

const float PI = 3.1415926535897932384626433832795;

const float EARLY_STOP_DIST = 1e-5;
const uint MAX_ITER = 100;
const float MAX_SECONDARY_DIST = 0.05;

const mat3 M = mat3(modelview);
const mat3 Minv = transpose(M);

float trace(mat3 A) { return A[0][0] + A[1][1] + A[2][2]; }

float hit_sphere(vec3 center, float radius, vec3 rayOrig, vec3 rayDir) {
  radius = radius - 1e-6;
  vec3 oc = rayOrig - center;
  float a = dot(rayDir, rayDir);
  float b = 2.0 * dot(oc, rayDir);
  float c = dot(oc, oc) - radius * radius;
  float discriminant = b * b - 4 * a * c;
  if (discriminant < 0) {
    return -1.0;
  } else {
    float numerator = -b - sqrt(discriminant);
    return float(numerator > 0.0) * numerator / (2.0 * a) + float(numerator <= 0.0) * -1;
  }
}

float hit_ellipse(vec3 center, mat3 A, vec3 rayOrig, vec3 rayDir) {
  vec3 oc = rayOrig - center;
  float a = A[0][0];
  float b = A[1][1];
  float c = A[2][2];
  float d = A[0][1];
  float e = A[0][2];
  float f = A[1][2];

  vec3 abc = vec3(a, b, c);

  float quadTerm = dot(abc, rayDir * rayDir);
  quadTerm += (2 * d * rayDir.x * rayDir.y + 2 * e * rayDir.x * rayDir.z + 2 * f * rayDir.y * rayDir.z);

  float linearTerm = dot(abc, oc * rayDir);
  linearTerm += (d * (oc.x * rayDir.y + oc.y * rayDir.x) + e * (oc.x * rayDir.z + oc.z * rayDir.x) +
                 f * (oc.y * rayDir.z + oc.z * rayDir.y));
  linearTerm *= 2;

  float constantTerm = dot(abc, oc * oc);
  constantTerm += (2 * d * oc.x * oc.y + 2 * e * oc.x * oc.z + 2 * f * oc.y * oc.z - 1.0);

  float discriminant = linearTerm * linearTerm - 4 * quadTerm * constantTerm;
  if (discriminant < 0) {
    return -1.0;
  } else {
    float numerator = -linearTerm - sqrt(discriminant);
    return float(numerator > 0.0) * numerator / (2.0 * quadTerm) + float(numerator <= 0.0) * -1;
  }
}

mat3 extractSigma(vec4 covariance1, vec4 covariance2) {
  return mat3(covariance1.x, covariance2.x, covariance2.y, covariance2.x, covariance1.y, covariance2.z, covariance2.y,
              covariance2.z, covariance1.z);
}

float min3(vec3 v) { return min(min(v.x, v.y), v.z); }
float max3(vec3 v) { return max(max(v.x, v.y), v.z); }

mat3 currInnerSigma = mat3(1);
vec3 currInnerCenter;
void WNP(out float W, out vec3 N, out vec3 P, out float distToNext, vec3 x, uint pointer, vec3 rayDir, out int count) {

  W = 0;
  N = vec3(0);
  P = vec3(0);
  count = 0;

  float minDist = 999999999.9;

  for (int i = 0; i < pointer; i++) {
    Point p = points[idBuffer[i]];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = M * p.normal.xyz;

    float R = p.radius;
    mat3 sigma = mat3(1);

    if (anisotropic != 0) {
      sigma = extractSigma(p.covariance1, p.covariance2);
      sigma = M * sigma * Minv;
      sigma = inverse(sigma);
    } else {
      sigma = M * sigma * Minv;
      sigma = inverse(sigma);
    }

    float dist = 0.0;
    if (anisotropic != 0) {
      dist = hit_ellipse(pos, (1.0 / scale) * sigma, x, rayDir);
    } else {
      dist = hit_sphere(pos, R, x, rayDir);
    }

    if (dist != -1 && dist < minDist) {
      vec3 intersect = x + dist * rayDir;
      float mahalDist = sqrt(dot(x - intersect, currInnerSigma * (x - intersect)));
      if (mahalDist > scale) {
        minDist = min(minDist, dist);
        currInnerCenter = pos;
        currInnerSigma = sigma;
      }
    }

    float d = sqrt(dot(x - pos, sigma * (x - pos)));

    if (anisotropic != 0) {
      R = scale;
    }
    float w = clamp(pow(1 - d / R, 4) * (4 * d / R + 1), 0.0, 1.0);
    float V = 4.0 / 3.0 * PI * 2 * (p.covariance1.w) * (p.covariance2.w);

    if (anisotropic != 0) {
      w *= 1 / V;
    }

    // w = pow(w, 1.0/8.0);

    if (w == 0 || isnan(w) || isinf(w))
      continue;

    W += w;
    N += w * normal;
    P += w * pos;
    count += 1;
  }

  distToNext = float(minDist < 9999) * minDist + 1e-4;

  N /= W;
  P /= W;

  N = normalize(N);
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  uint pointer = imageLoad(pointerTexture, coords).r;

  vec3 fragViewPos = texture(viewposTexture, uv).xyz;

  if (pointer == 0) {
    fcolor = vec4(0);
    return;
  }

  // cache points in local storage
  float maxDist = 0;
  float minDist = 9999999.0;
  float maxRad = 0.0;
  float minRad = 9999999.0;

  vec3 ray = normalize(fragViewPos);
  vec3 rayOrig = vec3(0);
  vec3 prevHit;
  mat3 prevCov;

  for (int i = 0; i < pointer; i++) {
    uint id = imageLoad(indexTexture, ivec3(coords, i)).r;

    Point p = points[id];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = mat3(modelview) * p.normal.xyz;

    float R = p.radius;
    if (anisotropic != 0) {
      R = scale * p.covariance1.w;
    }

    float dist = 0.0;
    mat3 sigma = extractSigma(p.covariance1, p.covariance2);
    if (anisotropic != 0) {
      sigma = M * sigma * Minv;
      sigma = inverse(sigma);
      dist = hit_ellipse(pos, (1.0 / scale) * sigma, rayOrig, ray);
    } else {
      dist = hit_sphere(pos, R, rayOrig, ray);
    }

    maxDist = max(dist, maxDist);

    if (dist != -1 && dist < minDist) {
      minDist = dist;
      prevHit = pos;
      prevCov = sigma;
      currInnerCenter = pos;
      currInnerSigma = sigma;
    }

    maxRad = max(R, maxRad);
    minRad = min(R, minRad);

    idBuffer[i] = id;
  }

  float t = minDist;
  float F = 0;
  float oldF = 0;
  float w;
  float distToNext;

  vec3 x = prevHit;

  // for (int iter = 0; iter < 5; iter++) {
  //   if (anisotropic == 0) {
  //     break;
  //   }
  //   float minDist = 999999999.9;
  //   Point hit;
  //   x = prevHit;
  //   bool somethingFound = false;
  //   for (int i = 0; i < pointer; i++) {
  //     Point p = points[idBuffer[i]];
  //     vec3 pos = (modelview * p.position).xyz;
  //     vec3 normal = M * p.normal.xyz;

  //     float R = p.radius;
  //     mat3 sigma = mat3(1);

  //     if (anisotropic != 0) {
  //       sigma = extractSigma(p.covariance1, p.covariance2);
  //       sigma = M * sigma * Minv;
  //       sigma = inverse(sigma);
  //     }

  //     // hit normal plane
  //     float d = dot((pos - x), normal) / dot(ray, normal);
  //     if (d < 0)
  //       continue;
  //     vec3 intersect = x + d * ray;
  //     float mahalDist = sqrt(dot(pos - intersect, sigma * (pos - intersect)));
  //     if (mahalDist > 2)
  //       continue;

  //     if (degrees(acos(dot(normal, normalize(ray)))) > 70) {
  //       continue;
  //     }

  //     float dist = 0.0;
  //     if (anisotropic != 0) {
  //       dist = hit_ellipse(pos, (1.0 / scale) * sigma, x, ray);
  //     }

  //     if (dist != -1 && dist < minDist) {
  //       minDist = dist;
  //       hit = p;
  //       somethingFound = true;
  //     }
  //   }

  //   if (!somethingFound) {
  //     break;
  //   }

  //   vec3 prevPos = prevHit;
  //   mat3 sigmaPrev = prevCov;
  //   vec3 pos = (modelview * hit.position).xyz;

  //   float mahalDist = sqrt(dot(pos - prevPos, sigmaPrev * (pos - prevPos)));
  //   if (mahalDist < 1) {
  //     prevHit = pos;
  //   } else {
  //     break;
  //   }
  // }

  x = prevHit;
  t = length(x);

  for (int iter = 0; iter < MAX_ITER; iter++) {
    x = rayOrig + t * ray;

    vec3 n;
    vec3 a;

    int count = 0;
    WNP(w, n, a, distToNext, x, pointer, ray, count);

    if (w == 0 || count == 1) {
      if (distToNext > 0) {
        t += distToNext;
      } else {
        fcolor = vec4(0);
        return;
      }
    } else {
      F = dot(x - a, n);
      t += F;

      if (F < EARLY_STOP_DIST) {
        if (length(x - a) > EPS) {
          t -= F;
          if (distToNext > 0) {
            t += distToNext;
          } else {
            fcolor = vec4(0);
            return;
          }
        } else {
          break;
        }
      }
    }
  }

  x = rayOrig + t * ray;

  if (minDist == maxDist) {
    Point p = points[idBuffer[0]];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = mat3(modelview) * p.normal.xyz;

    float d = dot(pos, normal) / (dot(ray, normal));

    x = d * ray;
  }

  // if(secondPassHit){
  //   fcolor = vec4(1.0f, 0.0f, 0.0f, 0.0f);
  // }else{
  //   fcolor = vec4(0.0f, 1.0f, 0.0f, 0.0f);
  // }

  // return;

  if (showNormals != 0) {
    float w;
    vec3 n;
    vec3 a;
    int count;

    float distToNext;

    WNP(w, n, a, distToNext, x, pointer, ray, count);

    // n = normalize(cross(dFdx(x), dFdy(x)));
    fcolor = vec4(0.5 * (n + 1), 0.0f);
  } else {
    fcolor = vec4(-x.z);
  }
}