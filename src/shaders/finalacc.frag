#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

uniform layout(location = 0) sampler2D positionTexture;

uniform int viewportWidth;
uniform int viewportHeight;

uniform int iterationVis;

struct Point {
  vec4 position;
  vec4 normal;
  vec4 covariance1;
  vec4 covariance2;
  vec4 color;
  float confidence;
  float radius;
};

layout(std430, binding = 0) buffer shader_data { Point points[]; };

out vec4 fcolor;

// constants for globalized newton method
const float alpha1 = 1e-4;
const float alpha2 = 0.9;
const int p = 4;
const float beta = 0.9;
const float gamma = 1e-4;

void Hessian_and_grad(out mat3 H, out vec3 G, vec3 p, mat3 Sigma, float theta, float phi, float d) {

  float sinTheta = sin(theta);
  float sinPhi = sin(phi);
  float cosTheta = cos(theta);
  float cosPhi = cos(phi);

  vec3 n = vec3(sinTheta * cosPhi, sinPhi * sinTheta, cosTheta);
  float nTp = dot(n, p);
  float nTp2n = -2 * nTp;
  vec3 nSigma = Sigma * n;
  float nTSigman = dot(n, nSigma);
  float nSigma1_2n = -2 * nSigma.x;
  float nSigma2_2n = -2 * nSigma.y;
  float nSigma3_2n = -2 * nSigma.z;
  float nsigma1_4n = -4 * nSigma.x;
  float nsigma2_4n = -4 * nSigma.y;
  float nsigma3_4n = -4 * nSigma.z;
  float p_x = p.x;
  float p_y = p.y;
  float p_z = p.z;
  float n_x = n.x;
  float n_y = n.y;
  float n_z = n.z;
  float s_11 = Sigma[0][0];
  float s_12 = Sigma[0][1];
  float s_13 = Sigma[0][2];
  float s_22 = Sigma[1][1];
  float s_23 = Sigma[1][2];
  float s_33 = Sigma[2][2];

  H[0][0] = nTp2n * (-d + nTp) / nTSigman +
            (cosPhi * n_z * p_x + n_z * p_y * sinPhi - p_z * sinTheta) *
                (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) / nTSigman +
            pow(-d + nTp, 2) *
                (2 * cosPhi * n_z * (-cosPhi * n_z * s_11 - n_z * s_12 * sinPhi + s_13 * sinTheta) -
                 n_x * (-n_x * s_11 - n_y * s_12 - n_z * s_13) + n_x * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_y * (-n_x * s_12 - n_y * s_22 - n_z * s_23) + n_y * (n_x * s_12 + n_y * s_22 + n_z * s_23) +
                 2 * n_z * sinPhi * (-cosPhi * n_z * s_12 - n_z * s_22 * sinPhi + s_23 * sinTheta) +
                 2 * n_z * (n_x * s_13 + n_y * s_23 + n_z * s_33) -
                 sinTheta * (-cosPhi * n_z * s_13 - n_z * s_23 * sinPhi + s_33 * sinTheta) +
                 sinTheta * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta)) /
                pow(nTSigman, 2) +
            2 * (-d + nTp) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) *
                (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
                pow(nTSigman, 2) +
            pow(-d + nTp, 2) *
                (-2 * cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 2 * n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 2 * n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 2 * n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 2 * n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 2 * sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) *
                (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
                pow(nTSigman, 3);
  H[0][1] =
      (-d + nTp) * (2 * cosPhi * n_z * p_y - 2 * n_z * p_x * sinPhi) / nTSigman +
      (n_x * p_y - n_y * p_x) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) / nTSigman +
      pow(-d + nTp, 2) *
          (cosPhi * n_z * (-n_x * s_12 + n_y * s_11) + cosPhi * n_z * (-n_x * s_12 - n_y * s_22 - n_z * s_23) +
           n_x * (-cosPhi * n_z * s_12 + n_z * s_11 * sinPhi) +
           n_x * (-cosPhi * n_z * s_12 - n_z * s_22 * sinPhi + s_23 * sinTheta) +
           n_y * (-cosPhi * n_z * s_22 + n_z * s_12 * sinPhi) -
           n_y * (-cosPhi * n_z * s_11 - n_z * s_12 * sinPhi + s_13 * sinTheta) +
           n_z * sinPhi * (-n_x * s_22 + n_y * s_12) - n_z * sinPhi * (-n_x * s_11 - n_y * s_12 - n_z * s_13) +
           n_z * (-cosPhi * n_z * s_23 + n_z * s_13 * sinPhi) + sinTheta * (n_x * s_23 - n_y * s_13)) /
          pow(nTSigman, 2) +
      (-d + nTp) * (2 * n_x * p_y - 2 * n_y * p_x) *
          (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
           n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
           n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
           sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
          pow(nTSigman, 2) +
      (-d + nTp) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) *
          (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           n_z * (n_x * s_23 - n_y * s_13)) /
          pow(nTSigman, 2) +
      pow(-d + nTp, 2) *
          (-2 * n_x * (n_x * s_12 - n_y * s_11) - 2 * n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           2 * n_y * (n_x * s_22 - n_y * s_12) + 2 * n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           2 * n_z * (n_x * s_23 - n_y * s_13)) *
          (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
           n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
           n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
           sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
          pow(nTSigman, 3);
  H[0][2] = (-2 * cosPhi * n_z * p_x - 2 * n_z * p_y * sinPhi + 2 * p_z * sinTheta) / nTSigman +
            (2 * d + nTp2n) *
                (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
                pow(nTSigman, 2);
  H[1][0] = H[0][1];
  H[1][1] = (-d + nTp) * (-2 * n_x * p_x - 2 * n_y * p_y) / nTSigman +
            (n_x * p_y - n_y * p_x) * (2 * n_x * p_y - 2 * n_y * p_x) / nTSigman +
            pow(-d + nTp, 2) *
                (n_x * (n_x * s_11 + n_y * s_12) + 2 * n_x * (-n_x * s_22 + n_y * s_12) +
                 n_x * (n_x * s_11 + n_y * s_12 + n_z * s_13) - n_y * (-n_x * s_12 + n_y * s_11) +
                 n_y * (n_x * s_12 - n_y * s_11) + n_y * (n_x * s_12 + n_y * s_22) -
                 n_y * (-n_x * s_12 - n_y * s_22 - n_z * s_23) + n_z * (n_x * s_13 + n_y * s_23)) /
                pow(nTSigman, 2) +
            2 * (-d + nTp) * (2 * n_x * p_y - 2 * n_y * p_x) *
                (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_z * (n_x * s_23 - n_y * s_13)) /
                pow(nTSigman, 2) +
            pow(-d + nTp, 2) *
                (-2 * n_x * (n_x * s_12 - n_y * s_11) - 2 * n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 2 * n_y * (n_x * s_22 - n_y * s_12) + 2 * n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 2 * n_z * (n_x * s_23 - n_y * s_13)) *
                (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_z * (n_x * s_23 - n_y * s_13)) /
                pow(nTSigman, 3);
  H[1][2] = (-2 * n_x * p_y + 2 * n_y * p_x) / nTSigman +
            (2 * d + nTp2n) *
                (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_z * (n_x * s_23 - n_y * s_13)) /
                pow(nTSigman, 2);
  H[2][0] = H[0][2];
  H[2][1] = H[1][2];
  H[2][2] = 2 / nTSigman;

  G.x = (-d + nTp) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) / nTSigman +
        pow(-d + nTp, 2) *
            (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
             n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
             n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
             n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
             n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
             sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
            pow(nTSigman, 2);
  G.y = (-d + nTp) * (2 * n_x * p_y - 2 * n_y * p_x) / nTSigman +
        pow(-d + nTp, 2) *
            (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
             n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
             n_z * (n_x * s_23 - n_y * s_13)) /
            pow(nTSigman, 2);
  G.z = (2 * d + nTp2n) / nTSigman;

  // H[0][0] =
  //     (-2 * p_x * sin(theta) * cos(phi) - 2 * p_y * sin(phi) * sin(theta) - 2 * p_z * cos(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (p_x * cos(phi) * cos(theta) + p_y * sin(phi) * cos(theta) - p_z * sin(theta)) *
  //         (2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     2 * (2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         (-(-s_11 * sin(theta) * cos(phi) - s_12 * sin(phi) * sin(theta) - s_13 * cos(theta)) * sin(theta) *
  //         cos(phi) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //          + 2 * (-s_11 * cos(phi) * cos(theta) - s_12 * sin(phi) * cos(theta) + s_13 * sin(theta)) * cos(phi) *
  //              cos(theta) -
  //          (-s_12 * sin(theta) * cos(phi) - s_22 * sin(phi) * sin(theta) - s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          sin(theta) + 2 * (-s_12 * cos(phi) * cos(theta) - s_22 * sin(phi) * cos(theta) + s_23 * sin(theta)) *
  //          sin(phi) *
  //              cos(theta) +
  //          2 * (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta) -
  //          (-s_13 * cos(phi) * cos(theta) - s_23 * sin(phi) * cos(theta) + s_33 * sin(theta)) * sin(theta) +
  //          (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) * sin(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         (-2 * (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) *
  //              cos(theta) -
  //          2 * (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) *
  //              cos(phi) -
  //          2 * (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //              cos(theta) -
  //          2 * (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi) *
  //              sin(theta) +
  //          2 * (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * sin(theta) -
  //          2 * (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) * cos(theta)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             3);
  // H[0][1] =
  //     (-2 * p_x * sin(phi) * sin(theta) + 2 * p_y * sin(theta) * cos(phi)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     (-p_x * sin(phi) * sin(theta) + p_y * sin(theta) * cos(phi)) *
  //         (2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (-2 * p_x * sin(phi) * cos(theta) + 2 * p_y * cos(phi) * cos(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) *
  //         (-(-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) * sin(theta)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         ((s_11 * sin(phi) * sin(theta) - s_12 * sin(theta) * cos(phi)) * cos(phi) * cos(theta) +
  //          (s_11 * sin(phi) * cos(theta) - s_12 * cos(phi) * cos(theta)) * sin(theta) * cos(phi) +
  //          (s_12 * sin(phi) * sin(theta) - s_22 * sin(theta) * cos(phi)) * sin(phi) * cos(theta) +
  //          (s_12 * sin(phi) * cos(theta) - s_22 * cos(phi) * cos(theta)) * sin(phi) * sin(theta) +
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * sin(theta) +
  //          (s_13 * sin(phi) * cos(theta) - s_23 * cos(phi) * cos(theta)) * cos(theta) -
  //          (-s_11 * sin(theta) * cos(phi) - s_12 * sin(phi) * sin(theta) - s_13 * cos(theta)) * sin(phi) * cos(theta)
  //          -
  //          (-s_11 * cos(phi) * cos(theta) - s_12 * sin(phi) * cos(theta) + s_13 * sin(theta)) * sin(phi) * sin(theta)
  //          +
  //          (-s_12 * sin(theta) * cos(phi) - s_22 * sin(phi) * sin(theta) - s_23 * cos(theta)) * cos(phi) * cos(theta)
  //          +
  //          (-s_12 * cos(phi) * cos(theta) - s_22 * sin(phi) * cos(theta) + s_23 * sin(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         (-2 * (-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          2 * (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          2 * (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          2 * (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) *
  //              sin(theta) -
  //          2 * (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //              cos(phi)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             3);
  // H[0][2] =
  //     -(2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (2 * d - 2 * p_x * sin(theta) * cos(phi) - 2 * p_y * sin(phi) * sin(theta) - 2 * p_z * cos(theta)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2);
  // H[1][0] =
  //     (-2 * p_x * sin(phi) * sin(theta) + 2 * p_y * sin(theta) * cos(phi)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     (-p_x * sin(phi) * sin(theta) + p_y * sin(theta) * cos(phi)) *
  //         (2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (-2 * p_x * sin(phi) * cos(theta) + 2 * p_y * cos(phi) * cos(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) *
  //         (-(-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) * sin(theta)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         ((s_11 * sin(phi) * sin(theta) - s_12 * sin(theta) * cos(phi)) * cos(phi) * cos(theta) +
  //          (s_11 * sin(phi) * cos(theta) - s_12 * cos(phi) * cos(theta)) * sin(theta) * cos(phi) +
  //          (s_12 * sin(phi) * sin(theta) - s_22 * sin(theta) * cos(phi)) * sin(phi) * cos(theta) +
  //          (s_12 * sin(phi) * cos(theta) - s_22 * cos(phi) * cos(theta)) * sin(phi) * sin(theta) +
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * sin(theta) +
  //          (s_13 * sin(phi) * cos(theta) - s_23 * cos(phi) * cos(theta)) * cos(theta) -
  //          (-s_11 * sin(theta) * cos(phi) - s_12 * sin(phi) * sin(theta) - s_13 * cos(theta)) * sin(phi) * cos(theta)
  //          -
  //          (-s_11 * cos(phi) * cos(theta) - s_12 * sin(phi) * cos(theta) + s_13 * sin(theta)) * sin(phi) * sin(theta)
  //          +
  //          (-s_12 * sin(theta) * cos(phi) - s_22 * sin(phi) * sin(theta) - s_23 * cos(theta)) * cos(phi) * cos(theta)
  //          +
  //          (-s_12 * cos(phi) * cos(theta) - s_22 * sin(phi) * cos(theta) + s_23 * sin(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         (-2 * (-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          2 * (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          2 * (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          2 * (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) *
  //              sin(theta) -
  //          2 * (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //              cos(phi)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             3);
  // H[1][1] =
  //     (-2 * p_x * sin(phi) * sin(theta) + 2 * p_y * sin(theta) * cos(phi)) *
  //         (-p_x * sin(phi) * sin(theta) + p_y * sin(theta) * cos(phi)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     2 * (-2 * p_x * sin(phi) * sin(theta) + 2 * p_y * sin(theta) * cos(phi)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) *
  //         (-(-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) * sin(theta)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     (-2 * p_x * sin(theta) * cos(phi) - 2 * p_y * sin(phi) * sin(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         ((-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (s_11 * sin(phi) * sin(theta) - s_12 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta)) * sin(theta) * cos(phi) +
  //          2 * (s_12 * sin(phi) * sin(theta) - s_22 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta)) * sin(phi) * sin(theta) +
  //          (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //          -
  //          (-s_12 * sin(theta) * cos(phi) - s_22 * sin(phi) * sin(theta) - s_23 * cos(theta)) * sin(phi) *
  //          sin(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         (-2 * (-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          2 * (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          2 * (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          2 * (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) *
  //              sin(theta) -
  //          2 * (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //              cos(phi)) *
  //         (-(-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) * sin(theta)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             3);
  // H[1][2] =
  //     -(-2 * p_x * sin(phi) * sin(theta) + 2 * p_y * sin(theta) * cos(phi)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (2 * d - 2 * p_x * sin(theta) * cos(phi) - 2 * p_y * sin(phi) * sin(theta) - 2 * p_z * cos(theta)) *
  //         (-(-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) * sin(theta)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2);
  // H[2][0] =
  //     -(2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (2 * d - 2 * p_x * sin(theta) * cos(phi) - 2 * p_y * sin(phi) * sin(theta) - 2 * p_z * cos(theta)) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2);
  // H[2][1] =
  //     -(-2 * p_x * sin(phi) * sin(theta) + 2 * p_y * sin(theta) * cos(phi)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     (2 * d - 2 * p_x * sin(theta) * cos(phi) - 2 * p_y * sin(phi) * sin(theta) - 2 * p_z * cos(theta)) *
  //         (-(-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) * sin(theta)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2);
  // H[2][2] =
  //     2 / ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //     +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta));

  // G[0] =
  //     (2 * p_x * cos(phi) * cos(theta) + 2 * p_y * sin(phi) * cos(theta) - 2 * p_z * sin(theta)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         (-(s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * cos(phi) * cos(theta)
  //         -
  //          (s_11 * cos(phi) * cos(theta) + s_12 * sin(phi) * cos(theta) - s_13 * sin(theta)) * sin(theta) * cos(phi)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //          cos(theta) - (s_12 * cos(phi) * cos(theta) + s_22 * sin(phi) * cos(theta) - s_23 * sin(theta)) * sin(phi)
  //          * sin(theta) + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) *
  //          sin(theta) - (s_13 * cos(phi) * cos(theta) + s_23 * sin(phi) * cos(theta) - s_33 * sin(theta)) *
  //          cos(theta)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2);
  // G[1] =
  //     (-2 * p_x * sin(phi) * sin(theta) + 2 * p_y * sin(theta) * cos(phi)) *
  //         (-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta)) /
  //         ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi)
  //         +
  //          (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta)
  //          + (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta)) +
  //     pow(-d + p_x * sin(theta) * cos(phi) + p_y * sin(phi) * sin(theta) + p_z * cos(theta), 2) *
  //         (-(-s_11 * sin(phi) * sin(theta) + s_12 * sin(theta) * cos(phi)) * sin(theta) * cos(phi) -
  //          (-s_12 * sin(phi) * sin(theta) + s_22 * sin(theta) * cos(phi)) * sin(phi) * sin(theta) -
  //          (-s_13 * sin(phi) * sin(theta) + s_23 * sin(theta) * cos(phi)) * cos(theta) +
  //          (s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(phi) * sin(theta)
  //          - (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(theta) *
  //          cos(phi)) /
  //         pow((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) *
  //                     cos(phi) +
  //                 (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) *
  //                     sin(theta) +
  //                 (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta),
  //             2);
  // G[2] = (2 * d - 2 * p_x * sin(theta) * cos(phi) - 2 * p_y * sin(phi) * sin(theta) - 2 * p_z * cos(theta)) /
  //        ((s_11 * sin(theta) * cos(phi) + s_12 * sin(phi) * sin(theta) + s_13 * cos(theta)) * sin(theta) * cos(phi) +
  //         (s_12 * sin(theta) * cos(phi) + s_22 * sin(phi) * sin(theta) + s_23 * cos(theta)) * sin(phi) * sin(theta) +
  //         (s_13 * sin(theta) * cos(phi) + s_23 * sin(phi) * sin(theta) + s_33 * cos(theta)) * cos(theta));
}

vec3 globalizedNewtonDirection(mat3 H, vec3 G) {
  vec3 z = inverse(H) * G;

  float criterion = dot(G, z);

  if (criterion >= min(alpha1, alpha2 * pow(length(z), p)) * dot(z, z)) {
    return z;
  } else {
    return G;
  }
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  uint pointer = imageLoad(pointerTexture, coords).r;

  vec4 acc = vec4(0);
  vec4 color;

  vec3 avgNormal;
  vec3 center;

  for (int i = 0; i < pointer; i++) {
    uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
    Point p = points[id];
    color += p.color;
    center += p.position.xyz;
    avgNormal += p.normal.xyz;
  }

  avgNormal /= pointer;
  avgNormal = normalize(avgNormal);
  center /= pointer;

  vec3 normal = avgNormal;

  float d = 0;
  float theta = acos(normal.z);
  float phi = atan(normal.y, normal.z);

  theta = 0;
  phi = 0;

  mat3 firstH;
  vec3 firstG;

  for (int iteration = 0; iteration < 20; iteration++) {
    float loss = 0;
    mat3 H = mat3(0);
    vec3 G = vec3(0);
    vec3 n = vec3(cos(phi) * sin(theta), sin(phi) * sin(theta), cos(theta));
    // for (int i = 0; i < pointer; i++) {
    //   uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
    //   Point p = points[id];
    //   mat3 Sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y, p.covariance2.x, p.covariance1.y,
    //                     p.covariance2.z, p.covariance2.y, p.covariance2.z, p.covariance1.z);

    //   mat3 localH = mat3(0);
    //   vec3 localG = vec3(0);

    //   Hessian_and_grad(localH, localG, p.position.xyz, Sigma, theta, phi, d);
    //   H += localH;
    //   G -= localG;

    //   loss += pow(dot(n, p.position.xyz) - d, 2) / (dot(n, Sigma * n));
    // }

    // test points
    vec3 p1 = vec3(0.1, 0, 0);
    vec3 p2 = vec3(1, 1, 0);
    vec3 p3 = vec3(-0.1, 0, 1);
    vec3 p4 = vec3(1, 1, 1);
    mat3 Sigma = mat3(1);
    {
      mat3 localH = mat3(0);
      vec3 localG = vec3(0);

      Hessian_and_grad(localH, localG, p1, Sigma, theta, phi, d);
      H += localH;
      G -= localG;
      loss += pow(dot(n, p1) - d, 2) / (dot(n, Sigma * n));
    }
    {
      mat3 localH = mat3(0);
      vec3 localG = vec3(0);

      Hessian_and_grad(localH, localG, p2, Sigma, theta, phi, d);
      H += localH;
      G -= localG;
      loss += pow(dot(n, p2) - d, 2) / (dot(n, Sigma * n));
    }
    {
      mat3 localH = mat3(0);
      vec3 localG = vec3(0);

      Hessian_and_grad(localH, localG, p3, Sigma, theta, phi, d);
      H += localH;
      G -= localG;
      loss += pow(dot(n, p3) - d, 2) / (dot(n, Sigma * n));
    }
    {
      mat3 localH = mat3(0);
      vec3 localG = vec3(0);

      Hessian_and_grad(localH, localG, p4, Sigma, theta, phi, d);
      H += localH;
      G -= localG;
      loss += pow(dot(n, p4) - d, 2) / (dot(n, Sigma * n));
    }

    if (iteration == 0) {
      firstH = H;
      firstG = vec3(loss);
    }

    // solve newton iteration with hessian
    mat3 Hinv = inverse(H);

    vec3 z = globalizedNewtonDirection(H, G);

    // backtracking line search
    float tau = 1;
    while (true) {
      float L = 0;
      float theta2 = theta + tau * z.x;
      float phi2 = phi + tau * z.y;
      float d2 = d + tau * z.z;
      vec3 n = vec3(cos(phi2) * sin(theta2), sin(phi2) * sin(theta2), cos(theta2));
      // for (int i = 0; i < pointer; i++) {
      //   uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
      //   Point p = points[id];
      //   mat3 Sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y, p.covariance2.x, p.covariance1.y,
      //                     p.covariance2.z, p.covariance2.y, p.covariance2.z, p.covariance1.z);
      //   L += pow(dot(n, p.position.xyz) - d2, 2) / (dot(n, Sigma * n));
      // }

      L += pow(dot(n, p1) - d, 2) / (dot(n, Sigma * n));
      L += pow(dot(n, p2) - d, 2) / (dot(n, Sigma * n));
      L += pow(dot(n, p3) - d, 2) / (dot(n, Sigma * n));
      L += pow(dot(n, p4) - d, 2) / (dot(n, Sigma * n));

      if (L <= (loss + gamma * tau * dot(G, z))) {
        break;
      } else {
        tau = tau * beta;
      }
    }

    if (iteration == 3) {
      firstG = vec3(theta);
    }

    theta += tau * z.x;
    phi += tau * z.y;
    d += tau * z.z;
  }

  // compute view ray ~ plane intersection

  color /= pointer;

  normal = vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
  // normal = int(pointer < 4) * avgNormal + int(pointer >= 4) * normal;

  fcolor = vec4(normal, 1);
  fcolor = vec4(firstG, 1);
}