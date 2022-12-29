#pragma once
#include <glad/glad.h>
#include <glm/glm.hpp>

// camera parameters
extern int WIDTH;
extern int HEIGHT;
extern float FX;
extern float FY;
extern float CX;
extern float CY;
extern float NEAR;
extern float FAR;
extern float DOWNSAMPLE_FACTOR;

constexpr float DEPTH_MIN = 0.0f;
constexpr float DEPTH_MAX = 12.0f;

constexpr glm::vec3 lightPos = glm::vec3(5.0f, 5.0f, -5.0f);

extern GLuint g_renderTarget;

extern bool g_anisotropic;
extern bool g_colorcodeCurvature;
extern bool g_showNormals;
extern bool g_mlsSecondPass;
extern bool g_edgeRemoval;
extern float g_edgeThreshold;
extern bool g_drawFarthest;

extern float g_mlsEpsilon;

extern float g_mlsScaleParam;

extern float g_visCurvatureMax;
extern float g_visCurvatureMin;

extern float g_histDz;
extern float g_histThreshold;
extern bool g_useProbability;

extern bool g_overlappingBins;
extern bool g_useZmin;

extern bool g_glPoints;