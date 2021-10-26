#pragma once
#include <glad/glad.h>

// camera parameters
inline constexpr int WIDTH = 640;
inline constexpr int HEIGHT = 480;
inline constexpr float FX = 528.0f;
inline constexpr float FY = 528.0f;
inline constexpr float CX = WIDTH / 2.0f;
inline constexpr float CY = HEIGHT / 2.0f;
inline constexpr float NEAR = 0.01f;
inline constexpr float FAR = 8.0f;

extern GLuint g_renderTarget;

extern bool g_anisotropic;
extern bool g_colorcodeCurvature;
extern bool g_showNormals;
extern bool g_mlsSecondPass;
extern bool g_edgeRemoval;
extern float g_edgeThreshold;

extern float g_mlsEpsilon;

extern float g_mlsScaleParam;

extern float g_visCurvatureMax;
extern float g_visCurvatureMin;

extern float g_histDz;
extern unsigned int g_histThreshold;