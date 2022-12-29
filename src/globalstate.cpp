#include "globalstate.h"

GLuint g_renderTarget = 0;

bool g_anisotropic = true;
bool g_colorcodeCurvature = false;
bool g_showNormals = false;
bool g_mlsSecondPass = false;
bool g_edgeRemoval = false;
bool g_drawFarthest = true;
float g_edgeThreshold = 0.05f;

float g_mlsScaleParam = 5.0f;

float g_visCurvatureMax = 0.5f;
float g_visCurvatureMin = 0.0f;

float g_mlsEpsilon = 1e-3;

float g_histDz = 0.01f;
float g_histThreshold = 0.2f;
bool g_useProbability = 1;

bool g_overlappingBins = false;
bool g_useZmin = true;

bool g_glPoints = false;