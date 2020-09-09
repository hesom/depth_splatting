#include "simulation.h"

#include <iostream>

namespace splatting {
std::vector<Point> getPointsFromDirection(const std::unique_ptr<IRenderable> &obj, glm::mat4 &modelview) {

  // build realistic projection matrix based on camera parameters
  const int WIDTH = 640;
  const int HEIGHT = 480;

  const float FX = 528.0f;
  const float FY = 528.0f;
  const float CX = 320.0f;
  const float CY = 240.0f;

  const float NEAR = 0.01f;
  const float FAR = 30.0f;

  float depthImg[WIDTH][HEIGHT];

  glm::mat4 m(0.0f);
  m[0][0] = 2.0f * FX / WIDTH;
  m[0][1] = 0.0f;
  m[0][2] = 0.0f;
  m[0][3] = 0.0f;

  m[1][0] = 0.0f;
  m[1][1] = -2.0f * FY / HEIGHT;
  m[1][2] = 0.0f;
  m[1][3] = 0.0f;

  m[2][0] = 1.0f - 2.0f * CX / WIDTH;
  m[2][1] = 2.0f * CY / HEIGHT - 1.0f;
  m[2][2] = (FAR + NEAR) / (NEAR - FAR);
  m[2][3] = -1.0f;

  m[3][0] = 0.0f;
  m[3][1] = 0.0f;
  m[3][2] = 2.0f * FAR * NEAR / (NEAR - FAR);
  m[3][3] = 0.0f;

  auto projection = m;

  obj->render(modelview, projection);

  // extract depth map
  std::vector<float> depth_values;
  depth_values.resize(WIDTH*HEIGHT);
  glReadPixels(0, 0, WIDTH, HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT, depthImg);

  // linearize depth
  for(int i = 0; i < WIDTH; i++){
    for(int j = 0; j < HEIGHT; j++){
      float d = depthImg[i][j];
      if(d > 0.0f && d < 1.0f){
        d = (2.0f*d) - 1.0f;
        d = (2.0f * NEAR * FAR) / (FAR + NEAR - (d*(FAR - NEAR)));
      }else{
        d = 0.0f;
      }
      depthImg[i][j] = d;
    }
  }
  std::vector<Point> points;

  // backprojection
  
}
} // namespace splatting
