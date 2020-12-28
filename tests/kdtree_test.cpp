#include <queue>

#include <gtest/gtest.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <iostream>

#include "kdtree.h"

using namespace splatting;

class KdTreeTest : public ::testing::Test {
protected:
  std::vector<Point> points;

  void SetUp() override {
    float px[] = { 54.0f, 22.0f, 63.0f, 42.0f,  7.0f, 66.0f, 78.0f, 46.0f, 84.0f, 64.0f };
    float py[] = { 22.0f, 55.0f, 68.0f, 88.0f, 64.0f,  9.0f, 43.0f, 50.0f, 64.0f, 33.0f };
    float pz[] = { 59.0f, 75.0f, 52.0f, 73.0f, 85.0f, 91.0f,  2.0f, 13.0f, 24.0f,  0.0f };
    for(uint32_t i = 0; i < 10; i++) {
      Point p = {};
      p.position = { px[i], py[i], pz[i] };
      points.push_back(p);
    }
  }
};

TEST_F(KdTreeTest, ToStringTest) {
  KdTree tree1(points, (uint32_t)1);
  EXPECT_STREQ(tree1.toString().c_str(), "X(58.5), L(5):[(7,64,85),(22,55,75),(42,88,73),(46,50,13),(54,22,59)], L(5):[(63,68,52),(64,33,0),(66,9,91),(78,43,2),(84,64,24)]");
  KdTree tree2(points, (uint32_t)2);
  EXPECT_STREQ(tree2.toString().c_str(), "X(58.5), Y(55), L(2):[(54,22,59),(46,50,13)], L(3):[(22,55,75),(7,64,85),(42,88,73)], Y(43), L(2):[(66,9,91),(64,33,0)], L(3):[(78,43,2),(84,64,24),(63,68,52)]");
  KdTree tree3(points, (uint32_t)3);
  EXPECT_STREQ(tree3.toString().c_str(), "X(58.5), Y(55), Z(36), L(1):[(46,50,13)], L(1):[(54,22,59)], Z(75), L(1):[(42,88,73)], L(2):[(22,55,75),(7,64,85)], Y(43), Z(45.5), L(1):[(64,33,0)], L(1):[(66,9,91)], Z(24), L(1):[(78,43,2)], L(2):[(84,64,24),(63,68,52)]");
  KdTree tree0(points, (uint32_t)0);
  EXPECT_STREQ(tree3.toString().c_str(), "X(58.5), Y(55), Z(36), L(1):[(46,50,13)], L(1):[(54,22,59)], Z(75), L(1):[(42,88,73)], L(2):[(22,55,75),(7,64,85)], Y(43), Z(45.5), L(1):[(64,33,0)], L(1):[(66,9,91)], Z(24), L(1):[(78,43,2)], L(2):[(84,64,24),(63,68,52)]");
}

TEST_F(KdTreeTest, GetPointsTest) {
  KdTree tree1(points, (uint32_t)1);
  EXPECT_NE(tree1.getPoints(), nullptr);
  KdTree tree2(points, (uint32_t)2);
  EXPECT_NE(tree2.getPoints(), nullptr);
  KdTree tree3(points, (uint32_t)3);
  EXPECT_NE(tree3.getPoints(), nullptr);
  KdTree tree0(points, (uint32_t)0);
  EXPECT_NE(tree0.getPoints(), nullptr);
}

TEST_F(KdTreeTest, GetRootTest) {
  KdTree tree1(points, (uint32_t)1);
  EXPECT_NE(tree1.getRoot(), nullptr);
  KdTree tree2(points, (uint32_t)2);
  EXPECT_NE(tree2.getRoot(), nullptr);
  KdTree tree3(points, (uint32_t)3);
  EXPECT_NE(tree3.getRoot(), nullptr);
  KdTree tree0(points, (uint32_t)0);
  EXPECT_NE(tree0.getRoot(), nullptr);
}

TEST_F(KdTreeTest, GetNodesTest) {
  KdTree tree1(points, (uint32_t)1);
  EXPECT_EQ(tree1.getNodes().size(), 3);
  KdTree tree2(points, (uint32_t)2);
  EXPECT_EQ(tree2.getNodes().size(), 7);
  KdTree tree3(points, (uint32_t)3);
  EXPECT_EQ(tree3.getNodes().size(), 15);
  KdTree tree0(points, (uint32_t)0);
  EXPECT_EQ(tree0.getNodes().size(), 15);
}

TEST_F(KdTreeTest, Constructor1Test) {
  std::vector<Point> tmp;
  EXPECT_DEATH(KdTree(tmp, (uint64_t)8), "");
  for(uint32_t i = 0; i < 7; i++) {
    Point p = {};
    tmp.push_back(p);
  }
  EXPECT_DEATH(KdTree(tmp, (uint64_t)16), "");
  KdTree tree0(points, (uint64_t)8);
  EXPECT_LE(tree0.getNodes().size(), 8);
  EXPECT_STREQ(tree0.toString().c_str(), "X(58.5), Y(55), L(2):[(54,22,59),(46,50,13)], L(3):[(22,55,75),(7,64,85),(42,88,73)], Y(43), L(2):[(66,9,91),(64,33,0)], L(3):[(78,43,2),(84,64,24),(63,68,52)]");
}

TEST_F(KdTreeTest, Constructor2Test) {
  std::vector<Point> tmp;
  EXPECT_DEATH(KdTree(tmp, (uint32_t)3), "");
  for(uint32_t i = 0; i < 7; i++) {
    Point p = {};
    p.position = {0.0f, 0.0f, 0.0f};
    tmp.push_back(p);
  }
  EXPECT_DEATH(KdTree(tmp, (uint32_t)3), "");

  //TODO Testcases
  /*tmp.clear();
  for(uint32_t i = 0; i < 10; i++) {
    Point p = {};
    p.position = {0.0f, 0.0f, 0.0f};
    tmp.push_back(p);
  }
  KdTree tree0(tmp, (uint32_t)3);
  EXPECT_LE(tree0.getNodes().size(), 15);
  EXPECT_STREQ(tree0.toString().c_str(), "X(0), Y(0), Z(0), L(1):[(0,0,0)], L(1):[(0,0,0)], Z(0), L(1):[(0,0,0)], L(2):[(0,0,0),(0,0,0)], Y(0), Z(0), L(1):[(0,0,0)], L(1):[(0,0,0)], Z(0), L(1):[(0,0,0)], L(2):[(0,0,0),(0,0,0)]");*/

  KdTree tree0(points, (uint32_t)3);
  EXPECT_LE(tree0.getNodes().size(), 15);
  EXPECT_STREQ(tree0.toString().c_str(), "X(58.5), Y(55), Z(36), L(1):[(46,50,13)], L(1):[(54,22,59)], Z(75), L(1):[(42,88,73)], L(2):[(22,55,75),(7,64,85)], Y(43), Z(45.5), L(1):[(64,33,0)], L(1):[(66,9,91)], Z(24), L(1):[(78,43,2)], L(2):[(84,64,24),(63,68,52)]");
}