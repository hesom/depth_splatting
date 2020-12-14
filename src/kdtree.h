#pragma once

#include <vector>

#include "pointcloud.h"

namespace splatting {

enum KdTreeAxis {
  X, Y, Z
};

struct KdTreeNode {
  //Differentiate between leaf with points and inner nodes with separating planes
  bool leaf; 

  //Members of inner nodes
  KdTreeAxis axis;
  float position;
  KdTreeNode* leftChild;
  KdTreeNode* rightChild;
  KdTreeNode* ancestor;

  //Members of leafs
  Point** points;
  uint32_t pointCount;
};

class KdTree {
private:
  KdTreeNode* m_root;
  Point** m_buffer;
  Point* m_points;
  KdTreeNode** m_nodes;
  uint32_t m_nodeCount;

public:
  KdTree(std::vector<Point> points, uint32_t depth);
  void splatting::KdTree::buildTree(KdTreeNode* current, uint32_t depth, uint32_t maxDepth, KdTreeAxis axis);
  Point* getPoints();
  KdTreeNode* getRoot();
  ~KdTree();
};
} // namespace splatting