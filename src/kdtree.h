#pragma once

#include <vector>
#include <string>

#include "pointcloud.h"

namespace splatting {
/**
 * Represents a coordinate axis along which the k-d-tree splits the points. 
 */
enum Axis {
  X, Y, Z
};

/**
 * Represents a single node inside a k-d-tree. 
 * 
 * The instances of this struct are saved on the CUDA-device to be used while iterating the tree. 
 * Every node can either be an inner node or a leaf. This is distinguished by the leaf member. 
 * An inner node represents a split along an axis at a specific position. It also holds references to 
 * it's ancestor and left and right child. 
 * A leaf contains an array with pointers to the contained points and the number of points it contains. 
 */
struct KdTreeNode {
  bool leaf; /// Distinguishes between leafs and inner nodes. 

  //Members of inner nodes
  Axis axis; /// The axis along which the points were split. 
  float position; /// The position of the split at the given axis. 
  KdTreeNode* leftChild; /// A reference to the left child of this node. 
  KdTreeNode* rightChild; /// A reference to the right child of this node. 
  KdTreeNode* ancestor; /// A reference to the ancestor of this node, may be nullptr if the node is the root. 

  //Members of leafs 
  Point** points; /// Pointers to the points contained in this leaf. 
  uint32_t pointCount; /// The number of points contained in this leaf. 
};

/**
 * Implements a k-d-tree for use on a CUDA-device. 
 * 
 * This class creates a k-d-tree on constructor-call. The tree is saved on the CUDA-device 
 * to be used in other CUDA-based algorithms. 
 */
class KdTree {
private:
  KdTreeNode* m_root; /// A pointer into CUDA-device memory, pointing to the root node of the tree. 
  Point** m_buffer; /// A pointer into CUDA-device memory, pointing to a buffer which referenced in the leafs of the tree. 
  Point* m_points; /// A pointer into CUDA-device memory, pointing to the points partitioned by this tree. 
  std::vector<KdTreeNode*> m_nodes; /// An array of pointers into CUDA-device memory, pointing to all nodes of this tree. 

  /**
   * This method is recursively called to build the k-d-tree. 
   * 
   * A call to this method splits a given leaf into two new leafs, converting the old leaf into an inner node. 
   * The split occurs along the given axis up to a maximal depth. 
   * 
   * @param[in] current The leaf to split. 
   * @param[in] depth The current depth in the tree. 
   * @param[in] maxDepth The maximal depth of the tree. 
   * @param[in] axis The axis along which to split. 
   */
  void splatting::KdTree::buildTree(KdTreeNode* current, uint32_t depth, uint32_t maxDepth, Axis axis);

public:
  /**
   * Creates a new k-d-tree from the given points with the given depth. 
   * 
   * @param[in] points The points to partition. These points loaded into CUDA-device-memory. 
   * @param[in] depth The depth of the new tree. Set to zero or ignore to use the ld of points.size() as value. 
   */
  KdTree(std::vector<Point> points, uint32_t depth = 0);

  /**
   * Creates a new k-d-tree from the given points with the given depth. 
   * 
   * @param[in] points The points to partition. These points loaded into CUDA-device-memory. 
   * @param[in] maxNodeCount The maximum number of nodes in the tree.  
   * 
   * @overload 
   */
  KdTree(std::vector<Point> points, uint64_t maxNodeCount);

  /**
   * Returns a pointer pointing to the points partitioned by this tree. 
   * 
   * @return A pointer into CUDA-device memory. 
   */
  Point* getPoints();

  /**
   * Returns a pointer to the root of this tree. 
   * 
   * @return A pointer into CUDA-device memory. 
   */
  KdTreeNode* getRoot();

  /**
   * Returns an array with pointers to all nodes of this tree. 
   * 
   * @return A pointer to an array with pointers into CUDA-device memory. 
   */
  std::vector<KdTreeNode*> getNodes();

  /**
   * Converts this tree into a string representation, used for testing. 
   * 
   * @return The tree in the format {Axis}({Position}) or L({childCount}):[{points}]. 
   */
  std::string toString();

  /**
   * The destructor of this class. Used to free the memory on the CUDA-device. 
   * 
   * Frees the nodes, points and point-pointers in the buffer. 
   */
  ~KdTree();
};

} //namespace splatting