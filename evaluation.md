# TODO

## Missing software features
- Implement correct camera model for real world data
- Automatically take snapshots from externally defined camera paths for each algorithm
- make comparisons easier (e.g. save unfiltered normal / depth / vertex maps to compare different bilateral filtering parameters)
- Implement "Feature Preserving Point Set Surfaces
based on Non-Linear Kernel Regression" (both isotropic and anisotropic)
- Phong shading
- Compute gradient of implicit function instead of averaged normal
- Switch between R="smallest noise sigma" and R="largest noise sigma" for isotropic MLS
- Curvature

## Evaluation on real world data
- Reconstruct point cloud with ElasticFusion with GT path and export partial point clouds
- Estimate pico flexx noise model
- flying pixels

## Nice-to-have
- Occlusion culling
- Fusion
- Vulkan Raytracing of ellipsoids (no more index map required => less memory, more speed)