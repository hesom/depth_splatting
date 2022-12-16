import numpy as np
import matplotlib.pyplot as plt
import imageio
import os

if __name__ == '__main__':
    icl_nuim_dir = "/home/sommerhoff/projects/datasets/ICL-NUIM/livingroom1"

    clean_path = os.path.join(icl_nuim_dir, "depth/00275.png") 
    clean_color_path = os.path.join(icl_nuim_dir, "color/00275.jpg")

    result_dir = "/home/sommerhoff/projects/point_cloud_rendering/depth_splatting/results/livingroom1_275"
    basic_path = os.path.join(result_dir, "Basic.depth.png")
    ewa_path = os.path.join(result_dir, "EWA.depth.png")
    anisotropic_path = os.path.join(result_dir, "Hash.depth.png")

    basic_color_path = os.path.join(result_dir, "Basic.color.png")
    ewa_color_path = os.path.join(result_dir, "EWA.color.png")
    anisotropic_color_path = os.path.join(result_dir, "Hash.color.png")

    clean = imageio.imread(clean_path).astype(np.float32) / 1000.
    basic = imageio.imread(basic_path).astype(np.float32) / 1000.
    ewa = imageio.imread(ewa_path).astype(np.float32) / 1000.
    anisotropic = imageio.imread(anisotropic_path).astype(np.float32) / 1000.

    clean_color = imageio.imread(clean_color_path).astype(np.float32) / 255.
    ewa_color = imageio.imread(ewa_color_path).astype(np.float32) / 255.
    anisotropic_color = imageio.imread(anisotropic_color_path).astype(np.float32) / 255.

    basic_diff = abs(clean - basic)
    ewa_diff = abs(clean - ewa)
    anisotropic_diff = abs(clean - anisotropic)
    
    ewa_color_diff = abs(clean_color - ewa_color).sum(axis=2)
    anisotropic_color_diff = abs(clean_color - anisotropic_color).sum(axis=2)

    basic_diff[basic == 0] = 0
    ewa_diff[ewa == 0] = 0
    anisotropic_diff[anisotropic == 0] = 0

    basic_minmax = np.min(basic_diff), np.max(basic_diff)
    ewa_minmax = np.min(ewa_diff), np.max(ewa_diff)
    anisotropic_minmax = np.min(anisotropic_diff), np.max(anisotropic_diff)

    global_min = np.min([ewa_minmax[0], anisotropic_minmax[0]])
    global_max = np.max([ewa_minmax[1], anisotropic_minmax[1]])

    print("Basic: min: {}, max: {}, mean: {}".format(basic_minmax[0], basic_minmax[1], np.mean(basic_diff)))
    print("EWA: min: {}, max: {}, mean: {}".format(ewa_minmax[0], ewa_minmax[1], np.mean(ewa_diff)))
    print("Anisotropic: min: {}, max: {}, mean: {}".format(anisotropic_minmax[0], anisotropic_minmax[1], np.mean(anisotropic_diff)))

    print("Basic: variance: {}".format(np.var(basic_diff)))
    print("EWA: variance: {}".format(np.var(ewa_diff)))
    print("Anisotropic: variance: {}".format(np.var(anisotropic_diff)))

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(basic_diff, vmin=global_min, vmax=global_max)
    axs[1].imshow(ewa_diff, vmin=global_min, vmax=global_max)
    axs[2].imshow(anisotropic_diff, vmin=global_min, vmax=global_max)
    plt.show()

    print("EWA Color Mean: {}".format(np.mean(ewa_color_diff)))
    print("Anisotropic Color Mean: {}".format(np.mean(anisotropic_color_diff)))

    fig,axs = plt.subplots(1, 2, figsize=(15, 5))
    axs[0].imshow(ewa_color_diff, vmin=0, vmax=1)
    axs[1].imshow(anisotropic_color_diff, vmin=0, vmax=1)
    plt.show()