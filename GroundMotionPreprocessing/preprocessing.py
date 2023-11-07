import os
import numpy as np
import shutil
from copy import deepcopy
from tqdm import tqdm
import matplotlib.pyplot as plt
from os.path import join


def arias_intensity(ground_motion):
    gm = deepcopy(ground_motion)
    intensity = np.zeros_like(gm)

    # normalize gm (avoid very big intensity)
    gm = gm / np.max(np.abs(gm))

    # calculate intensity
    intensity[0] = gm[0] ** 2
    for i in range(1, len(gm)):
        intensity[i] = intensity[i-1] + gm[i] ** 2

    # normalize intensity to percentage
    intensity = intensity / np.max(intensity) * 100

    # get 5% and 95% timestep index
    threshold = 0.005
    index_5_percent = np.argmin(np.abs(intensity - threshold))
    index_95_precent = np.argmin(np.abs(intensity - (100 - threshold)))

    return intensity, index_5_percent, index_95_precent
    





# ground motion number for visualizing and copy the folder for cropping
name = "World"
gm_original_folder = f"E:/TimeHistoryAnalysis/Data/GroundMotions_{name}"
gm_processed_folder = f"E:/TimeHistoryAnalysis/Data/GroundMotions_{name}_processed"
os.mkdir(gm_processed_folder)





# 1-1. plot original ground_motion vs. arias_intensity (5%, 95% point)
# 1-2. crop ground motion with arias intensity
# 1-3. plot cropped ground_motion vs. arias_intensity (new 5%, 95% point)
appeared_gm = []
original_durations = []
cropped_durations = []
for gm_file in tqdm(os.listdir(gm_original_folder)):
    # get gm name
    gm_name = gm_file.split("_")[0]
    gm_type = gm_file.split("_")[1].replace("txt", "")
    if gm_name in appeared_gm:
        continue
    gm_FN_name = gm_name + "_FN.txt"
    gm_FP_name = gm_name + "_FP.txt"

    # check both FN, FP gm exist
    gm_FN_path = join(gm_original_folder, gm_FN_name)
    gm_FP_path = join(gm_original_folder, gm_FP_name)
    if os.path.exists(gm_FN_path) == False or os.path.exists(gm_FP_path) == False:
        print(f"{gm_FN_path} or {gm_FP_path} does not exist...")
        continue
    appeared_gm.append(gm_name)
    print(f"cropping ground motion: {gm_name}")

    # load FN, FP ground motions
    gm_path = os.path.join(gm_original_folder, gm_name)
    file_FN = np.loadtxt(gm_FN_path)
    file_FP = np.loadtxt(gm_FP_path)
    gm_FN = file_FN[:, 1]
    gm_FP = file_FP[:, 1]
    duration_FN = len(gm_FN) / 200
    duration_FP = len(gm_FP) / 200
    assert duration_FN == duration_FP
    original_durations.append(duration_FN)

    # get 5%, 95% indexes
    intensity_FN, index_5_percent_FN, index_95_percent_FN = arias_intensity(gm_FN)
    intensity_FP, index_5_percent_FP, index_95_percent_FP = arias_intensity(gm_FP)
    index_5_percent = min(index_5_percent_FN, index_5_percent_FP)
    index_95_percent = max(index_95_percent_FN, index_95_percent_FP)
    time = np.arange(len(gm_FN)) / 200


    # plot: before
    fig, axs = plt.subplots(2, 1, figsize=[16, 12])
    fig.suptitle(gm_path, fontsize=19, fontweight='bold')

    axs[0].plot(time, gm_FN, 'k')
    axs[0].plot(time[index_5_percent], gm_FN[index_5_percent], 'ro')
    axs[0].plot(time[index_95_percent], gm_FN[index_95_percent], 'ro')
    axs[0].set_title('Ground Motion', fontsize=16, fontweight='bold')
    axs[0].grid()
    axs[0].set_ylabel("Acceleration", fontsize=14)

    axs[1].plot(time, intensity_FN, 'k')
    axs[1].plot(time[index_5_percent], intensity_FN[index_5_percent], 'ro')
    axs[1].plot(time[index_95_percent], intensity_FN[index_95_percent], 'ro')
    axs[1].set_title('Arias Intensity', fontsize=16, fontweight='bold')
    axs[1].grid()
    axs[1].set_ylabel("Arias Intensity (%)", fontsize=14)

    plt.xlabel("Time (sec)", fontsize=14)
    plt.savefig(f"AriasIntensityCropping/{name}/Before/{gm_name}.png")
    plt.close()


    # crop ground motion
    start_index = max(0, index_5_percent - 5 * 200)     # 5sec * 200 step/sec
    end_index = min(index_95_percent + 5 * 200, len(gm_FN) - 1)
    cropped_gm_FN = gm_FN[start_index : end_index]
    cropped_gm_FP = gm_FP[start_index : end_index]
    cropped_duration = len(cropped_gm_FN) / 200
    cropped_durations.append(cropped_duration)
    cropped_intensity_FN, _, _ = arias_intensity(cropped_gm_FN)
    cropped_time = np.arange(len(cropped_gm_FN)) / 200


    # rewrite ground motion files
    gm_FN_path_cropped = join(gm_processed_folder, gm_FN_name)
    gm_FP_path_cropped = join(gm_processed_folder, gm_FP_name)

    with open(gm_FN_path_cropped, "w") as f:
        for i in range(len(cropped_gm_FN)):
            f.write(f"{0.005 * i:.4f}\t{cropped_gm_FN[i]:.3f}\n")

    with open(gm_FP_path_cropped, "w") as f:
        for i in range(len(cropped_gm_FP)):
            f.write(f"{0.005 * i:.4f}\t{cropped_gm_FP[i]:.3f}\n")



    # plot: after cropped
    fig, axs = plt.subplots(2, 1, figsize=[16, 12])
    fig.suptitle(f"cropped \n{gm_path}", fontsize=19, fontweight='bold')

    axs[0].plot(cropped_time, cropped_gm_FN, 'k')
    axs[0].set_title('Ground Motion', fontsize=16, fontweight='bold')
    axs[0].grid()
    axs[0].set_ylabel("Acceleration", fontsize=14)

    axs[1].plot(cropped_time, cropped_intensity_FN, 'k')
    axs[1].set_title('Arias Intensity', fontsize=16, fontweight='bold')
    axs[1].grid()
    axs[1].set_ylabel("Arias Intensity (%)", fontsize=14)

    plt.xlabel("Time (sec)", fontsize=14)
    plt.savefig(f"AriasIntensityCropping/{name}/After/{gm_name}.png")
    plt.close()

print(f"After cropping, there are {len(cropped_durations)} ground motions......\n\n\n")




# 2. filt out ground motions with inappropriate duration
mean_duration = sum(cropped_durations) / len(cropped_durations)
min_duration = mean_duration - 15
max_duration = mean_duration + 15
print("mean duration:", mean_duration)
print("min duration:", min_duration)
print("max duration:", max_duration)

filtered_durations = []
for gm_name in os.listdir(gm_processed_folder):
    gm_path = os.path.join(gm_processed_folder, gm_name)
    gm_file = np.loadtxt(gm_path)
    gm = gm_file[:, 1]
    duration = len(gm) / 200

    if duration < min_duration or duration > max_duration:
        print(f"duration: {duration}, remove {gm_path}")
        os.remove(gm_path)
    else:
        filtered_durations.append(duration)




# plot duration distribution histogram (original, after cropping, after filtering)
fig, axs = plt.subplots(1, 3, figsize=[30, 12])
fig.suptitle("Duration Distribution", fontsize=19, fontweight='bold')

axs[0].hist(original_durations)
axs[0].set_title('Before Cropping', fontsize=16, fontweight='bold')
axs[0].grid()
axs[0].set_ylabel("numbers", fontsize=14)
axs[0].set_xlabel("duration", fontsize=14)

axs[1].hist(cropped_durations)
axs[1].set_title('After Cropping', fontsize=16, fontweight='bold')
axs[1].grid()
axs[1].set_ylabel("numbers", fontsize=14)
axs[1].set_xlabel("duration", fontsize=14)

axs[2].hist(filtered_durations)
axs[2].set_title('After Filtering with duration', fontsize=16, fontweight='bold')
axs[2].grid()
axs[2].set_ylabel("numbers", fontsize=14)
axs[2].set_xlabel("duration", fontsize=14)

plt.savefig(f"AriasIntensityCropping/{name}/duration_distribution.png")
plt.close()
