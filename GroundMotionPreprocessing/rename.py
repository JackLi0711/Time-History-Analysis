import os
import copy


folder = "E:/TimeHistoryAnalysis/Data/GroundMotions_ChiChi"

for gm_name in os.listdir(folder):
    degree = gm_name.split('_')[-1].replace('.txt', '')
    if degree == '0.0':
        direction = 'FN'
    elif degree == '90.0':
        direction = 'FP'
    else:
        raise ValueError()
    
    source_path = os.path.join(folder, gm_name)
    target_path = copy.deepcopy(gm_name)
    target_path = target_path.replace("_", "-")
    target_path = target_path.replace(f"-{degree}", f"_{direction}")
    target_path = os.path.join(folder, target_path)
    print(target_path)
    os.rename(source_path, target_path)