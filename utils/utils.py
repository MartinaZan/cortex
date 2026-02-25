import os
import json
import shutil


def get_most_recent_file(folder_path):
    # Get the name of the most recent file in folder_path

    return max(os.listdir(folder_path), key=lambda f: os.path.getmtime(os.path.join(folder_path, f)))


def create_dataset_json(observations):
    # Set dataset json files based on the name of the record

    data_file_names = [f"eeg_corr_graph_{i}.json" for i in range(len(observations))]

    for i in range(len(observations)):
        shutil.copyfile(f"EEG_data/dataset_{observations[i]}.json", f"data/datasets/eeg-corr/{data_file_names[i]}")

    file_json = {
        "class": "src.dataset.dataset_base.Dataset",
        "parameters": {
            "generator": {
                "class": "src.dataset.generators.eeg.EEG_CORR",
                "parameters": {
                    "data_dir": "data/datasets/eeg-corr/",
                    "data_file_name": data_file_names,
                    "data_label_name": "y"
                }
            }
        }
    }

    with open("config\snippets\datasets\EEG.json", "w") as f:
        json.dump(file_json, f, indent=4)
