# Code for CORTEX: COunterfactual Reasoning for Temporal EXplanations

This repository contains the code implementation of CORTEX, a novel methodology for generating temporal graph counterfactuals proposed in the paper "COunterfactual Reasoning for Temporal EXplanations: Plausible and Robust Explanations for EEG-Based Seizure Detection".

CORTEX leverages a search-based approach designed to ensure **validity** and **plausibility** of the generated explanations, while also guaranteeing **temporal robustness**. Evaluated on binary epileptic seizure detection from EEG data, it outperforms SoTA methods in terms of reliability and robustness. 🧠

*The implementation is based on the [GRETEL](https://github.com/aiim-research/GRETEL) framework.*

## Citation

If you find this project interesting, please refer to our paper and cite it in your work:
```latex:
@article{
    zannotti2026counterfactual,
    title={{CO}unterfactual Reasoning for Temporal {EX}planations: Plausible and Robust Explanations for {EEG}-Based Seizure Detection},
    author={Martina Zannotti and Bardh Prenkaj and Marco Piangerelli and Flavio Corradini and Gjergji Kasneci},
    journal={Transactions on Machine Learning Research},
    issn={2835-8856},
    year={2026},
    url={https://openreview.net/forum?id=FkHVmYnNS9},
}
```

## How to run an experiment

To run an experiment, follow these steps:
1. Browse the JSON files within the subfolders of `EEG_data`, select the desired records, and move their corresponding files into the main `EEG_data` folder.
2. Use the notebook `run_experiment.ipynb`, specifying the set of recordings (`observations`) you want to use.
3. Evaluate the performance using `get_metrics.ipynb`.