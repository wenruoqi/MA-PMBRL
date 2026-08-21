# MA-PMBRL
> 已经公开的团队代码可以查看：https://github.com/ZJUNICE
> 
We are sharing the codes under the condition that reproducing full or part of codes must cite the paper.

## Abstract

This repository, corresponding to our paper **“Multi-agent Uncertainty-Aware Pessimistic Model-Based Reinforcement Learning for Connected Autonomous Vehicles,”** provides the implementation of **MA-PMBRL**, a multi-agent pessimistic Model-Based Reinforcement Learning (MBRL) framework for Connected Autonomous Vehicles (CAVs).

MA-PMBRL incorporates uncertainty-aware max-min optimization and Projected Gradient Descent (PGD) to improve robustness against model uncertainty. We further establish **Probably Approximately Correct (PAC) guarantees** for the learned policy under partial dataset coverage.

Note that this is a research project and may be subject to updates. Please open an issue if you encounter any problems. If you use this code in your research, please cite our paper.

## Paper

- R. Wen, R. Li, X. Xu, M. B. Mashhadi, P. Xiao, and Z. Zhao, “Multi-agent Uncertainty-Aware Pessimistic Model-Based Reinforcement Learning for Connected Autonomous Vehicles,” *IEEE Transactions on Mobile Computing*, Early Access, 2026. doi: 10.1109/TMC.2026.3683781.

#### Paper link: 
[Multi-agent Uncertainty-Aware Pessimistic Model-Based Reinforcement Learning for Connected Autonomous Vehicles](https://ieeexplore.ieee.org/document/11481178)

## Requirements

1. [SMARTS](https://github.com/huawei-noah/SMARTS) is required for the multi-agent autonomous driving environment.
2. Python with [PyTorch](https://pytorch.org/) is required for model and policy training.
3. The main Python dependencies include:

   * `torch`
   * `numpy`
   * `gym`
   * `gymnasium`
   * `matplotlib`
   * `tqdm`
4. Other dependencies can be installed using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```

We recommend creating a separate Conda environment before installation:

```bash
conda create -n mapmbrl python=3.8 -y
conda activate mapmbrl
pip install -r requirements.txt
```

SMARTS should be installed and configured separately following its official installation instructions.

## Quick Start

```bash
conda activate mapmbrl
scenarios = ["/path/to/SMARTS/scenarios/test_baseline"]
```

Run MA-PMBRL with:

```bash
python main.py
```

If the code is placed inside the SMARTS project directory, an example workflow is:

```bash
conda activate mapmbrl
cd /path/to/SMARTS
python /path/to/MA-PMBRL/main.py
```

The training script will construct the SMARTS scenario, initialize the MA-PMBRL agent and pessimistic dynamics models, perform model-based policy training, and display the episode-return curve after training.
