# TQPER: TD-error and Q-value-based Prioritized Experience Replay
# Overview

TQPER is a prioritized experience replay method that combines TD-error-based sampling with Q-value-based stratified sampling to improve the diversity of sampled experiences. It uses two replay buffers:

D_TD — conventional prioritized experience replay (PER), where each transition is prioritized by its absolute TD error.

D_Q — Q-value-based stratified sampling, where candidate transitions are grouped by estimated Q-value and sampled equally from the low- and high-value groups.

Q-values are estimated by an independent critic network built on a multi-head self-attention (MHSA) mechanism, which separates experience evaluation from policy learning and better captures dependencies among input features.

# Installation
To run the code, ensure you have the following prerequisites installed:

1.Python 3.x  
2.PyTorch  
3.OpenAI Gym  
4.EMP2  
5.NumPy  

You can install the dependencies using the following command:

```bash
pip install torch
pip install openai
pip install numpy
```
# How to Use
To train the TQPER agent, simply run the provided script.
```bash
python TQPER.py
```

# Acknowledgements
The PER memory used in this implementation is based on [Prioritized Experience Replay](https://github.com/rlcode/per)
