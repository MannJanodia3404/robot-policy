# RL Reaching Policy for a Robot Arm in MuJoCo

I trained a neural-network policy to control a simulated 2-joint robot arm so its
fingertip reaches a random target, using two reinforcement learning methods
(SAC and PPO), and compared them against a random baseline.

![Trained SAC policy reaching targets](reacher_sac.gif)

## The task

- **Environment:** Gymnasium `Reacher-v5`, simulated in MuJoCo
- **Observation (10 numbers):** joint angles (as cos/sin), target position, joint velocities, and the fingertip-to-target vector
- **Action (2 numbers):** torque on each joint, between -1 and 1
- **Reward:** minus the distance to the target, minus a small penalty for large torques
- **Episode:** 50 steps, with a new random target each time
- **Success:** the fingertip ends within 2 cm of the target

## Results

Evaluated on 50 targets the policies never saw during training:

| Method | Success rate (< 2 cm) | Mean final distance | Training steps | Training time |
|--------|----------------------|---------------------|----------------|---------------|
| Random | 0% | 16.40 cm | 0 | – |
| PPO | 6% | 7.39 cm | 300,000 | 17.3 min |
| SAC | **86%** | **1.19 cm** | 100,000 | **6.0 min** |

![Learning curves](training_curves.png)

## What I learned

<!-- Write 2-3 sentences in your own words:
1. Why SAC beat PPO with 3x fewer steps
2. What PPO's 7.39 cm result tells you
3. What you would try next -->

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python explore.py                     # look at the arm with random actions
python train.py --algo sac            # 100k steps
python train.py --algo ppo            # 300k steps

python evaluate.py --algo random
python evaluate.py --algo ppo
python evaluate.py --algo sac --video

python plot.py
```

## Tools

Python, PyTorch, MuJoCo, Gymnasium, Stable-Baselines3, pandas, matplotlib, imageio