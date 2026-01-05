# Reinforcement Learning — Sutton & Barto (From Scratch)

Reference: Sutton & Barto, *Reinforcement Learning: An Introduction (2nd ed.)*

This project implements core RL algorithms **from scratch (NumPy only)** and
reproduces canonical experiments and plots from the book.

## Scope
- ε-greedy k-armed bandits (stationary & non-stationary)
- Monte Carlo prediction (first-visit & every-visit)
- TD(0)
- SARSA vs Q-learning
- n-step TD and n-step SARSA

## Design Principles
- Fixed random seeds
- Clean separation: environment / policy / agent / experiment
- No notebooks for experiments
- Reproducible plots (qualitative match to book figures)

## Structure
See folder layout in repository root.
