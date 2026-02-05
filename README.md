# ⚡ Physics-Informed Adaptive Intrusion Detection System (IDS) for Smart Grids

## Overview
This project implements a **cyber-physical Intrusion Detection System (IDS)** for smart grids.  
Instead of relying on fixed thresholds or attack signatures, the system learns the **normal physics of grid behavior** and detects anomalies as deviations from that behavior.

The IDS combines:
- Physics-based feature engineering
- Neural network classification (PyTorch)
- Adaptive thresholding (μ + kσ)
- Real-time dashboard for monitoring and alerts

---

## Problem Statement
Modern power grids rely on digital measurements from substations.  
If attackers manipulate these measurements (False Data Injection attacks), the grid may behave dangerously while appearing normal to operators.

Traditional IDS methods:
- Depend on fixed thresholds
- Fail under noisy conditions
- Cannot detect unseen attacks

This project proposes a **physics-informed machine learning approach** to detect anomalies robustly.

---

## Approach

Pipeline:

Grid Measurements → Feature Engineering → Neural Network → Adaptive Threshold → Alerts & Dashboard

Steps:
1. Raw grid data is collected or simulated.
2. Physics-based features are extracted.
3. A neural network predicts anomaly probability.
4. Adaptive threshold determines Normal vs Attack.
5. Dashboard displays results in real time.

---

## Feature Engineering

The following features are used:

- Voltage magnitude (Vmag)
- Voltage angle (Vang)
- Active power (P)
- Reactive power (Q)
- Temporal differences (dVmag, dP, dQ)
- Voltage deviation (Vdev, absVdev)
- Power residual
- Angular energy

These features encode **violations of physical laws** rather than just statistical patterns.

---

## Model Details

- Framework: PyTorch
- Type: Feedforward Neural Network
- Loss Function: Binary Cross Entropy
- Optimizer: Adam

The model outputs:
