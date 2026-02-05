import numpy as np
import pandas as pd
import math


# bus_id, type, P(MW), Q(MVAr), |V|, angle(rad)
buses = [
    [0, "Slack",  0,   0, 1.00, 0.0],
    [1, "PQ",   -20, -5, 1.00, 0.0],
    [2, "PV",    40,  0, 1.02, 0.0]
]

# from, to, R, X
lines = [
    (0, 1, 0.02, 0.06),
    (1, 2, 0.08, 0.24)
]

n = len(buses)
Y = np.zeros((n, n), dtype=complex)

for i, j, r, x in lines:
    z = complex(r, x)
    y = 1 / z
    Y[i, i] += y
    Y[j, j] += y
    Y[i, j] -= y
    Y[j, i] -= y


def gauss_seidel(buses, Y, tol=1e-6, max_iter=100):
    n = len(buses)
    V = np.array([b[4] * np.exp(1j * b[5]) for b in buses])

    for _ in range(max_iter):
        V_old = V.copy()

        for i, bus in enumerate(buses):
            if bus[1] == "Slack":
                continue

            P, Q = bus[2], bus[3]
            sumYV = sum(Y[i, j] * V[j] for j in range(n) if j != i)

            if bus[1] == "PQ":
                V[i] = (1 / Y[i, i]) * ((P - 1j * Q) / np.conj(V[i]) - sumYV)

            elif bus[1] == "PV":
                Q = -np.imag(np.conj(V[i]) * (Y[i] @ V))
                bus[3] = Q
                Vt = (1 / Y[i, i]) * ((P - 1j * Q) / np.conj(V[i]) - sumYV)
                V[i] = bus[4] * np.exp(1j * np.angle(Vt))

        if np.max(np.abs(V - V_old)) < tol:
            break

    return V


N = 100
records = []

for t in range(N):
    scale = 1 + 0.05 * math.sin(2 * math.pi * t / 24)

    buses[1][2] = -20 * scale
    buses[1][3] = -5 * scale

    V = gauss_seidel(buses, Y)

    for i, bus in enumerate(buses):
        records.append({
            "time": t,
            "bus": i,
            "type": bus[1],
            "Vmag": abs(V[i]),
            "Vang": np.angle(V[i]),
            "P": bus[2],
            "Q": bus[3]
        })


df = pd.DataFrame(records)
df.to_csv("data/grid_measurements.csv", index=False)

print("Simulation complete → data/grid_measurements.csv created")