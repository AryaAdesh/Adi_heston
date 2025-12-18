import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np

def plot_price_surface(S, v, U, title="Surface"):
    S_mesh, v_mesh = np.meshgrid(S, v)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(S_mesh, v_mesh, U, cmap=cm.viridis)
    ax.set_xlabel('Spot ($S$)'); ax.set_ylabel('Variance ($v$)')
    ax.set_title(title)
    plt.savefig('HestonSurface.png')

def plot_exercise_boundary(S, v, U, K):
    S_mesh, v_mesh = np.meshgrid(S, v)
    payoff = np.maximum(K - S_mesh, 0)
    premium = U - payoff
    plt.figure(figsize=(8, 6))
    plt.contourf(S_mesh, v_mesh, premium, levels=50, cmap='hot')
    plt.colorbar(label='Time Value')
    plt.title("Early Exercise Boundary (Dark = Exercise)")
    plt.xlabel('Spot'); plt.ylabel('Variance')
    plt.savefig("EarlyExerciseBoundary.png")