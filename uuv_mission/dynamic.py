from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from .terrain import generate_reference_and_limits

class Submarine:
    def __init__(self):

        self.mass = 1
        self.drag = 0.1
        self.actuator_gain = 1

        self.dt = 1 # Time step for discrete time simulation

        self.pos_x = 0
        self.pos_y = 0
        self.vel_x = 1 # Constant velocity in x direction
        self.vel_y = 0


    def transition(self, action: float, disturbance: float):
        self.pos_x += self.vel_x * self.dt
        self.pos_y += self.vel_y * self.dt

        force_y = -self.drag * self.vel_y + self.actuator_gain * (action + disturbance)
        acc_y = force_y / self.mass
        self.vel_y += acc_y * self.dt

    def get_depth(self) -> float:
        return self.pos_y
    
    def get_position(self) -> tuple:
        return self.pos_x, self.pos_y
    
    def reset_state(self):
        self.pos_x = 0
        self.pos_y = 0
        self.vel_x = 1
        self.vel_y = 0
    
class Trajectory:
    def __init__(self, position: np.ndarray):
        self.position = position  
        
    def plot(self):
        plt.plot(self.position[:, 0], self.position[:, 1])
        plt.show()

    def plot_completed_mission(self, mission: Mission):
        x_values = np.arange(len(mission.reference))
        min_depth = np.min(mission.cave_depth)
        max_height = np.max(mission.cave_height)

        plt.fill_between(x_values, mission.cave_height, mission.cave_depth, color='blue', alpha=0.3)
        plt.fill_between(x_values, mission.cave_depth, min_depth*np.ones(len(x_values)), 
                         color='saddlebrown', alpha=0.3)
        plt.fill_between(x_values, max_height*np.ones(len(x_values)), mission.cave_height, 
                         color='saddlebrown', alpha=0.3)
        plt.plot(self.position[:, 0], self.position[:, 1], label='Trajectory')
        plt.plot(mission.reference, 'r', linestyle='--', label='Reference')
        plt.legend(loc='upper right')
        plt.show()

@dataclass
class Mission:
    reference: np.ndarray
    cave_height: np.ndarray
    cave_depth: np.ndarray

    @classmethod
    def random_mission(cls, duration: int, scale: float):
        (reference, cave_height, cave_depth) = generate_reference_and_limits(duration, scale)
        return cls(reference, cave_height, cave_depth)

    @classmethod
    def from_csv(cls, file_name: str):
        # Read CSV with pandas (expects columns named reference, cave_height, cave_depth
        # or will use the first three numeric-convertible columns)
        df = pd.read_csv(file_name)
        cols_lower = [c.lower() for c in df.columns]

        if {'reference', 'cave_height', 'cave_depth'}.issubset(set(cols_lower)):
            # map requested names back to actual column names (preserve case if present)
            col_map = {name: df.columns[cols_lower.index(name)] for name in ['reference', 'cave_height', 'cave_depth']}
            reference = pd.to_numeric(df[col_map['reference']], errors='coerce').to_numpy(dtype=float)
            cave_height = pd.to_numeric(df[col_map['cave_height']], errors='coerce').to_numpy(dtype=float)
            cave_depth = pd.to_numeric(df[col_map['cave_depth']], errors='coerce').to_numpy(dtype=float)
        else:
            # fallback: take the first three columns converted to numeric
            numeric = df.apply(pd.to_numeric, errors='coerce')
            if numeric.shape[1] < 3:
                raise ValueError(f"Expected at least 3 columns in {file_name}")
            reference = numeric.iloc[:, 0].to_numpy(dtype=float)
            cave_height = numeric.iloc[:, 1].to_numpy(dtype=float)
            cave_depth = numeric.iloc[:, 2].to_numpy(dtype=float)

        # Basic validation
        if not (reference.size == cave_height.size == cave_depth.size):
            raise ValueError("Parsed columns have differing lengths")
        if np.isnan(reference).any() or np.isnan(cave_height).any() or np.isnan(cave_depth).any():
            raise ValueError("CSV contains non-numeric or missing values after parsing")

        return cls(reference, cave_height, cave_depth)
        # You are required to implement this method
        #pass


class ClosedLoop:
    def __init__(self, plant: Submarine, controller):
        self.plant = plant
        self.controller = controller

    def simulate(self, mission: Mission, disturbances: np.ndarray) -> Trajectory:
        T = len(mission.reference)
        if len(disturbances) < T:
            raise ValueError("Disturbances must be at least as long as mission duration")
        
        positions = np.zeros((T, 2))
        actions = np.zeros(T)
        self.plant.reset_state()
        self.controller.reset()  # make sure controller starts fresh

        for t in range(T):
            # Log current position
            positions[t] = self.plant.get_position()

            # Get current measured depth
            observation_t = self.plant.get_depth()

            # Compute control action using controller
            reference_t = mission.reference[t]
            actions[t] = self.controller.control_action(reference_t, observation_t)

            # Update the submarine’s state with the control and disturbance
            self.plant.transition(actions[t], disturbances[t])

        # Return trajectory (and optionally actions if you want to analyze them)
        return Trajectory(positions)

        
    def simulate_with_random_disturbances(self, mission: Mission, variance: float = 0.5) -> Trajectory:
        disturbances = np.random.normal(0, variance, len(mission.reference))
        return self.simulate(mission, disturbances)
