# control.py
import numpy as np

class PDController:
    """Simple Proportional-Derivative (PD) Controller."""

    def __init__(self, kp: float = 0.15, kd: float = 0.6):
        self.kp = kp
        self.kd = kd
        self.prev_error = 0.0

    def reset(self):
        """Reset previous error (useful for starting new simulations)."""
        self.prev_error = 0.0

    def control_action(self, reference: float, measurement: float) -> float:
        """
        Compute the control output based on the reference and measured output.
        u[t] = Kp * e[t] + Kd * (e[t] - e[t-1])
        """
        error = reference - measurement
        derivative = error - self.prev_error
        u = self.kp * error + self.kd * derivative

        # Store error for next step
        self.prev_error = error
        return u
