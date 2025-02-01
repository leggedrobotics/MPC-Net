"""
mpc_net/training/data_collection.py

Final fix for figure-8 coverage tracking:
1. Directional progression tracking with hysteresis
2. Path segmentation for closed-loop handling
3. Velocity-based stagnation detection
"""

import numpy as np
from scipy.spatial import KDTree
from mpc_net.mpc.solver import solve_mpc

def compute_arc_length(xy):
    dx = np.diff(xy[0])
    dy = np.diff(xy[1])
    dist = np.sqrt(dx**2 + dy**2)
    return np.concatenate(([0.0], np.cumsum(dist)))

class PathTracker:
    def __init__(self, path, window_size=10):
        self.path = path.T
        self.tree = KDTree(self.path)
        self.arc = compute_arc_length(path)
        self.total_length = self.arc[-1]
        self.window_size = window_size
        self.best_idx = 0
        self.history = []

    def update(self, position):
        # Search within progressive window
        window_start = max(0, self.best_idx - self.window_size)
        window_end = min(len(self.path), self.best_idx + 2*self.window_size)
        window_indices = np.arange(window_start, window_end)
        
        # Find nearest in window
        dists = np.linalg.norm(self.path[window_indices] - position[:2], axis=1)
        local_idx = np.argmin(dists)
        new_idx = window_indices[local_idx]

        # Update best index with hysteresis
        if new_idx > self.best_idx or (new_idx == 0 and self.best_idx > len(self.path)*0.9):
            self.best_idx = new_idx
            self.history.append(new_idx)
            
        return self.arc[self.best_idx] / self.total_length

def collect_mpc_data(path_generators, constraints, dynamics,
                    coverage_threshold=0.95, replay_buffer_size=30000,
                    decimation=2):
    X_data = []
    Y_data = []
    mpc_trajectories = {}

    for name, path_func in path_generators:
        print(f"\n[MPC Data] Running path: {name}")
        path = path_func()
        yaw_ref = np.arctan2(np.gradient(path[1]), np.gradient(path[0]))
        ref_path = np.vstack((path, yaw_ref))
        
        tracker = PathTracker(path)
        collect_state = np.array([path[0,0], path[1,0], yaw_ref[0]])
        
        # Shift start position to first quadrant for figure-8
        if "fig8" in name.lower():
            start_idx = np.argwhere((path[0] > 0) & (path[1] > 0))[0][0]
            collect_state = np.array([
                path[0, start_idx],
                path[1, start_idx],
                yaw_ref[start_idx]
            ])
            tracker.best_idx = start_idx

        local_traj = [collect_state.copy()]
        coverage = tracker.update(collect_state)
        velocity_window = []
        stale_count = 0

        for iteration in range(3 * len(path[0])):  # 3x path length max
            # Adaptive reference horizon
            horizon_start = tracker.best_idx
            horizon_end = min(len(path[0]), horizon_start + 50)
            ref_horizon = ref_path[:, horizon_start:horizon_end]

            # Solve MPC
            try:
                u_sol, _ = solve_mpc(collect_state, ref_horizon, constraints)
            except Exception as e:
                print(f"MPC error: {e}")
                break

            if u_sol.size == 0:
                print("Empty MPC solution")
                break

            # Store data
            if iteration % decimation == 0:
                X_data.append([
                    collect_state[0], collect_state[1], collect_state[2],
                    ref_horizon[0,0], ref_horizon[1,0], ref_horizon[2,0]
                ])
                Y_data.append([u_sol[0,0], u_sol[1,0]])

            # Update state
            collect_state = dynamics.step(collect_state, u_sol[:,0])
            local_traj.append(collect_state.copy())
            
            # Velocity-based stagnation detection
            velocity = np.linalg.norm(u_sol[:,0])
            velocity_window.append(velocity)
            if len(velocity_window) > 20:
                velocity_window.pop(0)
                
            if np.mean(velocity_window) < 0.01:
                stale_count += 1
                if stale_count > 50:
                    print("Low velocity stagnation detected")
                    break
            else:
                stale_count = 0

            # Update coverage
            coverage = tracker.update(collect_state)
            if coverage >= coverage_threshold:
                print(f"Achieved {coverage:.2f} coverage")
                break

            # Emergency exit for buffer limits
            if len(X_data) >= replay_buffer_size:
                print("Replay buffer full")
                break

        mpc_trajectories[name] = np.array(local_traj)
        print(f"  {name}: Coverage {coverage:.2f} | Steps: {iteration} | Data: {len(X_data)}")

    return np.array(X_data), np.array(Y_data), mpc_trajectories