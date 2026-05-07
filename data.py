import trimesh as  tm
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.spatial import cKDTree
from torch_geometric.utils import from_networkx, to_networkx
import networkx as nx
import json
import torch
from scipy.interpolate import interp1d


def create_voxel_grid(mesh):
    print(mesh.bounding_box.extents)
    pitch = mesh.bounding_box.extents.mean()/50
    print('pitch', pitch)
    voxelized = mesh.voxelized(pitch=pitch, method='ray')
    grid = voxelized.matrix.astype(np.float32)  # Boolean occupancy grid
    print('grid shape', grid.shape)
    min_corner, max_corner = mesh.bounds
    return grid, min_corner, pitch

def create_3d_grid_graph(x_count, y_count, z_count, spacing=0.1, origin=(0, 0, 0),):
    G = nx.Graph()
    ox, oy, oz = origin

    # Add nodes with 'pos' attribute (3D position)
    for ix in range(x_count):
        for iy in range(y_count):
            for iz in range(z_count):
                x = ox + ix * spacing
                y = oy + iy * spacing
                z = oz + iz * spacing

                node_id = ix * (y_count * z_count) + iy * z_count + iz
                G.add_node(node_id, pos=[x, y, z])

    # Add edges
    for ix in range(x_count):
        for iy in range(y_count):
            for iz in range(z_count):
                u = ix * (y_count * z_count) + iy * z_count + iz
                neighbors = []
                # +/- x
                if ix + 1 < x_count:
                    v = (ix+1) * (y_count * z_count) + iy * z_count + iz
                    neighbors.append(v)
                if ix - 1 >= 0:
                    v = (ix-1) * (y_count * z_count) + iy * z_count + iz
                    neighbors.append(v)
                # +/- y
                if iy + 1 < y_count:
                    v = ix * (y_count * z_count) + (iy+1) * z_count + iz
                    neighbors.append(v)
                if iy - 1 >= 0:
                    v = ix * (y_count * z_count) + (iy-1) * z_count + iz
                    neighbors.append(v)
                # +/- z
                if iz + 1 < z_count:
                    v = ix * (y_count * z_count) + iy * z_count + (iz+1)
                    neighbors.append(v)
                if iz - 1 >= 0:
                    v = ix * (y_count * z_count) + iy * z_count + (iz-1)
                    neighbors.append(v)

                # Add edges
                for v in neighbors:
                    G.add_edge(u, v)

    return G

def get_trajectory(filepath, num_points=100):
    with open(filepath, 'r') as f:
        data = json.load(f)
        curve = data["markups"][0]
        traj = []
        for point in curve["controlPoints"]:
            traj.append(point["position"])

    traj = np.array(traj)

    T = traj.shape[0]
    t = np.linspace(0, 1, T)
    t_new = np.linspace(0, 1, num_points)
    f = interp1d(t, traj, axis=0, kind='linear')
    dense = f(t_new)
    dense_dists = np.linalg.norm(dense[1:] - dense[:-1], axis=1)
    return torch.tensor(dense, dtype=torch.float32)

def get_all_data(obj_file, filepath):
    mesh = tm.load_mesh(obj_file)
    mesh = mesh.convex_hull

    grid, min_corner, pitch = create_voxel_grid(mesh)

    traj = get_trajectory(filepath)
    grid_center = traj.numpy().mean(axis=0)

    graph = create_3d_grid_graph(1000, 1, 1, spacing=1, origin=grid_center)
    pyg = nx_to_pyg(graph)
    return grid, min_corner, pitch, pyg, traj
    
def show_voxel_grid(voxels, voxel_size=1.0, cmap='viridis'):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    colors = np.empty(voxels.shape, dtype=object)
    voxels = voxels.astype(bool)
    colors[voxels] = 'blue'
    ax.voxels(voxels, facecolors=colors, edgecolor='k', linewidth=0.25)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([voxels.shape[0], voxels.shape[1], voxels.shape[2]])
    plt.tight_layout()
    plt.show()

def plot_2d_trajectories(traj_raw, traj_interp, plane="xy"):
    # Pick which coordinates to show
    if plane == "xy":
        i, j = 0, 1
        xlabel, ylabel = "X", "Y"
    elif plane == "xz":
        i, j = 0, 2
        xlabel, ylabel = "X", "Z"
    elif plane == "yz":
        i, j = 1, 2
        xlabel, ylabel = "Y", "Z"
    else:
        raise ValueError("plane must be 'xy', 'xz', or 'yz'")

    plt.figure(figsize=(8, 6))
    plt.plot(traj_raw[:, i], traj_raw[:, j], 'o-', label='Raw Trajectory', alpha=0.7)
    plt.plot(traj_interp[:, i], traj_interp[:, j], 'x-', label='Interpolated Trajectory', alpha=0.9)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"Trajectory Projection on {plane.upper()} Plane")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main():
    obj_file = 'egg/egg.obj'
    filepath = 'egg/Cut Plan_000/curve0.json'
    grid, min_corner, pitch, pyg, traj = get_all_data(obj_file, filepath)


if __name__ == '__main__':
    main()