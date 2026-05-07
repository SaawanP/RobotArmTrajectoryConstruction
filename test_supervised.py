import torch
import numpy as np
import matplotlib.pyplot as plt
import trimesh as tm

from models import GraphGenerator, GraphGeneratorWithEndpoints
from data import get_all_data
from supervised_training import calculate_loss, compute_sdf_grid

def load_model(checkpoint_path, device="cuda"):
    model = GraphGeneratorWithEndpoints(
        voxel_out_dim=16,
        path_out_dim=16,
        fused_dim=16,
        num_nodes=200
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

@torch.no_grad()
def run_inference(model, voxel, traj, device="cuda"):
    if voxel.dim() == 3:
        voxel = voxel.unsqueeze(0).unsqueeze(0)
    elif voxel.dim() == 4:
        voxel = voxel.unsqueeze(0)

    voxel = voxel.to(device).float()
    pred = model(voxel, traj)
    return pred

def query_voxel(point, voxel_grid, min_corner, pitch):
    idx = ((point - min_corner) / pitch).astype(int)
    z, y, x = idx

    D, H, W = voxel_grid.shape
    if not (0 <= z < D and 0 <= y < H and 0 <= x < W):
        return False
    return voxel_grid[z, y, x] > 0

def get_surface_voxels(voxel_grid):
    filled = voxel_grid > 0
    D, H, W = filled.shape
    
    surface = np.zeros_like(filled, dtype=bool)
    for z in range(1, D-1):
        for y in range(1, H-1):
            for x in range(1, W-1):
                if filled[z,y,x]:
                    if not (filled[z-1,y,x] and filled[z+1,y,x] and
                            filled[z,y-1,x] and filled[z,y+1,x] and
                            filled[z,y,x-1] and filled[z,y,x+1]):
                        surface[z,y,x] = True
    return np.argwhere(surface)

def plot_frame(graph_positions, traj, voxel_grid, min_corner, pitch, step, mesh, save_path=None):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"Compare desired path with output path")

    ax.scatter(
        mesh.vertices[:,0], mesh.vertices[:,1], mesh.vertices[:,2],
        s=1, alpha=0.15, c="gray", label="Mesh Surface"
    )

    ax.scatter(
        graph_positions[:, 0],
        graph_positions[:, 1],
        graph_positions[:, 2],
        c="blue", s=2, label="Graph Nodes"
    )
    ax.plot(
        graph_positions[:, 0],
        graph_positions[:, 1],
        graph_positions[:, 2],
        color="orange",
        linewidth=3,
        label="Robot Path"
    )


    inside_mask = mesh.contains(graph_positions)
    inside_nodes = graph_positions[inside_mask]
    print('number of bad nodes', len(inside_nodes))
    # if len(inside_nodes) > 0:
    #     ax.scatter(
    #         inside_nodes[:, 0],
    #         inside_nodes[:, 1],
    #         inside_nodes[:, 2],
    #         c='red', s=30, label="Nodes Inside Mesh"
    #     )

    ax.plot(
        traj[:, 0],
        traj[:, 1],
        traj[:, 2],
        c="green", linewidth=2, label="Desired Path"
    )


    ax.legend()
    ax.view_init(elev=20, azim=90, roll=180)
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
    plt.show()
    plt.close()

def visualize_sample(model, voxel_grid, trajectory, min_corner, pitch, sdf_grid, mesh, save_path="output.png"):
    traj = trajectory.unsqueeze(0).to('cuda').float()
    graph_positions = run_inference(model, voxel_grid, traj)
    corner = torch.tensor(min_corner, dtype=torch.float32, device='cuda')
    loss = calculate_loss(graph_positions, sdf_grid, traj, corner, pitch, print_ind_loss=True)
    print('total loss:', loss)
    graph_positions = graph_positions.squeeze(0).cpu().numpy()

    plot_frame(
        graph_positions=graph_positions,
        traj=trajectory.cpu().numpy(),
        voxel_grid=voxel_grid.cpu().numpy(),
        min_corner=min_corner,
        pitch=pitch,
        step=0,
        mesh=mesh,
        save_path=save_path
    )

    print(f"Saved visualization to: {save_path}")
    return graph_positions

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model("checkpoints/graph_gen.pth", device)     
    
    obj_file = 'egg/egg.obj'
    filepath = 'egg/Cut Plan_000/curve0.json'
    mesh = tm.load_mesh(obj_file)
    mesh = mesh.convex_hull
    voxel_grid, min_corner, pitch, pyg, traj = get_all_data(obj_file, filepath)
    sdf_grid = compute_sdf_grid(mesh, min_corner, pitch, voxel_grid.shape, device)
    voxel_tensor = torch.tensor(voxel_grid, dtype=torch.float32)
    traj_tensor  = traj.clone().float()

    positions = visualize_sample(
        model,
        voxel_grid=voxel_tensor,
        trajectory=traj_tensor,
        min_corner=min_corner,
        pitch=pitch,
        sdf_grid=sdf_grid,
        mesh=mesh,
        save_path="graph_output.png"
    )


if __name__ == "__main__":
    main()