import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import os
import trimesh as tm
import matplotlib.pyplot as plt
import time

from data import get_all_data, create_voxel_grid, get_trajectory
from models import GraphGenerator, GraphGeneratorWithEndpoints

class GraphDataset(Dataset):
    def __init__(self, voxel_grids, trajectories):
        self.voxel = voxel_grids
        self.traj = trajectories

    def __len__(self):
        return len(self.traj)

    def __getitem__(self, idx):
        return (
            self.voxel[0],
            self.traj[idx]
        )

def compute_sdf_grid(mesh, min_corner, pitch, grid_shape, device='cuda'):
    xs = torch.arange(grid_shape[0], dtype=torch.float32) * pitch + min_corner[0]
    ys = torch.arange(grid_shape[1], dtype=torch.float32) * pitch + min_corner[1]
    zs = torch.arange(grid_shape[2], dtype=torch.float32) * pitch + min_corner[2]

    X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
    pts = torch.stack([X, Y, Z], dim=-1).reshape(-1, 3).cpu().numpy()

    start = time.time()
    sdf_vals = mesh.nearest.signed_distance(pts)
    print('signed dist time: ', time.time() - start) # this will grow with a cubic relation to pitch size of voxels

    sdf_grid = torch.tensor(sdf_vals, dtype=torch.float32).reshape(*grid_shape).to(device)
    return sdf_grid

def resample_to_pred_length(traj, num_nodes):
    B, M, _ = traj.shape
    traj_perm = traj.permute(0, 2, 1)

    traj_rs = F.interpolate(
        traj_perm,
        size=num_nodes,
        mode='linear',
        align_corners=True
    ).permute(0, 2, 1)
    return traj_rs

def traj_distance_loss(pred, traj):
    traj_resampled = resample_to_pred_length(traj, pred.shape[1])
    trajectory_loss = (pred - traj_resampled).pow(2).mean()
    return trajectory_loss

def mesh_collision_loss(pred, sdf_grid, min_corner, pitch):
    B, N, _ = pred.shape
    coords = (pred - min_corner) / pitch

    D, H, W = sdf_grid.shape
    coords_norm = coords.clone()
    coords_norm[..., 0] = (coords[..., 0] / (D - 1)) * 2 - 1
    coords_norm[..., 1] = (coords[..., 1] / (H - 1)) * 2 - 1
    coords_norm[..., 2] = (coords[..., 2] / (W - 1)) * 2 - 1

    coords_norm = coords_norm.view(B, N, 1, 1, 3)
    sdf = sdf_grid.unsqueeze(0).unsqueeze(0)
    sdf = sdf.expand(pred.shape[0], -1, -1, -1, -1)
    sampled = F.grid_sample(sdf, coords_norm, mode='bilinear', padding_mode='zeros', align_corners=True)
    sampled = sampled.view(B, N)
    penetration = torch.clamp(sampled, min=0).mean()

    z = pred[..., 2]
    z_floor = min_corner[2]
    loss_z = torch.clamp(z_floor - z, min=0).mean()

    return penetration + loss_z.pow(4)

def calc_spacing_loss(pred, traj):
    dist = torch.norm(pred[:, 1:, :] - pred[:, :-1, :], dim=2)
    loss = (dist.std(dim=1)).mean()
    return loss

def anchor_points_loss(pred, traj):
    device = pred.device
    B, N, _ = pred.shape
    M = traj.shape[1]

    idx_pred = torch.linspace(0, N - 1, M, device=device).round().long()
    anchors_pred = pred[:, idx_pred]
    anchors_traj = traj
    return (anchors_pred - anchors_traj).pow(2).mean()

def endpoint_curvature_loss(pred, traj):
    traj_rs = resample_to_pred_length(traj, pred.shape[1])
    curv_pred = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
    curv_traj = traj_rs[:, 2:] - 2 * traj_rs[:, 1:-1] + traj_rs[:, :-2]
    loss = (curv_pred - curv_traj).pow(2).mean()
    return loss

def first_diff_loss(pred, traj):
    traj_resampled = resample_to_pred_length(traj, pred.shape[1])
    t_pred = pred[:, 1:] - pred[:, :-1]
    t_traj = traj_resampled[:, 1:] - traj_resampled[:, :-1]
    t_pred = t_pred / (t_pred.norm(dim=-1, keepdim=True) + 1e-8)
    t_traj = t_traj / (t_traj.norm(dim=-1, keepdim=True) + 1e-8)
    cos_sim = (t_pred * t_traj).sum(dim=-1)
    return (1 - cos_sim).pow(2).mean()

def calculate_loss(pred, sdf_grid, traj, min_corner, pitch, print_ind_loss=False, weights=None):
    # Fit trajectory
    trajectory_loss = traj_distance_loss(pred, traj)
    first_target = traj[:, 0, :]
    last_target = traj[:, -1, :]
    endpoint_loss = (pred[:, 0, :] - first_target).pow(2).sum(dim=1).mean()
    endpoint_loss += (pred[:, -1, :] - last_target).pow(2).sum(dim=1).mean()
    anchor_loss = anchor_points_loss(pred, traj)
    curv_loss = endpoint_curvature_loss(pred, traj)

    # Avoid mesh
    collision_loss = mesh_collision_loss(pred, sdf_grid, min_corner, pitch)
    
    # Smooth fitted curve
    spacing_loss = calc_spacing_loss(pred, traj)
    fd_loss = first_diff_loss(pred, traj)

    if print_ind_loss:
        print('traj loss', trajectory_loss)
        print('endpoint loss', endpoint_loss)
        print('curvature loss', curv_loss)
        print('anchor loss', anchor_loss)
        print('collision loss', collision_loss)
        print('spacing loss', spacing_loss)
        print('direction loss', fd_loss)

    if weights is None:
        w_traj = w_end = w_anch = w_curv = w_coll = w_spac = w_fd = 1
    else:
        w_traj, w_end, w_anch, w_curv, w_coll, w_spac, w_fd = weights

    loss = w_traj*trajectory_loss 
    loss += w_end*endpoint_loss 
    loss += w_anch*anchor_loss
    loss += w_curv*curv_loss
    loss += w_coll*collision_loss 
    loss += w_spac*spacing_loss
    loss += w_fd*fd_loss
    return loss

def train(model, dataloader, sdf_grid, min_corner, pitch, num_epochs=100, lr=1e-3, device="cuda"):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    losses = []
    for epoch in range(num_epochs):
        total_loss = 0
        iteration = 0
        for voxel, traj in dataloader:
            iteration += 1
            print(f'Computing loss for iteration {iteration}/{len(dataloader)}')
            voxel = voxel.to(device)
            traj = traj.to(device)

            pred = model(voxel, traj)
            if epoch < int(0.2*num_epochs):  # w_traj, w_end, w_anch, w_curv, w_coll, w_spac, w_fd
                weights = (2, 9, 1, 1, 0, 0, 1)
            elif epoch < int(0.5*num_epochs):
                weights = (2, 9, 3, 5, 1, 1, 3)
            else:
                weights = (3, 6, 3, 3, 1, 1, 5)
            loss = calculate_loss(pred, sdf_grid, traj, min_corner, pitch, weights=weights)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()/len(dataloader)
        losses.append(total_loss)
        print(f"Epoch {epoch+1}/{num_epochs}  Loss: {total_loss:.4f}")

    plt.plot(losses)
    plt.savefig("training_error.png")
    return model

def main():
    obj_file = 'egg/egg.obj'
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mesh = tm.load_mesh(obj_file)
    mesh = mesh.convex_hull
    grid, min_corner, pitch = create_voxel_grid(mesh)
    voxel_list = [grid]
    sdf_grid = compute_sdf_grid(mesh, min_corner, pitch, grid.shape, device)

    directory = 'egg'
    traj_list = []
    for cur_dir, folders, files in os.walk(directory):
        for file in files:
            if not file.endswith('.json'):
                continue
            filepath = os.path.join(cur_dir, file)
            traj = get_trajectory(filepath)
            traj_list.append(traj)

    dataset = GraphDataset(voxel_list, traj_list)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = GraphGeneratorWithEndpoints(
        voxel_out_dim=16,
        path_out_dim=16,
        fused_dim=16,
        num_nodes=200
    )
    min_corner = torch.tensor(min_corner, dtype=torch.float32, device=device)

    start = time.time()
    trained_model = train(model, loader, sdf_grid, min_corner, pitch, num_epochs=500, device=device)
    print('Train time:', time.time() - start)
    save_dir = 'checkpoints'
    final_path = os.path.join(save_dir, "graph_gen.pth")
    torch.save(trained_model.state_dict(), final_path)
    print(f"\nFinal model saved: {final_path}")

if __name__ == "__main__":
    main()
