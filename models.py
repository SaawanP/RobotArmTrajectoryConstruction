import torch
import torch.nn as nn
import torch.nn.functional as F

class VoxelEncoder(nn.Module):
    def __init__(self, out_dim=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv3d(1, 4, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(4, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
        )

        self.mlp = nn.Linear(32, out_dim)

    def forward(self, vox):
        if vox.dim() == 3: # (D, H, W), add batch and channel dim
            vox = vox.unsqueeze(0).unsqueeze(0) 
        elif vox.dim() == 4: # (B, D, H, W), add channel dim
            vox = vox.unsqueeze(1)
        elif vox.dim() == 5:
            pass
        else:
            raise ValueError(f"Voxel tensor must be 3D/4D/5D, got shape {vox.shape}")

        f = self.net(vox)
        spatial_dims = list(range(2, f.dim()))
        f = f.mean(dim=spatial_dims)
        out = self.mlp(f)
        return out

class PathEncoder(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=16, num_layers=1, out_dim=32):
        super().__init__()

        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.mlp = nn.Linear(hidden_dim, out_dim)

    def forward(self, path):
        _, h = self.gru(path)
        h = h[-1]
        return self.mlp(h)

class GraphGenerator(nn.Module):
    def __init__(self, voxel_out_dim=32, path_out_dim=32, fused_dim=64, num_nodes=200):
        super().__init__()

        self.voxel_enc = VoxelEncoder(voxel_out_dim)
        self.path_enc = PathEncoder(input_dim=3, hidden_dim=8, out_dim=path_out_dim)

        self.fuse = nn.Sequential(
            nn.Linear(voxel_out_dim + path_out_dim, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU()
        )

        self.graph_decoder = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, (num_nodes - 2) * 3)
        )

        self.num_nodes = num_nodes

    def forward(self, voxel, traj):
        B = voxel.shape[0]
        v = self.voxel_enc(voxel)
        p = self.path_enc(traj)

        f = self.fuse(torch.cat([v, p], dim=-1))
        interior = self.graph_decoder(f)
        interior = interior.view(B, self.num_nodes - 2, 3)

        start = traj[:, 0:1, :]
        end   = traj[:, -1:, :]
        out = torch.cat([start, interior, end], dim=1)
        return out

class GraphGeneratorWithEndpoints(nn.Module):
    def __init__(self, voxel_out_dim=32, path_out_dim=32, fused_dim=64, num_nodes=200):
        super().__init__()

        self.num_nodes = num_nodes
        self.voxel_enc = VoxelEncoder(voxel_out_dim)
        self.path_enc = PathEncoder(input_dim=3, hidden_dim=8, out_dim=path_out_dim)
        
        self.fuse = nn.Sequential(
            nn.Linear(voxel_out_dim + path_out_dim, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU()
        )

        # The seperate heads to add the option to add more hidden layers to the endpoints
        self.start_head = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, 3)
        )
        self.end_head = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, 3)
        )
        self.interior_head = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, (num_nodes - 2) * 3)
        )


    def forward(self, voxel_feat, traj_feat):
        B = voxel_feat.shape[0]

        v = self.voxel_enc(voxel_feat)
        t = self.path_enc(traj_feat)
        fused = self.fuse(torch.cat([v, t], dim=-1))

        start = self.start_head(fused)
        end   = self.end_head(fused)
        interior = self.interior_head(fused)
        interior = interior.view(B, self.num_nodes - 2, 3)

        pred = torch.zeros(B, self.num_nodes, 3, device=fused.device)
        pred[:, 0] = start
        pred[:, -1] = end
        pred[:, 1:-1] = interior

        return pred

