import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool


class ECFPBranch(nn.Module):
    def __init__(self, input_dim=2048, hidden_dims=None, output_dim=128, dropout=0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256]
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class GNNBranch(nn.Module):
    def __init__(self, node_dim=8, hidden_dim=128, num_layers=3, output_dim=128, dropout=0.2, gnn_type="gin"):
        super().__init__()
        self.node_embedding = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            if gnn_type == "gin":
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINConv(mlp, train_eps=True))
            else:
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.dropout_layer = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        if x.size(0) == 0:
            return torch.zeros(batch.max().item() + 1, self.fc.out_features, device=x.device)
        x = self.node_embedding(x)
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout_layer(x)
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x


class FusionLayer(nn.Module):
    def __init__(self, ecfp_dim, gnn_dim, hidden_dim=256, output_dim=128, dropout=0.2):
        super().__init__()
        self.attention_ecfp = nn.Linear(ecfp_dim, hidden_dim)
        self.attention_gnn = nn.Linear(gnn_dim, hidden_dim)
        self.attention_score = nn.Linear(hidden_dim, 1)
        self.fusion_fc = nn.Sequential(
            nn.Linear(ecfp_dim + gnn_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, ecfp_feat, gnn_feat):
        ecfp_att = torch.tanh(self.attention_ecfp(ecfp_feat))
        gnn_att = torch.tanh(self.attention_gnn(gnn_feat))
        ecfp_score = self.attention_score(ecfp_att)
        gnn_score = self.attention_score(gnn_att)
        att_weights = F.softmax(torch.cat([ecfp_score, gnn_score], dim=-1), dim=-1)
        ecfp_weighted = ecfp_feat * att_weights[:, 0:1]
        gnn_weighted = gnn_feat * att_weights[:, 1:2]
        combined = torch.cat([ecfp_weighted, gnn_weighted], dim=-1)
        return self.fusion_fc(combined), att_weights


class CliffAwareModel(nn.Module):
    def __init__(
        self,
        ecfp_input_dim=2048,
        ecfp_hidden_dims=None,
        gnn_node_dim=8,
        gnn_hidden_dim=128,
        gnn_num_layers=3,
        gnn_type="gin",
        fusion_hidden_dim=256,
        fusion_output_dim=128,
        dropout=0.2,
    ):
        super().__init__()
        if ecfp_hidden_dims is None:
            ecfp_hidden_dims = [512, 256]
        self.ecfp_branch = ECFPBranch(
            input_dim=ecfp_input_dim,
            hidden_dims=ecfp_hidden_dims,
            output_dim=fusion_output_dim,
            dropout=dropout,
        )
        self.gnn_branch = GNNBranch(
            node_dim=gnn_node_dim,
            hidden_dim=gnn_hidden_dim,
            num_layers=gnn_num_layers,
            output_dim=fusion_output_dim,
            dropout=dropout,
            gnn_type=gnn_type,
        )
        self.fusion = FusionLayer(
            ecfp_dim=fusion_output_dim,
            gnn_dim=fusion_output_dim,
            hidden_dim=fusion_hidden_dim,
            output_dim=fusion_output_dim,
            dropout=dropout,
        )
        self.regressor = nn.Sequential(
            nn.Linear(fusion_output_dim, fusion_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_output_dim // 2, 1),
        )

    def forward(self, ecfp, graph_data, return_features=False):
        ecfp_feat = self.ecfp_branch(ecfp)
        gnn_feat = self.gnn_branch(graph_data)
        fused_feat, att_weights = self.fusion(ecfp_feat, gnn_feat)
        prediction = self.regressor(fused_feat).squeeze(-1)
        if return_features:
            return prediction, ecfp_feat, gnn_feat, fused_feat, att_weights
        return prediction

    def get_embedding(self, ecfp, graph_data):
        ecfp_feat = self.ecfp_branch(ecfp)
        gnn_feat = self.gnn_branch(graph_data)
        fused_feat, _ = self.fusion(ecfp_feat, gnn_feat)
        return fused_feat


class CliffAwareModelAblation(nn.Module):
    def __init__(
        self,
        ecfp_input_dim=2048,
        ecfp_hidden_dims=None,
        gnn_node_dim=8,
        gnn_hidden_dim=128,
        gnn_num_layers=3,
        gnn_type="gin",
        fusion_hidden_dim=256,
        fusion_output_dim=128,
        dropout=0.2,
        use_ecfp_branch=True,
        use_gnn_branch=True,
    ):
        super().__init__()
        if ecfp_hidden_dims is None:
            ecfp_hidden_dims = [512, 256]
        self.use_ecfp_branch = use_ecfp_branch
        self.use_gnn_branch = use_gnn_branch
        if use_ecfp_branch:
            self.ecfp_branch = ECFPBranch(
                input_dim=ecfp_input_dim,
                hidden_dims=ecfp_hidden_dims,
                output_dim=fusion_output_dim,
                dropout=dropout,
            )
        if use_gnn_branch:
            self.gnn_branch = GNNBranch(
                node_dim=gnn_node_dim,
                hidden_dim=gnn_hidden_dim,
                num_layers=gnn_num_layers,
                output_dim=fusion_output_dim,
                dropout=dropout,
                gnn_type=gnn_type,
            )
        if use_ecfp_branch and use_gnn_branch:
            self.fusion = FusionLayer(
                ecfp_dim=fusion_output_dim,
                gnn_dim=fusion_output_dim,
                hidden_dim=fusion_hidden_dim,
                output_dim=fusion_output_dim,
                dropout=dropout,
            )
            regressor_input_dim = fusion_output_dim
        elif use_ecfp_branch:
            regressor_input_dim = fusion_output_dim
        elif use_gnn_branch:
            regressor_input_dim = fusion_output_dim
        else:
            raise ValueError("At least one branch must be enabled")
        self.regressor = nn.Sequential(
            nn.Linear(regressor_input_dim, regressor_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(regressor_input_dim // 2, 1),
        )

    def forward(self, ecfp=None, graph_data=None, return_features=False):
        features = []
        ecfp_feat = None
        gnn_feat = None
        if self.use_ecfp_branch and ecfp is not None:
            ecfp_feat = self.ecfp_branch(ecfp)
            features.append(ecfp_feat)
        if self.use_gnn_branch and graph_data is not None:
            gnn_feat = self.gnn_branch(graph_data)
            features.append(gnn_feat)
        if self.use_ecfp_branch and self.use_gnn_branch and ecfp is not None and graph_data is not None:
            fused_feat, att_weights = self.fusion(features[0], features[1])
        elif features:
            fused_feat = features[0]
            att_weights = None
        else:
            raise ValueError("No features available. Check model configuration and inputs.")
        prediction = self.regressor(fused_feat).squeeze(-1)
        if return_features:
            return prediction, ecfp_feat, gnn_feat, fused_feat, att_weights
        return prediction

    def get_embedding(self, ecfp=None, graph_data=None):
        features = []
        if self.use_ecfp_branch and ecfp is not None:
            features.append(self.ecfp_branch(ecfp))
        if self.use_gnn_branch and graph_data is not None:
            features.append(self.gnn_branch(graph_data))
        if self.use_ecfp_branch and self.use_gnn_branch and ecfp is not None and graph_data is not None:
            fused_feat, _ = self.fusion(features[0], features[1])
        elif features:
            fused_feat = features[0]
        else:
            raise ValueError("No features available for embedding.")
        return fused_feat
