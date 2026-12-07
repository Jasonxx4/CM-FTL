import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, degree
import logging
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, device, dropout: float = 0.1, max_len: int = 3700):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.device = device
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)
class TransformerModel(nn.Module):
    def __init__(self, ntoken: int, d_model: int, nhead: int, d_hid: int,
                 nlayers: int, dropout: float, device):
        super().__init__()
        self.model_type = 'Transformer'
        self.pos_encoder = PositionalEncoding(d_model, device, dropout)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, d_hid, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, nlayers)
        self.d_model = d_model
        self.decoder = nn.Linear(d_model, ntoken)
        self.init_weights()
    def init_weights(self) -> None:
        initrange = 0.1
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)
    def forward(self, src, src_mask):
        src = src * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, src_key_padding_mask=src_mask)
        output = self.decoder(output)
        return output
class ContinuityFusionGCN(nn.Module):
    def __init__(self, encoding_size, embedding_size, usePE, dataset, dropout=0.2, fusion_mode='full'):
        super(ContinuityFusionGCN, self).__init__()
        self.usePE = usePE
        self.dataset = dataset
        self.dropout = nn.Dropout(dropout)
        self.fusion_mode = str(fusion_mode or 'full').lower()
        valid_modes = {'full', 'road_only', 'mobility_only'}
        if self.fusion_mode not in valid_modes:
            raise ValueError(
                f"Unsupported ContinuityFusionGCN fusion_mode '{fusion_mode}'. "
                f"Choose one of: {sorted(valid_modes)}"
            )
        anchor_dim = {'beijing': 98, 'tdrive': 112, 'porto': 162}.get(dataset, 98)
        if usePE:
            self.pe_lin = nn.Linear(encoding_size + anchor_dim, encoding_size, bias=False)
        self.road_lin = nn.Linear(encoding_size, embedding_size, bias=False)
        self.mobility_lin = nn.Linear(encoding_size, embedding_size, bias=False)
        self.res_lin = nn.Linear(encoding_size, embedding_size, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(embedding_size * 2 + encoding_size, embedding_size),
            nn.ReLU(),
            nn.Linear(embedding_size, embedding_size),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(embedding_size)
        self.bias = nn.Parameter(torch.zeros(embedding_size))
        nn.init.xavier_uniform_(self.road_lin.weight)
        nn.init.xavier_uniform_(self.mobility_lin.weight)
        nn.init.xavier_uniform_(self.res_lin.weight)
        if usePE:
            nn.init.xavier_uniform_(self.pe_lin.weight)
    def _apply_pe(self, x, d2an):
        if self.usePE and hasattr(self, 'pe_lin') and d2an is not None:
            return self.pe_lin(torch.cat([x, d2an], dim=1))
        return x
    def _road_gcn(self, x, data):
        edge_index, edge_attr = add_self_loops(
            data.edge_index, data.edge_attr, num_nodes=x.size(0), fill_value=1.0
        )
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        deg_norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        edge_norm = edge_attr.pow(-0.5)
        edge_norm[edge_norm == float('inf')] = 0
        msg = deg_norm.view(-1, 1) * edge_norm.view(-1, 1) * self.road_lin(x[col])
        aggr = torch.zeros(x.size(0), msg.size(-1), device=x.device, dtype=x.dtype)
        aggr.index_add_(0, row, msg)
        return F.relu(aggr + self.bias)
    def _mobility_gcn(self, x, data):
        edge_index, edge_attr = add_self_loops(
            data.edge_index, data.edge_attr, num_nodes=x.size(0), fill_value=1.0
        )
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        deg_norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        transition_weight = edge_attr.clamp(min=1e-6, max=1.0)
        msg = deg_norm.view(-1, 1) * transition_weight.view(-1, 1) * self.mobility_lin(x[col])
        aggr = torch.zeros(x.size(0), msg.size(-1), device=x.device, dtype=x.dtype)
        aggr.index_add_(0, row, msg)
        return F.relu(aggr + self.bias)
    def forward(self, input_data):
        road_data, d2an = input_data[0], input_data[1]
        mobility_data = input_data[2] if len(input_data) > 2 else road_data
        x = self._apply_pe(road_data.x, d2an)
        h_road = self._road_gcn(x, road_data)
        h_mobility = self._mobility_gcn(x, mobility_data)
        if self.fusion_mode == 'road_only':
            fused = h_road
        elif self.fusion_mode == 'mobility_only':
            fused = h_mobility
        else:
            gate = self.gate(torch.cat([h_road, h_mobility, x], dim=1))
            fused = gate * h_road + (1.0 - gate) * h_mobility
        out = self.norm(self.res_lin(x) + self.dropout(fused))
        return F.relu(out)
class SMNEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, stard_LSTM=False, stard_GRU=False, incell=True, device=0):
        super(SMNEncoder, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.stard_LSTM = stard_LSTM
        self.stard_GRU = stard_GRU
        self.device = device
        self.mlp_ele = torch.nn.Linear(2, int(hidden_size/2))
        self.nonLeaky = torch.nn.LeakyReLU(0.1)
        self.nonTanh = torch.nn.Tanh()
        self.point_pooling = torch.nn.AvgPool1d(10)
        self.seq_model_layer = 1
        self.device = device
        if stard_GRU:
            logging.info('Using GRU for sequence modeling')
            self.t2s_model = torch.nn.GRU(self.input_size, hidden_size,
                                          num_layers=self.seq_model_layer)
        else:
            logging.info('Using LSTM for sequence modeling')
            self.t2s_model = torch.nn.LSTM(self.input_size, hidden_size,
                                            num_layers=self.seq_model_layer)
        self.res_linear1 = torch.nn.Linear(hidden_size, hidden_size)
        self.res_linear2 = torch.nn.Linear(hidden_size, hidden_size)
        self.res_linear3 = torch.nn.Linear(hidden_size, hidden_size)
    def forward(self, inputs_a):
        input_a, input_len_a = inputs_a
        if self.stard_GRU:
            outputs_a, hn_a = self.t2s_model(input_a.permute(1, 0, 2))
        else:
            outputs_a, (hn_a, cn_a) = self.t2s_model(input_a.permute(1, 0, 2))
        outputs_ca = F.sigmoid(self.res_linear1(outputs_a)) * F.tanh(self.res_linear2(outputs_a))
        outputs_hata = F.sigmoid(self.res_linear3(outputs_a)) * F.tanh(outputs_ca)
        outputs_fa = outputs_a + outputs_hata
        mask_out_a = []
        for b, v in enumerate(input_len_a):
            mask_out_a.append(outputs_fa[v - 1][b, :].view(1, -1))
        fa_outputs = torch.cat(mask_out_a, dim=0)
        return fa_outputs, outputs_fa
class MetricAdapter(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super(MetricAdapter, self).__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
    def forward(self, x):
        return x + self.net(x)
class GraphTrajSimEncoder(nn.Module):
    def __init__(self, feature_size, embedding_size, hidden_size, num_layers, dropout_rate, concat, device, usePE, useLSTM, useGRU=False, dataset=None, use_time=False, date2vec_size=64, metric_types=None, use_metric_adapters=False, cm_ftl_gcn_ablation='full'):
        super(GraphTrajSimEncoder, self).__init__()
        self.device = device
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.usePE = usePE
        self.useLSTM = useLSTM
        self.useGRU = useGRU
        self.use_time = use_time
        self.dataset = dataset if dataset else 'beijing'
        self.cm_ftl_gcn_ablation = str(cm_ftl_gcn_ablation or 'full').lower()
        self.use_metric_adapters = use_metric_adapters
        self.metric_types = [str(m) for m in (metric_types or [])]
        self.output_dim = 2 * hidden_size if (useLSTM or useGRU) else hidden_size
        logging.info(
            'Using spatial graph encoder: ContinuityFusionGCN '
            f'(cm_ftl_gcn_ablation={self.cm_ftl_gcn_ablation})'
        )
        self.graph_embedding = ContinuityFusionGCN(
            feature_size,
            embedding_size,
            self.usePE,
            self.dataset,
            fusion_mode=self.cm_ftl_gcn_ablation,
        )
        if self.use_metric_adapters and self.metric_types:
            self.metric_adapters = nn.ModuleDict({
                metric: MetricAdapter(self.output_dim)
                for metric in self.metric_types
            })
            logging.info(f'Metric adapters enabled for: {self.metric_types}')
        else:
            self.metric_adapters = nn.ModuleDict()
        self.trm_encoder = TransformerModel(hidden_size, embedding_size, 4, 512, 1, 0.3, device)
        self.w_omega = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.u_omega = nn.Parameter(torch.Tensor(hidden_size, 1))
        nn.init.uniform_(self.w_omega, -0.1, 0.1)
        nn.init.uniform_(self.u_omega, -0.1, 0.1)
        logging.info('useLSTM: ' + str(self.useLSTM) + ', useGRU: ' + str(self.useGRU))
        if useLSTM or useGRU:
            self.smn = SMNEncoder(
                input_size=2,
                hidden_size=hidden_size,
                stard_LSTM=useLSTM and not useGRU,
                stard_GRU=useGRU,
                incell=True,
                device=self.device
            ).to(self.device)
            self.out_linear = nn.Linear(2*hidden_size, 2*hidden_size)
        else:
            self.smn = None
        if use_time:
            self.time_embed = nn.Sequential(
                nn.Linear(date2vec_size, embedding_size),
                nn.ReLU(),
                nn.Linear(embedding_size, embedding_size)
            )
            logging.info(f'Time embedding enabled: date2vec_size={date2vec_size}')
    def obtain_trm_src_mask(self, seq_lengths):
        max_len = int(seq_lengths.max())
        mask = torch.ones((seq_lengths.size()[0], max_len)).to(self.device)
        for i, l in enumerate(seq_lengths):
            if l <= max_len:
                mask[i, :l] = 0
        return mask.bool()
    def _apply_metric_adapter(self, emb, metric_type=None):
        if not self.use_metric_adapters or metric_type is None:
            return emb
        metric_type = str(metric_type)
        if metric_type not in self.metric_adapters:
            raise ValueError(f"Unknown metric_type '{metric_type}'. Available metric adapters: {list(self.metric_adapters.keys())}")
        return self.metric_adapters[metric_type](emb)
    def forward(self, network_data, traj_seqs, coor_seqs, seq_lengths, time_seqs=None, metric_type=None):
        seq_lengths = seq_lengths.to(self.device)
        traj_seqs = traj_seqs.to(self.device)
        coor_seqs = coor_seqs.to(self.device)
        if time_seqs is not None:
            time_seqs = time_seqs.to(self.device)
        graph_node_embeddings = self.graph_embedding(network_data)
        embedded_seq_tensor = graph_node_embeddings[traj_seqs].to(self.device)
        trm_encoder_src_mask = self.obtain_trm_src_mask(seq_lengths)
        trm_outputs = self.trm_encoder(embedded_seq_tensor.transpose(1, 0), trm_encoder_src_mask).transpose(1, 0)
        if self.use_time and time_seqs is not None:
            time_emb = self.time_embed(time_seqs)
            trm_outputs = trm_outputs + time_emb
        u = torch.tanh(torch.matmul(trm_outputs, self.w_omega))
        att = torch.matmul(u, self.u_omega).squeeze()
        att = att.masked_fill(trm_encoder_src_mask == True, -1e10)
        att_score = F.softmax(att, dim=1).unsqueeze(2)
        scored_outputs = trm_outputs * att_score
        attrn_out = torch.sum(scored_outputs, dim=1)
        if self.useLSTM or self.useGRU:
            anchor_embedding, _ = self.smn([coor_seqs, seq_lengths])
            out = torch.cat((attrn_out, anchor_embedding), dim=-1)
            out = self.out_linear(out)
        else:
            out = attrn_out
        out = self._apply_metric_adapter(out, metric_type)
        return out
