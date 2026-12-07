import numpy as np
from setting import SetParameter
import random
import torch
from torch_geometric.data import Data
import pandas as pd
import logging
random.seed(1933)
np.random.seed(1933)
config = SetParameter()
def load_netowrk(dataset):
    edge_path = str(config.edge_file)
    node_embedding_path = "./data/" + dataset + "/node_features.npy"
    node_embeddings = np.load(node_embedding_path)
    df_dege = pd.read_csv(edge_path, sep=',')
    edge_index = df_dege[["s_node", "e_node"]].to_numpy()
    edge_attr = df_dege["length"].to_numpy()
    if str(config.dataset) == "beijing" or "porto":
        edge_attr = edge_attr / 100.0
    edge_index = torch.LongTensor(edge_index).t().contiguous()
    node_embeddings = torch.tensor(node_embeddings, dtype=torch.float)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    logging.info(f"node embeddings shape: {node_embeddings.shape}")
    logging.info(f"edge_index shap: {edge_index.shape}")
    logging.info(f"edge_attr shape: {edge_attr.shape}")
    road_network = Data(x=node_embeddings, edge_index=edge_index, edge_attr=edge_attr)
    return road_network
