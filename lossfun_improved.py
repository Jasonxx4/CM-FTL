import torch
from torch.nn import Module
from setting import SetParameter
import torch.nn.functional as F
config = SetParameter()
class ImprovedSpaLossFun(Module):
    def __init__(self, train_batch, distance_type,
                 margin=0.5, use_contrastive=False, lambda_reg=0.01):
        super(ImprovedSpaLossFun, self).__init__()
        self.train_batch = train_batch
        self.distance_type = distance_type
        self.margin = margin
        self.use_contrastive = use_contrastive
        self.lambda_reg = lambda_reg
    def forward(self, embedding_a, embedding_p, embedding_n, pos_dis, neg_dis, device):
        D_ap = torch.exp(-pos_dis).to(device)
        D_an = torch.exp(-neg_dis).to(device)
        v_ap = torch.exp(-(torch.norm(embedding_a - embedding_p, p=2, dim=-1)))
        v_an = torch.exp(-(torch.norm(embedding_a - embedding_n, p=2, dim=-1)))
        loss_ap = (D_ap - v_ap) ** 2
        loss_an = (D_an - v_an) ** 2
        triplet_loss = F.relu(v_an - v_ap + self.margin)
        ranking_loss = (D_ap > D_an).float() * F.relu(v_an - v_ap) ** 2
        loss = loss_ap + loss_an + triplet_loss + ranking_loss
        if self.use_contrastive:
            contrastive_loss = self._contrastive_loss(embedding_a, embedding_p, embedding_n)
            loss = loss + 0.1 * contrastive_loss
        loss_mean = loss.mean(dim=-1)
        return loss_mean
    def _contrastive_loss(self, emb_a, emb_p, emb_n, temperature=0.07):
        pos_sim = torch.exp(-torch.norm(emb_a - emb_p, p=2, dim=-1) / temperature)
        neg_sim = torch.exp(-torch.norm(emb_a - emb_n, p=2, dim=-1) / temperature)
        d_matrix = torch.cdist(emb_a, emb_a, p=2)
        d_matrix = d_matrix.fill_diagonal_(float('inf'))
        batch_neg_sim = torch.exp(-d_matrix / temperature).sum(dim=1)
        loss = -torch.log(pos_sim / (pos_sim + neg_sim + batch_neg_sim + 1e-8))
        return loss.mean()
class SpaLossFun(Module):
    def __init__(self, train_batch, distance_type):
        super(SpaLossFun, self).__init__()
        self.train_batch = train_batch
        self.distance_type = distance_type
    def forward(self, embedding_a, embedding_p, embedding_n, pos_dis, neg_dis, device):
        D_ap = torch.exp(-pos_dis).to(device)
        D_an = torch.exp(-neg_dis).to(device)
        v_ap = torch.exp(-(torch.norm(embedding_a - embedding_p, p=2, dim=-1)))
        v_an = torch.exp(-(torch.norm(embedding_a - embedding_n, p=2, dim=-1)))
        loss_entire_ap = (D_ap - v_ap) ** 2
        loss_entire_an = (D_an - v_an) ** 2
        loss = loss_entire_ap + loss_entire_an + (D_ap > D_an) * (F.relu(v_an - v_ap)) ** 2
        loss_mean = loss.mean(dim=-1)
        return loss_mean
