import torch
import torch.nn.functional as F
def as_euclidean_embedding(output):
    return output
def embedding_distillation_loss(student_output, teacher_output):
    student = F.normalize(as_euclidean_embedding(student_output), p=2, dim=-1)
    teacher = F.normalize(as_euclidean_embedding(teacher_output).detach(), p=2, dim=-1)
    return F.mse_loss(student, teacher)
def relational_distillation_loss(student_a, student_p, student_n,
                                 teacher_a, teacher_p, teacher_n,
                                 temperature=2.0):
    s_a = F.normalize(as_euclidean_embedding(student_a), p=2, dim=-1)
    s_p = F.normalize(as_euclidean_embedding(student_p), p=2, dim=-1)
    s_n = F.normalize(as_euclidean_embedding(student_n), p=2, dim=-1)
    t_a = F.normalize(as_euclidean_embedding(teacher_a).detach(), p=2, dim=-1)
    t_p = F.normalize(as_euclidean_embedding(teacher_p).detach(), p=2, dim=-1)
    t_n = F.normalize(as_euclidean_embedding(teacher_n).detach(), p=2, dim=-1)
    student_logits = torch.stack([
        F.cosine_similarity(s_a, s_p),
        F.cosine_similarity(s_a, s_n),
    ], dim=-1) / temperature
    teacher_logits = torch.stack([
        F.cosine_similarity(t_a, t_p),
        F.cosine_similarity(t_a, t_n),
    ], dim=-1) / temperature
    return F.kl_div(
        F.log_softmax(student_logits, dim=-1),
        F.softmax(teacher_logits, dim=-1),
        reduction="batchmean",
    ) * (temperature ** 2)
def trajectory_distillation_loss(student_a, student_p, student_n,
                                 teacher_a, teacher_p, teacher_n,
                                 temperature=2.0):
    embedding_loss = (
        embedding_distillation_loss(student_a, teacher_a)
        + embedding_distillation_loss(student_p, teacher_p)
        + embedding_distillation_loss(student_n, teacher_n)
    ) / 3.0
    relation_loss = relational_distillation_loss(
        student_a, student_p, student_n,
        teacher_a, teacher_p, teacher_n,
        temperature=temperature,
    )
    return embedding_loss + relation_loss
def pairwise_candidate_distance(anchor_output, candidate_output):
    anchor = as_euclidean_embedding(anchor_output)
    candidate = as_euclidean_embedding(candidate_output)
    if candidate.dim() == 2:
        candidate = candidate.unsqueeze(1)
    return torch.norm(anchor.unsqueeze(1) - candidate, p=2, dim=-1)
def build_triplet_candidates(pos_output, neg_output):
    pos = as_euclidean_embedding(pos_output)
    neg = as_euclidean_embedding(neg_output)
    return torch.stack([pos, neg], dim=1)
def teacher_confidence_from_target_order(teacher_scores, margin=0.0, temperature=0.5):
    if teacher_scores.size(-1) < 2:
        confidence = torch.ones(
            teacher_scores.size(0), teacher_scores.size(1),
            device=teacher_scores.device,
            dtype=teacher_scores.dtype,
        )
        return confidence / confidence.size(1)
    gap = teacher_scores[..., 1] - teacher_scores[..., 0]
    confidence = torch.sigmoid((gap - margin) / max(temperature, 1e-8))
    return confidence / (confidence.sum(dim=1, keepdim=True) + 1e-8)
def teacher_confidence_from_target_ranking(teacher_scores, target_distances,
                                           topk=None, temperature=0.5):
    if teacher_scores.size(-1) < 2:
        confidence = torch.ones(
            teacher_scores.size(0), teacher_scores.size(1),
            device=teacher_scores.device,
            dtype=teacher_scores.dtype,
        )
        return confidence / confidence.size(1)
    target_distances = target_distances.to(teacher_scores.device).float()
    candidate_count = teacher_scores.size(-1)
    if topk is None or topk <= 0:
        topk = max(1, candidate_count // 2)
    topk = max(1, min(int(topk), candidate_count))
    target_order = torch.argsort(target_distances, dim=-1)
    target_rank = torch.argsort(target_order, dim=-1).float()
    relevance = 1.0 / (target_rank + 1.0)
    teacher_order = torch.argsort(teacher_scores, dim=-1)
    teacher_topk = teacher_order[:, :, :topk]
    target_topk = target_order[:, :topk]
    gathered_relevance = torch.gather(
        relevance.unsqueeze(1).expand_as(teacher_scores),
        dim=-1,
        index=teacher_topk,
    )
    discounts = 1.0 / torch.log2(
        torch.arange(topk, device=teacher_scores.device, dtype=teacher_scores.dtype) + 2.0
    )
    dcg = (gathered_relevance * discounts.view(1, 1, -1)).sum(dim=-1)
    ideal_relevance = torch.gather(relevance, dim=-1, index=target_topk)
    idcg = (ideal_relevance * discounts.view(1, -1)).sum(dim=-1).unsqueeze(1)
    ndcg = dcg / (idcg + 1e-8)
    recall_hits = (teacher_topk.unsqueeze(-1) == target_topk.unsqueeze(1).unsqueeze(2))
    recall = recall_hits.any(dim=-1).float().sum(dim=-1) / float(topk)
    confidence = torch.pow((ndcg.clamp(min=0.0) * recall.clamp(min=0.0)) + 1e-8,
                           1.0 / max(temperature, 1e-8))
    confidence_sum = confidence.sum(dim=1, keepdim=True)
    uniform = torch.full_like(confidence, 1.0 / confidence.size(1))
    return torch.where(
        confidence_sum > 1e-8,
        confidence / (confidence_sum + 1e-8),
        uniform,
    )
def confidence_aware_relaxed_ranking_loss(student_scores, teacher_scores,
                                          teacher_weights=None,
                                          temperature=2.0):
    if teacher_weights is None:
        teacher_weights = torch.full(
            teacher_scores.shape[:2],
            1.0 / teacher_scores.size(1),
            device=teacher_scores.device,
            dtype=teacher_scores.dtype,
        )
    teacher_prob = torch.softmax(-teacher_scores / temperature, dim=-1)
    teacher_prob = (teacher_prob * teacher_weights.unsqueeze(-1)).sum(dim=1).detach()
    student_log_prob = torch.log_softmax(-student_scores / temperature, dim=-1)
    return F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (temperature ** 2)
def target_distance_relaxed_ranking_loss(student_scores, target_distances,
                                         temperature=2.0, normalize_target=True):
    target_distances = target_distances.to(student_scores.device).float()
    if normalize_target:
        target_distances = target_distances - target_distances.min(dim=-1, keepdim=True).values
        scale = target_distances.std(dim=-1, keepdim=True).clamp(min=1e-6)
        target_distances = target_distances / scale
    target_prob = torch.softmax(-target_distances / max(temperature, 1e-8), dim=-1).detach()
    student_log_prob = torch.log_softmax(-student_scores / max(temperature, 1e-8), dim=-1)
    return F.kl_div(student_log_prob, target_prob, reduction="batchmean") * (temperature ** 2)
def positive_negative_margin_loss(student_scores, margin=0.05):
    if student_scores.size(-1) < 2:
        return torch.zeros((), device=student_scores.device, dtype=student_scores.dtype)
    return F.relu(student_scores[:, 0] - student_scores[:, 1] + margin).mean()
