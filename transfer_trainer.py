import logging
import os
import os.path as osp
import time
import csv
import json
import datetime
import numpy as np
import torch
from tqdm import tqdm
import federated_data_utils
import spatial_data_utils
import test_method
from distillation_loss import (
    confidence_aware_relaxed_ranking_loss,
    pairwise_candidate_distance,
    positive_negative_margin_loss,
    target_distance_relaxed_ranking_loss,
    teacher_confidence_from_target_order,
    teacher_confidence_from_target_ranking,
)
from lossfun_improved import ImprovedSpaLossFun, SpaLossFun
from model_network import GraphTrajSimEncoder
def _cuda_sync(device):
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
class TransferTrainer:
    def __init__(self, config, source_metrics, target_metric, teacher_paths=None, target_client_id=None):
        self.config = config
        self.dataset = str(config.dataset)
        default_sources = getattr(config, 'transfer_source_metrics', None)
        default_sources = default_sources or getattr(config, 'metric_types', None) or [str(config.distance_type)]
        self.source_metrics = list(source_metrics or default_sources)
        self.target_metric = str(target_metric or getattr(config, 'transfer_target_metric', config.distance_type))
        self.teacher_paths = teacher_paths or {}
        self.teacher_checkpoint = getattr(config, 'transfer_teacher_checkpoint', None)
        self.target_client_id = (
            int(target_client_id)
            if target_client_id is not None
            else int(getattr(config, 'transfer_target_client_id', 0))
        )
        self.feature_size = config.feature_size
        self.embedding_size = config.embedding_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_layers
        self.dropout_rate = config.dropout_rate
        self.concat = config.concat
        self.device = torch.device('cuda:' + str(config.cuda)) if torch.cuda.is_available() else torch.device('cpu')
        self.learning_rate = getattr(config, 'transfer_learning_rate', None) or config.learning_rate
        self.epochs = config.epochs
        self.train_batch = config.gtraj['train_batch']
        self.test_batch = config.gtraj['test_batch']
        self.usePE = config.gtraj['usePE']
        self.useSI = config.gtraj['useSI']
        self.useLSTM = config.gtraj['useLSTM']
        self.useGRU = config.gtraj.get('useGRU', False)
        self.graph_encoder_type = config.gtraj.get('graph_encoder_type', None)
        self.cm_ftl_gcn_ablation = config.gtraj.get('cm_ftl_gcn_ablation', 'full')
        self.teacher_cm_ftl_gcn_ablation = getattr(
            config, 'transfer_teacher_cm_ftl_gcn_ablation', 'full'
        )
        self.use_time = config.gtraj.get('use_time', False)
        self.date2vec_size = config.date2vec_size
        self.use_metric_adapters = True
        self.metric_types = list(dict.fromkeys(self.source_metrics + [self.target_metric]))
        self.hard_loss_weight = getattr(config, 'transfer_hard_loss_weight', 1.0)
        self.rank_kd_weight = getattr(config, 'transfer_rank_kd_weight', 0.2)
        self.repr_kd_weight = getattr(config, 'transfer_repr_kd_weight', 0.0)
        self.temperature = getattr(config, 'transfer_temperature', 2.0)
        self.freeze_backbone_epochs = int(getattr(config, 'transfer_freeze_backbone_epochs', 0) or 0)
        self.early_stop = getattr(config, 'transfer_early_stop', None)
        self.transfer_loss = str(getattr(config, 'transfer_loss', 'mixed')).lower()
        self.target_rank_weight = getattr(config, 'transfer_target_rank_weight', 1.0)
        self.margin_weight = getattr(config, 'transfer_margin_weight', 0.1)
        self.use_listwise_kd = bool(getattr(config, 'transfer_listwise_kd', False))
        self.listwise_confidence_topk = int(getattr(config, 'transfer_listwise_confidence_topk', 0) or 0)
        self.target_data_ratio = float(getattr(config, 'transfer_target_data_ratio', 1.0) or 1.0)
        self.target_eval_data_ratio = float(getattr(config, 'transfer_target_eval_data_ratio', 1.0) or 1.0)
        self.target_subset_seed = int(getattr(config, 'transfer_target_subset_seed', 1933) or 1933)
        self.experiment_dir = getattr(config, 'transfer_experiment_dir', None)
        if not self.experiment_dir:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            self.experiment_dir = (
                f'transfer_{self.target_metric}_client{self.target_client_id}_{timestamp}'
            )
        self.save_folder = osp.join(
            'saved_models',
            self.dataset,
            self.experiment_dir,
            f'transfer_{self.target_metric}',
            f'client_{self.target_client_id}',
        )
        os.makedirs(self.save_folder, exist_ok=True)
        self.results_csv_path = osp.join(self.save_folder, 'transfer_results.csv')
        self.results_json_path = osp.join(self.save_folder, 'transfer_results.json')
        self.backbone = None
        self.teachers = {}
    @staticmethod
    def _metrics_from_acc(acc):
        return {
            'hr10': float(acc[0] / 10.0),
            'hr50': float(acc[1] / 50.0),
            'r10@50': float(acc[2] / 10.0),
            'r1@1': float(acc[3]),
            'r1@10': float(acc[4]),
            'r1@50': float(acc[5]),
        }
    def _save_transfer_results(self, results, best_epoch, best_metrics):
        fieldnames = [
            'epoch', 'loss', 'hr10', 'hr50', 'r10@50',
            'r1@1', 'r1@10', 'r1@50', 'epoch_time',
            'training_time_s', 'validation_time_s',
            'inference_time_ms_per_sample'
        ]
        with open(self.results_csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in results:
                writer.writerow(row)
        train_times = [row.get('training_time_s', 0.0) for row in results]
        validation_times = [
            row.get('validation_time_s', 0.0)
            for row in results
            if row.get('validation_time_s') is not None
        ]
        inference_times = [
            row.get('inference_time_ms_per_sample', 0.0)
            for row in results
            if row.get('inference_time_ms_per_sample') is not None
        ]
        payload = {
            'dataset': self.dataset,
            'target_client_id': self.target_client_id,
            'source_metrics': self.source_metrics,
            'target_metric': self.target_metric,
            'best_epoch': best_epoch,
            'best_metrics': best_metrics,
            'summary': {
                'total_training_time': float(sum(train_times)),
                'total_validation_time': float(sum(validation_times)),
                'avg_validation_time': float(np.mean(validation_times)) if validation_times else 0.0,
                'avg_inference_time_ms': float(np.mean(inference_times)) if inference_times else 0.0,
            },
            'all_epochs': results,
        }
        with open(self.results_json_path, 'w') as f:
            json.dump(payload, f, indent=2)
    def _build_model(self, useLSTM=None, useGRU=None, cm_ftl_gcn_ablation=None):
        useLSTM = self.useLSTM if useLSTM is None else bool(useLSTM)
        useGRU = self.useGRU if useGRU is None else bool(useGRU)
        cm_ftl_gcn_ablation = (
            self.cm_ftl_gcn_ablation
            if cm_ftl_gcn_ablation is None
            else str(cm_ftl_gcn_ablation)
        )
        return GraphTrajSimEncoder(
            feature_size=self.feature_size,
            embedding_size=self.embedding_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout_rate=self.dropout_rate,
            concat=self.concat,
            device=self.device,
            usePE=self.usePE,
            useSI=self.useSI,
            useLSTM=useLSTM,
            dataset=self.dataset,
            alpha1=self.config.alpha1,
            alpha2=self.config.alpha2,
            useGRU=useGRU,
            graph_encoder_type=self.graph_encoder_type,
            use_time=self.use_time,
            date2vec_size=self.date2vec_size,
            metric_types=self.metric_types,
            use_metric_adapters=self.use_metric_adapters,
            cm_ftl_gcn_ablation=cm_ftl_gcn_ablation,
        ).to(self.device)
    def _infer_sequence_flags_from_state(self, state):
        if not any(key.startswith('smn.t2s_model.') for key in state):
            return False, False
        weight = state.get('smn.t2s_model.weight_ih_l0')
        if torch.is_tensor(weight):
            gate_dim = int(weight.size(0))
            if gate_dim == 3 * self.hidden_size:
                return False, True
            if gate_dim == 4 * self.hidden_size:
                return True, False
        return True, False
    @staticmethod
    def _load_compatible_state_dict(model, state, label):
        target_state = model.state_dict()
        compatible = {}
        skipped = []
        for key, value in state.items():
            if key not in target_state:
                skipped.append(key)
                continue
            if torch.is_tensor(value) and target_state[key].shape != value.shape:
                skipped.append(key)
                continue
            compatible[key] = value
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        logging.info(
            f'{label}: loaded compatible parameters={len(compatible)}, '
            f'skipped_incompatible_or_unexpected={len(skipped)}, '
            f'missing={len(missing)}, unexpected={len(unexpected)}'
        )
        if skipped:
            logging.info(f'{label}: first skipped keys={skipped[:10]}')
        return missing, unexpected, skipped
    def _load_teacher_bank(self):
        teachers = {}
        if self.rank_kd_weight <= 0:
            logging.info('Transfer KD weight is 0; skip loading teacher bank.')
            self.teachers = teachers
            return
        for metric in self.source_metrics:
            path = self.teacher_paths.get(metric) or self.teacher_checkpoint
            if path is None or not osp.exists(path):
                logging.warning(f'Teacher checkpoint missing for {metric}: {path}')
                continue
            state = torch.load(path, map_location=self.device)
            teacher_useLSTM, teacher_useGRU = self._infer_sequence_flags_from_state(state)
            logging.info(
                f'Build teacher for {metric} with checkpoint sequence flags: '
                f'useLSTM={teacher_useLSTM}, useGRU={teacher_useGRU}, '
                f'cm_ftl_gcn_ablation={self.teacher_cm_ftl_gcn_ablation}'
            )
            teacher = self._build_model(
                useLSTM=teacher_useLSTM,
                useGRU=teacher_useGRU,
                cm_ftl_gcn_ablation=self.teacher_cm_ftl_gcn_ablation,
            )
            self._load_compatible_state_dict(
                teacher, state, f'Teacher checkpoint ({metric})'
            )
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teachers[metric] = teacher
        if not teachers:
            raise RuntimeError(
                'No teacher checkpoints could be loaded. Check --teacher-exp-dir, '
                '--teacher-round, or --teacher-checkpoint. If you want pure supervised '
                'transfer, set --transfer-kd-weight 0.'
            )
        self.teachers = teachers
        logging.info(f'Loaded teachers: {list(self.teachers.keys())}')
    def _build_network_data(self, road_network, distance_to_anchor_node):
        graph_encoder_type = str(self.graph_encoder_type or "").lower()
        single_graph_encoders = {
            "simple_gcn",
            "continuity_gcn",
            "simple_rnn",
            "simple_transformer",
            "simple_gts",
            "simple_gat",
        }
        road_graph = (
            road_network[0]
            if graph_encoder_type in single_graph_encoders and isinstance(road_network, list)
            else road_network
        )
        network_data = [road_graph, distance_to_anchor_node]
        if graph_encoder_type == "continuity_gcn":
            base_graph = road_graph[0] if isinstance(road_graph, list) else road_graph
            mobility_graph = federated_data_utils.load_mobility_transition_graph(
                self.target_client_id,
                self.dataset,
                metric_type=self.target_metric,
                subset_ratio=self.target_data_ratio,
                subset_seed=self.target_subset_seed,
            ).to(self.device)
            mobility_graph.x = base_graph.x
            network_data.append(mobility_graph)
            logging.info(
                f'Transfer client {self.target_client_id} - '
                f'mobility transition graph enabled for {self.target_metric}'
            )
        return network_data
    def _forward_with_metric(self, net, network_data, data, coor, lengths, metric_type):
        return net(network_data, data, coor, seq_lengths=lengths, metric_type=metric_type)
    def _set_trainable_params(self, model, freeze_backbone=False):
        if not freeze_backbone:
            for param in model.parameters():
                param.requires_grad = True
            return
        target_prefix = f'metric_adapters.{self.target_metric}.'
        trainable_count = 0
        for name, param in model.named_parameters():
            is_target_adapter = name.startswith(target_prefix)
            param.requires_grad = is_target_adapter
            trainable_count += int(is_target_adapter)
        if trainable_count == 0:
            logging.warning(
                f'No target adapter parameters found for {self.target_metric}; '
                'falling back to full transfer fine-tuning.'
            )
            for param in model.parameters():
                param.requires_grad = True
    def _build_optimizer_scheduler(self, model):
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.learning_rate,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[15, 30, 45, 60, 75, 90, 115], gamma=0.2
        )
        return optimizer, scheduler
    def train(self, load_model=None):
        self._load_teacher_bank()
        student = self._build_model()
        if load_model is not None and osp.exists(load_model):
            missing, unexpected, skipped = self._load_compatible_state_dict(
                student,
                torch.load(load_model, map_location=self.device),
                'Transfer student initialization',
            )
            logging.info(
                f'Initialized transfer student from {load_model}; '
                f'missing={len(missing)}, unexpected={len(unexpected)}, '
                f'skipped={len(skipped)}'
            )
        self._set_trainable_params(student, freeze_backbone=self.freeze_backbone_epochs > 0)
        optimizer, scheduler = self._build_optimizer_scheduler(student)
        logging.info(
            f'Transfer target client={self.target_client_id}, '
            f'target metric={self.target_metric}, source metrics={self.source_metrics}'
        )
        logging.info(
            f'Transfer lr={self.learning_rate}, kd_weight={self.rank_kd_weight}, '
            f'hard_weight={self.hard_loss_weight}, freeze_backbone_epochs={self.freeze_backbone_epochs}, '
            f'early_stop={self.early_stop}, transfer_loss={self.transfer_loss}, '
            f'target_rank_weight={self.target_rank_weight}, margin_weight={self.margin_weight}, '
            f'listwise_kd={self.use_listwise_kd}, '
            f'cm_ftl_gcn_ablation={self.cm_ftl_gcn_ablation}, '
            f'target_data_ratio={self.target_data_ratio}, '
            f'target_eval_data_ratio={self.target_eval_data_ratio}, '
            f'target_subset_seed={self.target_subset_seed}'
        )
        target_loader = federated_data_utils.federated_train_data_loader(
            client_id=self.target_client_id,
            batchsize=self.train_batch,
            metric_type=self.target_metric,
            subset_ratio=self.target_data_ratio,
            subset_seed=self.target_subset_seed,
            return_listwise_candidates=self.use_listwise_kd,
        )
        target_vali_loader, target_vali_len = federated_data_utils.federated_vali_data_loader(
            client_id=self.target_client_id,
            batchsize=self.train_batch,
            metric_type=self.target_metric,
            subset_ratio=self.target_eval_data_ratio,
            subset_seed=self.target_subset_seed,
        )
        if self.use_metric_adapters:
            hard_loss_fn = ImprovedSpaLossFun(self.train_batch, self.target_metric).to(self.device)
        else:
            hard_loss_fn = SpaLossFun(self.train_batch, self.target_metric).to(self.device)
        road_network = spatial_data_utils.load_neighbor(self.dataset, self.config.num_knn) if self.useSI else spatial_data_utils.load_netowrk(self.dataset).to(self.device)
        if self.useSI:
            road_network = [item.to(self.device) for item in road_network]
        distance_to_anchor_node = federated_data_utils.load_region_node(
            self.target_client_id, self.dataset
        ).to(self.device)
        network_data = self._build_network_data(road_network, distance_to_anchor_node)
        best_hr10 = 0.0
        best_epoch = 0
        best_metrics = {'hr10': 0, 'hr50': 0, 'r10@50': 0, 'r1@1': 0, 'r1@10': 0, 'r1@50': 0}
        epoch_results = []
        for epoch in range(self.epochs):
            if epoch == self.freeze_backbone_epochs and self.freeze_backbone_epochs > 0:
                self._set_trainable_params(student, freeze_backbone=False)
                optimizer, scheduler = self._build_optimizer_scheduler(student)
                logging.info(f'Unfroze full transfer model at epoch {epoch}')
            student.train()
            losses = []
            _cuda_sync(self.device)
            start = time.time()
            for batch in tqdm(target_loader, desc=f'Transfer {self.target_metric}'):
                optimizer.zero_grad()
                listwise_batch = None
                if self.use_listwise_kd:
                    listwise_batch = batch[11:]
                    batch = batch[:11]
                (data, coor, data_pos, coor_pos, data_neg, coor_neg,
                 data_pos_dis, data_neg_dis,
                 data_length, pos_length, neg_length) = batch
                anchor = self._forward_with_metric(student, network_data, data, coor, data_length, self.target_metric)
                positive = self._forward_with_metric(student, network_data, data_pos, coor_pos, pos_length, self.target_metric)
                negative = self._forward_with_metric(student, network_data, data_neg, coor_neg, neg_length, self.target_metric)
                hard_loss = hard_loss_fn(anchor, positive, negative, data_pos_dis, data_neg_dis, self.device)
                student_candidates = torch.stack([
                    torch.nn.functional.normalize(positive, p=2, dim=-1),
                    torch.nn.functional.normalize(negative, p=2, dim=-1),
                ], dim=1)
                student_anchor = torch.nn.functional.normalize(
                    anchor, p=2, dim=-1
                )
                student_scores = pairwise_candidate_distance(student_anchor, student_candidates)
                target_distances = torch.stack(
                    [data_pos_dis.float(), data_neg_dis.float()], dim=1
                ).to(self.device)
                target_rank_loss = target_distance_relaxed_ranking_loss(
                    student_scores,
                    target_distances,
                    temperature=self.temperature,
                    normalize_target=True,
                )
                margin_loss = positive_negative_margin_loss(student_scores, margin=0.05)
                list_student_scores = None
                list_target_distances = None
                if self.use_listwise_kd and listwise_batch:
                    (list_anchor, list_anchor_coor, list_candidate, list_candidate_coor,
                     list_candidate_dis, list_anchor_length, list_candidate_length) = listwise_batch
                    list_candidate_count = list_candidate_dis.size(1)
                    list_anchor_output = self._forward_with_metric(
                        student, network_data, list_anchor, list_anchor_coor,
                        list_anchor_length, self.target_metric
                    )
                    list_candidate_output = self._forward_with_metric(
                        student, network_data, list_candidate, list_candidate_coor,
                        list_candidate_length, self.target_metric
                    )
                    list_anchor_emb = torch.nn.functional.normalize(
                        list_anchor_output,
                        p=2, dim=-1
                    )
                    list_candidate_emb = torch.nn.functional.normalize(
                        list_candidate_output,
                        p=2, dim=-1
                    ).view(list_anchor_emb.size(0), list_candidate_count, -1)
                    list_student_scores = pairwise_candidate_distance(
                        list_anchor_emb, list_candidate_emb
                    )
                    list_target_distances = list_candidate_dis.to(self.device).float()
                    target_rank_loss = target_distance_relaxed_ranking_loss(
                        list_student_scores,
                        list_target_distances,
                        temperature=self.temperature,
                        normalize_target=True,
                    )
                rank_kd_loss = 0.0
                if self.rank_kd_weight > 0 and self.teachers:
                    teacher_score_list = []
                    with torch.no_grad():
                        for metric, teacher in self.teachers.items():
                            if self.use_listwise_kd and list_student_scores is not None:
                                t_anchor = self._forward_with_metric(
                                    teacher, network_data, list_anchor, list_anchor_coor,
                                    list_anchor_length, metric
                                )
                                t_candidate = self._forward_with_metric(
                                    teacher, network_data, list_candidate, list_candidate_coor,
                                    list_candidate_length, metric
                                )
                                teacher_anchor = torch.nn.functional.normalize(
                                    t_anchor,
                                    p=2, dim=-1
                                )
                                teacher_candidates = torch.nn.functional.normalize(
                                    t_candidate,
                                    p=2, dim=-1
                                ).view(teacher_anchor.size(0), list_candidate_count, -1)
                                teacher_score_list.append(
                                    pairwise_candidate_distance(teacher_anchor, teacher_candidates)
                                )
                            else:
                                t_anchor = self._forward_with_metric(teacher, network_data, data, coor, data_length, metric)
                                t_positive = self._forward_with_metric(teacher, network_data, data_pos, coor_pos, pos_length, metric)
                                t_negative = self._forward_with_metric(teacher, network_data, data_neg, coor_neg, neg_length, metric)
                                teacher_candidates = torch.stack([
                                    torch.nn.functional.normalize(t_positive, p=2, dim=-1),
                                    torch.nn.functional.normalize(t_negative, p=2, dim=-1),
                                ], dim=1)
                                teacher_anchor = torch.nn.functional.normalize(
                                    t_anchor, p=2, dim=-1
                                )
                                teacher_score_list.append(pairwise_candidate_distance(teacher_anchor, teacher_candidates))
                    teacher_scores = torch.stack(teacher_score_list, dim=1)
                    if self.use_listwise_kd and list_target_distances is not None:
                        teacher_weights = teacher_confidence_from_target_ranking(
                            teacher_scores,
                            list_target_distances,
                            topk=self.listwise_confidence_topk,
                            temperature=0.5,
                        )
                        rank_student_scores = list_student_scores
                    else:
                        teacher_weights = teacher_confidence_from_target_order(teacher_scores, temperature=0.5)
                        rank_student_scores = student_scores
                    rank_kd_loss = confidence_aware_relaxed_ranking_loss(
                        rank_student_scores, teacher_scores, teacher_weights=teacher_weights, temperature=self.temperature
                    )
                if self.transfer_loss == 'triplet':
                    supervised_loss = self.hard_loss_weight * hard_loss
                elif self.transfer_loss == 'tmlkd':
                    supervised_loss = (
                        self.target_rank_weight * target_rank_loss
                        + self.margin_weight * margin_loss
                    )
                elif self.transfer_loss == 'mixed':
                    supervised_loss = (
                        self.hard_loss_weight * hard_loss
                        + self.target_rank_weight * target_rank_loss
                        + self.margin_weight * margin_loss
                    )
                else:
                    raise ValueError(
                        f"Unknown transfer_loss '{self.transfer_loss}'. "
                        "Choose from: triplet, tmlkd, mixed."
                    )
                total_loss = supervised_loss + self.rank_kd_weight * rank_kd_loss
                losses.append(float(total_loss.mean().item() if hasattr(total_loss, 'mean') else total_loss.item()))
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                optimizer.step()
            _cuda_sync(self.device)
            scheduler.step()
            epoch_loss = float(np.mean(losses))
            training_time = time.time() - start
            epoch_time = training_time
            validation_time = None
            inference_time_ms = None
            logging.info(
                f'Transfer epoch {epoch}: loss={epoch_loss:.4f}, '
                f'train_time={training_time:.2f}s'
            )
            if target_vali_loader is not None:
                student.eval()
                with torch.no_grad():
                    _cuda_sync(self.device)
                    start_vali = time.time()
                    if self.useLSTM or self.useGRU:
                        vali_embedding = torch.zeros((target_vali_len, self.hidden_size * 2), device=self.device)
                    else:
                        vali_embedding = torch.zeros((target_vali_len, self.hidden_size), device=self.device)
                    vali_label = torch.zeros((target_vali_len, 50), dtype=torch.long)
                    for batch in tqdm(target_vali_loader, desc=f'Transfer Vali {self.target_metric}'):
                        (data, coor, label, data_length, idx) = batch
                        output = student(network_data, data, coor, seq_lengths=data_length, metric_type=self.target_metric)
                        emb = output
                        vali_embedding[idx] = emb
                        vali_label[idx] = label
                    acc = test_method.test_spa_model(vali_embedding, vali_label, self.device).mean(axis=0)
                    _cuda_sync(self.device)
                    validation_time = time.time() - start_vali
                    inference_time_ms = validation_time * 1000 / max(target_vali_len, 1)
                    metrics = self._metrics_from_acc(acc)
                    epoch_results.append({
                        'epoch': epoch,
                        'loss': epoch_loss,
                        'epoch_time': epoch_time,
                        'training_time_s': training_time,
                        'validation_time_s': validation_time,
                        'inference_time_ms_per_sample': inference_time_ms,
                        **metrics,
                    })
                    logging.info(
                        f"Transfer epoch {epoch} metrics: "
                        f"HR10={metrics['hr10']:.4f}, HR50={metrics['hr50']:.4f}, "
                        f"R10@50={metrics['r10@50']:.4f}, R1@1={metrics['r1@1']:.4f}, "
                        f"R1@10={metrics['r1@10']:.4f}, R1@50={metrics['r1@50']:.4f}, "
                        f"vali_time={validation_time:.2f}s, "
                        f"inference={inference_time_ms:.2f}ms/sample"
                    )
                    if metrics['hr10'] > best_hr10:
                        best_hr10 = metrics['hr10']
                        best_epoch = epoch
                        best_metrics = metrics
                        torch.save(student.state_dict(), osp.join(self.save_folder, 'best_model.pt'))
                        logging.info(
                            f"New best transfer epoch: {best_epoch}, "
                            f"HR10={best_metrics['hr10']:.4f}, HR50={best_metrics['hr50']:.4f}, "
                            f"R10@50={best_metrics['r10@50']:.4f}, R1@1={best_metrics['r1@1']:.4f}, "
                            f"R1@10={best_metrics['r1@10']:.4f}, R1@50={best_metrics['r1@50']:.4f}"
                        )
                    elif self.early_stop is not None and epoch - best_epoch >= self.early_stop:
                        logging.info(
                            f'Transfer early stopping at epoch {epoch}; '
                            f'best_epoch={best_epoch}, best_hr10={best_hr10:.4f}'
                        )
                        break
        torch.save(student.state_dict(), osp.join(self.save_folder, 'last_model.pt'))
        if epoch_results:
            self._save_transfer_results(epoch_results, best_epoch, best_metrics)
            logging.info(f'Transfer results saved to {self.results_csv_path}')
            logging.info(f'Transfer results saved to {self.results_json_path}')
        logging.info(
            f"Transfer training finished. Best epoch={best_epoch}, "
            f"HR10={best_metrics['hr10']:.4f}, HR50={best_metrics['hr50']:.4f}, "
            f"R10@50={best_metrics['r10@50']:.4f}, R1@1={best_metrics['r1@1']:.4f}, "
            f"R1@10={best_metrics['r1@10']:.4f}, R1@50={best_metrics['r1@50']:.4f}"
        )
        return osp.join(self.save_folder, 'best_model.pt')
