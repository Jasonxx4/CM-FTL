import argparse
import datetime
import logging
import os
import os.path as osp
import torch
from federated_aggregation import run_federated_learning, test_only
from federated_trainer import FederatedTrainer
from setting import SetParameter
from transfer_trainer import TransferTrainer
DEFAULT_METRICS = ["TP", "DITA", "LCRS", "NetDTW", "discret_frechet"]
def setup_logger(log_path=None):
    handlers = [logging.StreamHandler()]
    if log_path is not None:
        os.makedirs(osp.dirname(log_path), exist_ok=True)
        handlers.insert(0, logging.FileHandler(log_path))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )
def split_csv(value):
    if value is None or str(value).strip() == "":
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]
def parse_client_ids(value):
    if value is None or str(value).strip() == "":
        return None
    client_ids = []
    for item in split_csv(value):
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Invalid client range '{item}': end < start.")
            client_ids.extend(range(start, end + 1))
        else:
            client_ids.append(int(item))
    return list(dict.fromkeys(client_ids))
def parse_teacher_paths(value):
    teacher_paths = {}
    for item in split_csv(value):
        if "=" not in item:
            raise ValueError(
                f"Invalid teacher path item '{item}'. Use METRIC=CHECKPOINT_PATH."
            )
        metric, path = item.split("=", 1)
        teacher_paths[metric.strip()] = path.strip()
    return teacher_paths
def latest_global_checkpoint(dataset, exp_dir):
    model_dir = osp.join("saved_models", dataset, exp_dir, "global_model")
    if not osp.isdir(model_dir):
        return None
    candidates = []
    for filename in os.listdir(model_dir):
        if not filename.startswith("global_round_") or not filename.endswith(".pt"):
            continue
        try:
            round_num = int(filename.replace("global_round_", "").replace(".pt", ""))
        except ValueError:
            continue
        candidates.append((round_num, osp.join(model_dir, filename)))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]
def resolve_teacher_checkpoint(config, args, aggregator=None):
    if args.teacher_checkpoint:
        return args.teacher_checkpoint
    exp_dir = args.teacher_exp_dir or args.exp_dir
    if aggregator is not None:
        exp_dir = aggregator.experiment_dir
    if not exp_dir:
        return None
    if args.teacher_round >= 0:
        return osp.join(
            "saved_models",
            str(config.dataset),
            exp_dir,
            "global_model",
            f"global_round_{args.teacher_round}.pt",
        )
    return latest_global_checkpoint(str(config.dataset), exp_dir)
def apply_common_config(config, args):
    if args.dataset:
        config.dataset = args.dataset
    if args.distance_type:
        config.distance_type = args.distance_type
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.cuda is not None:
        config.cuda = str(args.cuda)
        config.device = torch.device(
            "cuda:" + str(config.cuda) if torch.cuda.is_available() else "cpu"
        )
    if args.local_baseline:
        config.local_baseline = args.local_baseline
        config.gtraj["baseline"] = args.local_baseline
    if args.graph_encoder_type:
        config.gtraj["graph_encoder_type"] = args.graph_encoder_type
    source_metrics = split_csv(args.source_metrics)
    metric_types = split_csv(args.metric_types) or source_metrics
    if args.multi_metric and not metric_types:
        metric_types = DEFAULT_METRICS
    if not metric_types:
        metric_types = [str(config.distance_type)]
    config.gtraj["use_metric_adapters"] = bool(args.metric_adapters or args.multi_metric)
    config.gtraj["use_multi_metric_training"] = bool(args.multi_metric)
    config.gtraj["metric_types"] = metric_types
    config.metric_types = list(dict.fromkeys([str(m) for m in metric_types]))
    config.use_metric_adapters = config.gtraj["use_metric_adapters"]
    config.use_multi_metric_training = config.gtraj["use_multi_metric_training"]
    if args.target_metric:
        config.transfer_target_metric = args.target_metric
    if source_metrics:
        config.transfer_source_metrics = source_metrics
    else:
        config.transfer_source_metrics = config.metric_types
    config.transfer_target_client_id = args.target_client_id
    config.transfer_epochs = args.transfer_epochs
    config.transfer_learning_rate = args.transfer_lr
    config.transfer_freeze_backbone_epochs = args.transfer_freeze_backbone_epochs
    config.transfer_early_stop = args.transfer_early_stop
    config.transfer_loss = args.transfer_loss
    config.transfer_target_rank_weight = args.transfer_target_rank_weight
    config.transfer_margin_weight = args.transfer_margin_weight
    config.transfer_hard_loss_weight = args.transfer_hard_weight
    config.transfer_rank_kd_weight = args.transfer_kd_weight
    config.transfer_repr_kd_weight = args.transfer_repr_weight
    config.transfer_temperature = args.transfer_temperature
    config.transfer_listwise_kd = args.transfer_listwise_kd
    config.transfer_listwise_confidence_topk = args.transfer_listwise_confidence_topk
    transfer_train_ratio = (
        args.target_train_data_ratio
        if args.target_train_data_ratio is not None
        else args.target_data_ratio
    )
    transfer_eval_ratio = (
        args.target_eval_data_ratio
        if args.target_eval_data_ratio is not None
        else args.target_data_ratio
    )
    config.transfer_target_data_ratio = transfer_train_ratio
    config.transfer_target_eval_data_ratio = transfer_eval_ratio
    config.transfer_target_subset_seed = args.target_subset_seed
    config.transfer_experiment_dir = args.exp_dir
    config.local_data_ratio = args.federated_data_ratio
    config.local_eval_data_ratio = args.federated_eval_data_ratio
    config.local_subset_seed = args.target_subset_seed
    return config
def validate_client_data(config, client_id, metric_type):
    client_dir = osp.join("data", str(config.dataset), f"client_{client_id}")
    st_traj_dir = osp.join(client_dir, "st_traj")
    similarity_dir = osp.join(client_dir, str(metric_type))
    if not osp.isdir(st_traj_dir):
        raise FileNotFoundError(
            f"Client trajectory split not found: {st_traj_dir}. "
            "Run federated_split.py first."
        )
    if not osp.isdir(similarity_dir):
        raise FileNotFoundError(
            f"Client similarity data not found: {similarity_dir}. "
            "Run federated_spatial_similarity.py for this metric first."
        )
def run_local_stage(config, args):
    if args.client_id < 0 or args.client_id >= args.num_clients:
        raise ValueError(
            f"Invalid client_id {args.client_id}; expected [0, {args.num_clients - 1}]."
        )
    validate_client_data(config, args.client_id, config.distance_type)
    trainer = FederatedTrainer(config, args.client_id, experiment_dir=args.exp_dir)
    return trainer.Spa_train(
        use_kd=args.use_kd,
        kd_alpha=args.kd_alpha,
        kd_temperature=args.kd_temperature,
    )
def run_federated_stage(config, args):
    client_ids = parse_client_ids(args.client_ids)
    if client_ids:
        invalid = [cid for cid in client_ids if cid < 0 or cid >= args.num_clients]
        if invalid:
            raise ValueError(
                f"Invalid client IDs {invalid}; expected IDs in [0, {args.num_clients - 1}]."
            )
    return run_federated_learning(
        num_rounds=args.rounds,
        clients_per_round=args.clients,
        client_ids=client_ids,
        epochs_per_round=args.epochs,
        test_after_training=args.test,
        use_cpu=args.cpu,
        test_round=args.test_round,
        experiment_dir=args.exp_dir,
        use_kd=args.use_kd,
        kd_alpha=args.kd_alpha,
        kd_temperature=args.kd_temperature,
        config=config,
    )
def run_transfer_stage(config, args, aggregator=None):
    source_metrics = split_csv(args.source_metrics) or getattr(
        config, "transfer_source_metrics", None
    )
    source_metrics = source_metrics or config.metric_types
    target_metric = args.target_metric or getattr(
        config, "transfer_target_metric", config.distance_type
    )
    validate_client_data(config, args.target_client_id, target_metric)
    teacher_paths = parse_teacher_paths(args.teacher_paths)
    teacher_checkpoint = resolve_teacher_checkpoint(config, args, aggregator=aggregator)
    if teacher_checkpoint is not None:
        config.transfer_teacher_checkpoint = teacher_checkpoint
        logging.info(f"Using shared teacher checkpoint: {teacher_checkpoint}")
    if teacher_paths:
        logging.info(f"Using metric-specific teacher checkpoints: {teacher_paths}")
    student_init = args.student_init
    if student_init is None and teacher_checkpoint is not None and not args.random_student_init:
        student_init = teacher_checkpoint
        logging.info(f"Initializing transfer student from teacher checkpoint: {student_init}")
    elif args.random_student_init:
        logging.info("Transfer student uses random initialization.")
    trainer = TransferTrainer(
        config,
        source_metrics=source_metrics,
        target_metric=target_metric,
        teacher_paths=teacher_paths,
        target_client_id=args.target_client_id,
    )
    if args.transfer_epochs is not None:
        trainer.epochs = args.transfer_epochs
        logging.info(f"Transfer epochs overridden by CLI: {trainer.epochs}")
    return trainer.train(load_model=student_init)
def build_parser():
    parser = argparse.ArgumentParser(
        description="Unified federated TMLKD entrypoint"
    )
    parser.add_argument(
        "--stage",
        choices=["local", "federated", "transfer", "full", "test"],
        default=None,
        help=(
            "local: train one client; federated: FedAvg training; "
            "transfer: teacher-bank distillation; full: federated then transfer."
        ),
    )
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--distance-type", type=str, default=None)
    parser.add_argument("--client_id", type=int, default=0, help="Client ID for local training")
    parser.add_argument("--num_clients", type=int, default=20)
    parser.add_argument("--cuda", type=str, default=None)
    parser.add_argument(
        "--local-baseline",
        type=str,
        default=None,
        help="Human-readable local method name, e.g. spgmt, st2vec, gts, t3s, cm-ftl.",
    )
    parser.add_argument(
        "--graph-encoder-type",
        type=str,
        default=None,
        help=(
            "Spatial encoder used by GraphTrajSimEncoder: knn_gnn, simple_gcn, "
            "continuity_gcn, simple_rnn, simple_transformer, simple_gts, simple_gat."
        ),
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument(
        "--client-ids",
        type=str,
        default=None,
        help="Explicit federated client IDs, e.g. '1-19' or '1,2,5'. Overrides --clients.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--transfer-epochs",
        type=int,
        default=None,
        help="Number of epochs for transfer-stage student training.",
    )
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--test-round", type=int, default=-1)
    parser.add_argument("--test-only", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--mode", choices=["global", "local"], default="global")
    parser.add_argument("--exp-dir", type=str, default=None)
    parser.add_argument("--metric-adapters", action="store_true")
    parser.add_argument("--multi-metric", action="store_true")
    parser.add_argument(
        "--metric-types",
        type=str,
        default=None,
        help="Comma-separated metrics used by metric adapters.",
    )
    parser.add_argument("--use-kd", action="store_true")
    parser.add_argument("--kd-alpha", type=float, default=0.2)
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument(
        "--source-metrics",
        type=str,
        default=None,
        help="Comma-separated source teacher metrics, e.g. TP,DITA,LCRS.",
    )
    parser.add_argument("--target-metric", type=str, default=None)
    parser.add_argument("--target-client-id", type=int, default=0)
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        default=None,
        help="One shared teacher checkpoint, usually a federated global_round_*.pt.",
    )
    parser.add_argument(
        "--teacher-paths",
        type=str,
        default=None,
        help="Metric-specific checkpoints, e.g. TP=path1,DITA=path2.",
    )
    parser.add_argument("--teacher-exp-dir", type=str, default=None)
    parser.add_argument("--teacher-round", type=int, default=-1)
    parser.add_argument("--student-init", type=str, default=None)
    parser.add_argument(
        "--random-student-init",
        action="store_true",
        help="Do not initialize transfer student from the federated teacher checkpoint.",
    )
    parser.add_argument(
        "--transfer-lr",
        type=float,
        default=None,
        help="Learning rate used only in transfer-stage student training.",
    )
    parser.add_argument(
        "--transfer-freeze-backbone-epochs",
        type=int,
        default=0,
        help="Freeze non-target-adapter parameters for the first N transfer epochs.",
    )
    parser.add_argument(
        "--transfer-early-stop",
        type=int,
        default=None,
        help="Early stop patience for transfer training, measured in epochs.",
    )
    parser.add_argument(
        "--transfer-loss",
        choices=["triplet", "tmlkd", "mixed"],
        default="mixed",
        help="Transfer supervised loss: old triplet loss, TMLKD-style target ranking, or both.",
    )
    parser.add_argument(
        "--transfer-target-rank-weight",
        type=float,
        default=1.0,
        help="Weight of target-metric soft ranking loss in transfer.",
    )
    parser.add_argument(
        "--transfer-margin-weight",
        type=float,
        default=0.1,
        help="Weight of positive-negative margin loss in transfer.",
    )
    parser.add_argument("--transfer-hard-weight", type=float, default=1.0)
    parser.add_argument("--transfer-kd-weight", type=float, default=0.2)
    parser.add_argument("--transfer-repr-weight", type=float, default=0.0)
    parser.add_argument("--transfer-temperature", type=float, default=2.0)
    parser.add_argument(
        "--transfer-listwise-kd",
        action="store_true",
        help=(
            "Use per-anchor list-wise candidates for target ranking/KD and "
            "nDCG/Recall teacher confidence."
        ),
    )
    parser.add_argument(
        "--transfer-listwise-confidence-topk",
        type=int,
        default=0,
        help="Top-k used by list-wise nDCG/Recall confidence; 0 uses half of the candidate list.",
    )
    parser.add_argument(
        "--target-data-ratio",
        type=float,
        default=1.0,
        help=(
            "Backward-compatible target client train/eval ratio. Prefer "
            "--target-train-data-ratio and --target-eval-data-ratio."
        ),
    )
    parser.add_argument(
        "--target-train-data-ratio",
        type=float,
        default=None,
        help="Ratio of target-client train trajectories used in transfer.",
    )
    parser.add_argument(
        "--target-eval-data-ratio",
        type=float,
        default=None,
        help="Ratio of target-client validation/test trajectories used in transfer.",
    )
    parser.add_argument(
        "--federated-data-ratio",
        type=float,
        default=1.0,
        help="Ratio of each federated source client's local train trajectories.",
    )
    parser.add_argument(
        "--federated-eval-data-ratio",
        type=float,
        default=1.0,
        help="Ratio of each federated source client's validation/test trajectories.",
    )
    parser.add_argument(
        "--target-subset-seed",
        type=int,
        default=1933,
        help="Random seed for selected client train/test trajectory sub-sampling.",
    )
    return parser
def print_usage():
    print(
        """
Federated TMLKD entrypoint
==========================
Single-client local training:
  python federated_main.py --stage local --client_id 0
Federated multi-metric backbone training:
  python federated_main.py --stage federated --rounds 20 --clients 10 --epochs 1 \\
    --multi-metric --metric-adapters --metric-types TP,DITA,LCRS,NetDTW
Transfer to an unseen metric on a target client:
  python federated_main.py --stage transfer --target-client-id 0 --target-metric discret_frechet \\
    --source-metrics TP,DITA,LCRS,NetDTW --teacher-exp-dir TP_YYYYMMDD_HHMMSS \\
    --multi-metric --metric-adapters
Federated training followed by transfer:
  python federated_main.py --stage full --rounds 20 --clients 10 --epochs 1 \\
    --multi-metric --metric-adapters --source-metrics TP,DITA,LCRS,NetDTW \\
    --target-client-id 0 --target-metric discret_frechet --transfer-epochs 10
"""
    )
def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.stage is None:
        if args.test_only is not None:
            args.stage = "test"
        else:
            args.stage = "local"
    config = apply_common_config(SetParameter(), args)
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_stage = args.stage
    log_dir = osp.join("log", str(config.dataset), "federated", log_stage)
    log_path = osp.join(log_dir, f"{str(config.distance_type)}_{current_time}.log")
    setup_logger(log_path)
    logging.info("=" * 60)
    logging.info(f"Federated TMLKD stage: {args.stage}")
    logging.info(f"Dataset: {config.dataset}")
    logging.info(f"Distance type: {config.distance_type}")
    logging.info(f"Metric adapters: {config.use_metric_adapters}")
    logging.info(f"Multi-metric training: {config.use_multi_metric_training}")
    logging.info(f"Metric types: {config.metric_types}")
    logging.info(f"Log path: {log_path}")
    if args.stage == "test":
        round_num = args.test_only if args.test_only is not None else args.test_round
        if round_num < 0:
            raise ValueError("--stage test requires --test-only ROUND or --test-round ROUND")
        test_only(
            round_num=round_num,
            clients_per_round=args.clients,
            use_cpu=args.cpu,
            test_mode=args.mode,
            experiment_dir=args.exp_dir,
        )
        return
    if args.stage == "local":
        run_local_stage(config, args)
    elif args.stage == "federated":
        run_federated_stage(config, args)
    elif args.stage == "transfer":
        run_transfer_stage(config, args)
    elif args.stage == "full":
        aggregator = run_federated_stage(config, args)
        run_transfer_stage(config, args, aggregator=aggregator)
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")
if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        print_usage()
    else:
        main()
