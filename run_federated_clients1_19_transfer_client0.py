import datetime
import subprocess
import sys
DATASET = "porto"
LOCAL_METHOD = "f_tsl"
LOCAL_METHOD_TO_ENCODER = {
    "spgmt": "knn_gnn",
    "st2vec": "simple_gcn",
    "gts": "simple_gts",
    "t3s": "simple_transformer",
    "cm-ftl": "continuity_gcn",
    "crosssim": "simple_gat",
    "f_tsl": "simple_rnn",
}
MULTI_METRIC = True
FEDERATED_METRICS = "TP, LCRS, discret_frechet"
TARGET_METRIC = "DITA"
CUDA = "9"
FEDERATED_CLIENT_IDS = "1-19"
TARGET_CLIENT_ID = 0
ROUNDS = 100
LOCAL_EPOCHS_PER_ROUND = 1
TRANSFER_EPOCHS = 50
TRANSFER_KD_WEIGHT = 0.2
TRANSFER_TEMPERATURE = 2.0
TRANSFER_LOSS = "mixed"
TRANSFER_LISTWISE_KD = False
TRANSFER_LISTWISE_CONFIDENCE_TOPK = 0
FEDERATED_DATA_RATIO = 1.0
FEDERATED_EVAL_DATA_RATIO = 1.0
TARGET_TRAIN_DATA_RATIO = 0.1
TARGET_EVAL_DATA_RATIO = 1.0
TARGET_SUBSET_SEED = 1933
TEST_FEDERATED_TEACHER = False
def main():
    if LOCAL_METHOD not in LOCAL_METHOD_TO_ENCODER:
        raise ValueError(
            f"Unsupported LOCAL_METHOD '{LOCAL_METHOD}'. "
            f"Choose from: {list(LOCAL_METHOD_TO_ENCODER.keys())}"
        )
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    primary_federated_metric = FEDERATED_METRICS.split(",")[0].strip()
    metric_tag = FEDERATED_METRICS.replace(",", "_").replace("-", "_")
    method_tag = LOCAL_METHOD.replace("-", "_")
    exp_dir = (
        f"{method_tag}_fed_{metric_tag}_clients{FEDERATED_CLIENT_IDS.replace('-', '_')}"
        f"_to_client{TARGET_CLIENT_ID}_{TARGET_METRIC}_{timestamp}"
    )
    cmd = [
        sys.executable,
        "federated_main.py",
        "--stage",
        "full",
        "--dataset",
        DATASET,
        "--local-baseline",
        LOCAL_METHOD,
        "--graph-encoder-type",
        LOCAL_METHOD_TO_ENCODER[LOCAL_METHOD],
        "--distance-type",
        primary_federated_metric,
        "--metric-adapters",
        "--metric-types",
        FEDERATED_METRICS,
        "--cuda",
        str(CUDA),
        "--rounds",
        str(ROUNDS),
        "--client-ids",
        FEDERATED_CLIENT_IDS,
        "--epochs",
        str(LOCAL_EPOCHS_PER_ROUND),
        "--target-client-id",
        str(TARGET_CLIENT_ID),
        "--target-metric",
        TARGET_METRIC,
        "--source-metrics",
        FEDERATED_METRICS,
        "--transfer-epochs",
        str(TRANSFER_EPOCHS),
        "--transfer-kd-weight",
        str(TRANSFER_KD_WEIGHT),
        "--transfer-temperature",
        str(TRANSFER_TEMPERATURE),
        "--transfer-loss",
        TRANSFER_LOSS,
        "--federated-data-ratio",
        str(FEDERATED_DATA_RATIO),
        "--federated-eval-data-ratio",
        str(FEDERATED_EVAL_DATA_RATIO),
        "--target-train-data-ratio",
        str(TARGET_TRAIN_DATA_RATIO),
        "--target-eval-data-ratio",
        str(TARGET_EVAL_DATA_RATIO),
        "--target-subset-seed",
        str(TARGET_SUBSET_SEED),
        "--exp-dir",
        exp_dir,
    ]
    if TRANSFER_LISTWISE_KD:
        cmd.append("--transfer-listwise-kd")
        cmd.extend([
            "--transfer-listwise-confidence-topk",
            str(TRANSFER_LISTWISE_CONFIDENCE_TOPK),
        ])
    if MULTI_METRIC:
        cmd.append("--multi-metric")
    if TEST_FEDERATED_TEACHER:
        cmd.append("--test")
    print("Running:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
if __name__ == "__main__":
    main()
