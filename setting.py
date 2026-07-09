import logging
import os.path as osp
import torch
import os
class SetParameter:
    def __init__(self):
        self.dataset = 'beijing'
        self.distance_type = 'TP'
        if self.dataset == 'tdrive':
            self.dataset_size = 30000
            self.train_set_size = 10000
            self.test_set_size = 30000
        elif self.dataset == 'beijing' or self.dataset == 'porto':
            self.dataset_size = 50000
            self.train_set_size = 15000
            self.vali_set_size = 20000
            self.test_set_size = 50000
        self.kseg = 5
        self.pos_num = 10
        self.node_file = osp.join('dataset', self.dataset, 'node.csv')
        self.edge_file = osp.join('dataset', self.dataset, 'edge_weight.csv')
        self.traj_file = osp.join('dataset', self.dataset, 'matching_result.pt')
        self.tdrive_traj_file = osp.join('dataset', self.dataset, 'matching_result.csv')
        self.tdrive_time_file = osp.join('dataset', self.dataset, 'time_drop_list.csv')
        self.data_file = osp.join('data', self.dataset, 'st_traj')
        self.shuffle_node_file = osp.join(self.data_file, 'shuffle_node_list.npy')
        self.shuffle_coor_file = osp.join(self.data_file, 'shuffle_coor_list.npy')
        self.shuffle_kseg_file = osp.join(self.data_file, 'shuffle_kseg_list.npy')
        self.shuffle_index_file = osp.join(self.data_file, 'shuffle_index_list.npy')
        self.shuffle_time_file = osp.join(self.data_file, 'shuffle_time_list.npy')
        self.shuffle_d2vec_file = osp.join(self.data_file, 'shuffle_d2vec_list.npy')
        self.spatial_train_set = osp.join('ground_truth', self.dataset, self.distance_type, 'spatial_train_set.npz')
        self.spatial_vali_set = osp.join('ground_truth', self.dataset, self.distance_type, 'spatial_vali_set.npz')
        self.spatial_test_set = osp.join('ground_truth', self.dataset, self.distance_type, 'spatial_test_set.npz')
        self.spatial_long_test_set = osp.join('ground_truth', self.dataset,
                                              self.distance_type, 'spatial_long_test_set.npz')
        self.spatial_num_test_set = osp.join('ground_truth', self.dataset,
                                             self.distance_type, 'spatial_num_test_set.npz')
        self.pointnum = {
            'beijing': 113000,
            'porto': 129000,
            'tdrive': 75000
        }
        self.truenum = {
            'beijing': 112557,
            'porto': 128466,
            'tdrive': 74671
        }
        self.alpha1 = 0.75
        self.alpha2 = 0.25
        self.num_knn = 5
        self.save_folder = None
        self.feature_size = 64
        self.embedding_size = 64
        self.date2vec_size = 64
        self.hidden_size = 128
        self.num_layers = 1
        self.dropout_rate = 0
        self.learning_rate = 0.001
        self.concat = False
        self.epochs = 1
        self.early_stop = 75
        self.gtraj = {
            'train_batch': 20,
            'test_batch': 128,
            'usePE': True,
            'useSI': False,
            'useLSTM': True,
            'useGRU': False,
            'use_improved_loss': True,
            'triplet_margin': 0.5,
            'use_contrastive': False,
            'lambda_reg': 0.01,
            'use_time': False,
            'use_metric_adapters': False,
            'use_multi_metric_training': False,
            'metric_types': None,
        }
        self.transfer_target_client_id = 0
        self.transfer_source_metrics = None
        self.transfer_target_metric = self.distance_type
        self.transfer_teacher_checkpoint = None
        self.transfer_teacher_exp_dir = None
        self.transfer_epochs = None
        self.transfer_learning_rate = None
        self.transfer_freeze_backbone_epochs = 0
        self.transfer_early_stop = None
        self.transfer_loss = 'mixed'
        self.transfer_target_rank_weight = 1.0
        self.transfer_margin_weight = 0.1
        self.transfer_hard_loss_weight = 1.0
        self.transfer_rank_kd_weight = 0.2
        self.transfer_repr_kd_weight = 0.0
        self.transfer_temperature = 2.0
        self.transfer_listwise_kd = False
        self.transfer_listwise_confidence_topk = 0
        self.transfer_target_data_ratio = 1.0
        self.transfer_target_subset_seed = 1933
        self.local_data_ratio = 1.0
        self.local_subset_seed = 1933
        default_metric_types = ['TP', 'DITA', 'LCRS', 'NetDTW', 'discret_frechet']
        metric_types = self.gtraj.get('metric_types')
        if metric_types is None or len(metric_types) == 0:
            if self.gtraj.get('use_multi_metric_training', False):
                metric_types = default_metric_types
            else:
                metric_types = [self.distance_type]
        self.metric_types = list(dict.fromkeys([str(m) for m in metric_types]))
        self.use_metric_adapters = self.gtraj.get('use_metric_adapters', False)
        self.use_multi_metric_training = self.gtraj.get('use_multi_metric_training', False)
        self.node2vec = {
            'walk_length': 20,
            'context_size': 10,
            'walks_per_node': 10,
            'num_neg_samples': 1,
            'p': 1,
            'q': 1
        }
        self.cuda = str('2')
        self.device = torch.device('cuda:' + self.cuda) if torch.cuda.is_available() else torch.device('cpu')
        if str(self.distance_type) == "TP":
            self.coe = 8*4
        elif str(self.distance_type) == "DITA":
            if str(self.dataset) == "beijing":
                self.coe = 32*8*2
            elif str(self.dataset) == "porto":
                self.coe = 32*4
            else:
                self.coe = 32*4
        elif str(self.distance_type) == "LCRS":
            self.coe = 4*16
        elif str(self.distance_type) == "discret_frechet":
            self.coe = 8*2
        elif str(self.distance_type) == "NetERP":
            self.coe = 8*4
        elif str(self.distance_type) == "NetDTW":
            self.coe = 8*4
        else:
            self.coe = 8*2
        allowed_dis = {'TP', 'DITA', 'discret_frechet', 'LCRS', 'NetERP', 'NetDTW'}
        if self.distance_type not in allowed_dis:
            raise ValueError(f"Invalid value for distance_type. Allowed values are: {allowed_dis}")
        allowed_data = {'beijing', 'porto', 'tdrive'}
        if self.dataset not in allowed_data:
            raise ValueError(f"Invalid value for distance_type. Allowed values are: {allowed_data}")
def setup_logger(fname=None):
    if not logging.root.hasHandlers():
        logging.basicConfig(
            level=logging.DEBUG,
            format='%(asctime)s %(name)-12s %(levelname)-8s %(message)s',
            datefmt='%m-%d %H:%M',
            filename=fname,
            filemode='w'
        )
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        formatter = logging.Formatter('%(name)-12s: %(levelname)-8s %(message)s')
        console.setFormatter(formatter)
        logging.getLogger('').addHandler(console)
def zipdir(path, ziph, include_format):
    for root, dirs, files in os.walk(path):
        for file in files:
            if os.path.splitext(file)[-1] in include_format:
                filename = os.path.join(root, file)
                arcname = os.path.relpath(os.path.join(root, file), os.path.join(path, '..'))
                ziph.write(filename, arcname)
