# serverRPRL_scalar_v3.py
# RPRL Server (Scalar α version, final closed-loop)
# 聚合客户端上传的本地 EMA 原型，使用动量更新全局原型

import time
import torch
import torch.nn.functional as F
import numpy as np
from flcore.servers.serverbase import Server
from flcore.clients.clientbase import load_item, save_item
from flcore.clients.clientRPRL import RPRLClient


class RPRLServer(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_slow_clients()
        self.set_clients(RPRLClient)
        self.Budget = []

        self.global_protos = {}                     # 全局原型（CPU，归一化）

        print(f"[RPRL Server scalar v3]")

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.current_round = i
            self.selected_clients = self.select_clients()

            for client in self.selected_clients:
                client.train()

            self.aggregate_prototypes()

            if i % self.eval_gap == 0:
                print(f"\n------------- Round {i} -------------")
                self.evaluate()

            self.Budget.append(time.time() - s_t)
            print('-' * 50, f'Round time: {self.Budget[-1]:.2f}s')

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print(f"\nBest accuracy: {max(self.rs_test_acc):.4f}")
        self.save_results()

    def aggregate_prototypes(self):
        """
        收集客户端的本地 EMA 原型，加权平均后使用动量更新全局原型。
        """
        proto_dict_list = []
        sample_counts = []

        for client in self.selected_clients:
            try:
                local_ema = load_item(client.role, 'local_proto_ema', client.save_folder_name)
                if local_ema:
                    proto_dict_list.append(local_ema)
                    sample_counts.append(client.train_samples)
            except Exception as e:
                print(f"Error loading local_proto_ema from client {client.id}: {e}")
                continue

        if not proto_dict_list:
            return

        all_classes = set()
        for pd in proto_dict_list:
            all_classes.update(pd.keys())

        new_global_protos = {}

        for c in all_classes:
            protos_c = []
            client_indices = []
            for idx, pd in enumerate(proto_dict_list):
                if c in pd:
                    protos_c.append(pd[c])
                    client_indices.append(idx)

            if not protos_c:
                continue

            stacked = torch.stack([p.detach() for p in protos_c])          # [num_clients, feat_dim]
            weights_c = torch.tensor([sample_counts[i] for i in client_indices], dtype=stacked.dtype)
            weights_c = weights_c / weights_c.sum()

            weighted_mean = torch.sum(stacked * weights_c.view(-1, 1), dim=0)
            proto_avg = F.normalize(weighted_mean, dim=0)

            new_global_protos[c] = proto_avg.cpu()

        self.global_protos = new_global_protos
        save_item(self.global_protos, self.role, 'global_protos', self.save_folder_name)