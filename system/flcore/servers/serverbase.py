import torch
import os
import numpy as np
import h5py
import copy
import time
import random
import shutil
import json
from utils.data_utils import read_client_data
from flcore.clients.clientbase import clear_item_store, load_item, save_item
import torch.nn.functional as F



class Server(object):
    def __init__(self, args, times):
        # Set up the main attributes
        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.num_classes = args.num_classes
        self.global_rounds = args.global_rounds
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.num_join_clients = int(self.num_clients * self.join_ratio)
        self.current_num_join_clients = self.num_join_clients
        self.algorithm = args.algorithm
        self.time_select = args.time_select
        self.goal = args.goal
        self.time_threthold = args.time_threthold
        self.top_cnt = args.top_cnt
        self.auto_break = args.auto_break
        self.role = 'Server'
        if args.save_folder_name == 'temp':
            args.save_folder_name_full = f'{args.save_folder_name}/{args.dataset}/{args.algorithm}/{time.time()}/'
        elif 'temp' in args.save_folder_name:
            args.save_folder_name_full = args.save_folder_name
        else:
            args.save_folder_name_full = f'{args.save_folder_name}/{args.dataset}/{args.algorithm}/'
        self.save_folder_name = args.save_folder_name_full

        self.clients = []
        self.selected_clients = []
        self.train_slow_clients = []
        self.send_slow_clients = []

        self.uploaded_weights = []
        self.uploaded_ids = []

        self.rs_test_acc = []
        self.rs_test_auc = []
        self.rs_train_loss = []
        self.rs_global_acc = []  # 新增：记录每轮全局测试准确率

        # ===== 新增：个性化 & 稳定性分析 =====
        self.rs_client_acc = []  # 每轮：list of client acc
        self.rs_client_acc_std = []  # 每轮：std
        self.rs_client_acc_worst = []  # 每轮：min
        self.rs_acc_variance = []  # 跨轮波动（last-k variance）

        self.times = times
        self.eval_gap = args.eval_gap
        self.client_drop_rate = args.client_drop_rate
        self.train_slow_rate = args.train_slow_rate
        self.send_slow_rate = args.send_slow_rate
        self.eval_mode = getattr(args, "eval_mode", "macro")
        self.verbose_client_metrics = getattr(args, "verbose_client_metrics", False)
        self.current_round = -1


    def set_clients(self, clientObj):
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            train_data = read_client_data(self.dataset, i, is_train=True)
            test_data = read_client_data(self.dataset, i, is_train=False)
            client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=train_slow, 
                            send_slow=send_slow)
            self.clients.append(client)

    # random select slow clients
    def select_slow_clients(self, slow_rate):
        slow_clients = [False for i in range(self.num_clients)]
        idx = [i for i in range(self.num_clients)]
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True

        return slow_clients

    def set_slow_clients(self):
        self.train_slow_clients = self.select_slow_clients(
            self.train_slow_rate)
        self.send_slow_clients = self.select_slow_clients(
            self.send_slow_rate)

    def select_clients(self):
        if self.random_join_ratio:
            self.current_num_join_clients = np.random.choice(range(self.num_join_clients, self.num_clients+1), 1, replace=False)[0]
        else:
            self.current_num_join_clients = self.num_join_clients
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))

        return selected_clients

    def send_parameters(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            start_time = time.time()
            
            client.set_parameters()

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_ids(self):
        assert (len(self.selected_clients) > 0)

        active_clients = random.sample(
            self.selected_clients, int((1-self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_ids = []
        self.uploaded_weights = []
        tot_samples = 0
        for client in active_clients:
            tot_samples += client.train_samples
            self.uploaded_ids.append(client.id)
            self.uploaded_weights.append(client.train_samples)
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        assert (len(self.uploaded_ids) > 0)

        client = self.clients[self.uploaded_ids[0]]
        global_model = load_item(client.role, 'model', client.save_folder_name)
        for param in global_model.parameters():
            param.data.zero_()
            
        for w, cid in zip(self.uploaded_weights, self.uploaded_ids):
            client = self.clients[cid]
            client_model = load_item(client.role, 'model', client.save_folder_name)
            for server_param, client_param in zip(global_model.parameters(), client_model.parameters()):
                server_param.data += client_param.data.clone() * w

        save_item(global_model, self.role, 'global_model', self.save_folder_name)
        
    def save_results(self):
        algo = self.dataset + "_" + self.algorithm
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        if (len(self.rs_test_acc)):
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("File path: " + file_path)
            round_time = np.array(getattr(self, "Budget", []), dtype=np.float32)
            client_acc_array = (
                np.array(self.rs_client_acc, dtype=np.float32)
                if len(self.rs_client_acc) > 0
                else np.zeros((0, self.num_clients), dtype=np.float32)
            )
            client_acc_std = np.array(self.rs_client_acc_std, dtype=np.float32)
            client_acc_worst = np.array(self.rs_client_acc_worst, dtype=np.float32)
            best_round_idx = int(np.argmax(self.rs_test_acc))
            best_round_client_acc = (
                client_acc_array[best_round_idx].tolist()
                if client_acc_array.shape[0] > best_round_idx
                else []
            )
            avg_round_time = float(round_time[1:].mean()) if len(round_time) > 1 else (
                float(round_time.mean()) if len(round_time) > 0 else 0.0
            )
            summary = {
                "dataset": self.dataset,
                "algorithm": self.algorithm,
                "goal": self.goal,
                "run_id": int(self.times),
                "eval_mode": self.eval_mode,
                "best_test_acc": float(np.max(self.rs_test_acc)),
                "final_test_acc": float(self.rs_test_acc[-1]),
                "best_round_idx": best_round_idx,
                "best_round_client_acc": best_round_client_acc,
                "best_round_client_acc_std": float(
                    client_acc_std[best_round_idx]
                ) if client_acc_std.shape[0] > best_round_idx else 0.0,
                "best_round_client_acc_worst": float(
                    client_acc_worst[best_round_idx]
                ) if client_acc_worst.shape[0] > best_round_idx else 0.0,
                "num_recorded_rounds": int(len(self.rs_test_acc)),
                "avg_round_time": avg_round_time,
                "round_time": round_time.tolist(),
                "args": {
                    key: value if isinstance(value, (int, float, str, bool, list, dict)) else str(value)
                    for key, value in vars(self.args).items()
                },
            }

            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                hf.create_dataset('rs_test_auc', data=self.rs_test_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)
                hf.create_dataset('round_time', data=round_time)
                hf.create_dataset('rs_client_acc', data=client_acc_array)
                hf.create_dataset('rs_client_acc_std', data=client_acc_std)
                hf.create_dataset('rs_client_acc_worst', data=client_acc_worst)

            with open(result_path + "{}.json".format(algo), "w", encoding="utf-8") as summary_file:
                json.dump(summary, summary_file, indent=2)

        clear_item_store(self.save_folder_name)

        if 'temp' in self.save_folder_name and os.path.exists(self.save_folder_name):
            try:
                shutil.rmtree(self.save_folder_name)
                print('Deleted.')
            except Exception:
                print('Already deleted.')

    def test_metrics(self):
        num_samples = []
        tot_correct = []
        # tot_auc = []
        for c in self.clients:
            # ct, ns, auc = c.test_metrics()
            ct, ns = c.test_metrics()

            tot_correct.append(ct*1.0)
            # print(f'Client {c.id}: Acc: {ct*1.0/ns}, AUC: {auc}')
            if self.verbose_client_metrics:
                print(f'Client {c.id}: Acc: {ct*1.0/ns}')

            # tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.clients]

        # return ids, num_samples, tot_correct, tot_auc
        return ids, num_samples, tot_correct


    def train_metrics(self):
        num_samples = []
        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            num_samples.append(ns)
            losses.append(cl*1.0)
            if self.verbose_client_metrics:
                print(f'Client {c.id}: Loss: {cl*1.0/ns}')

        ids = [c.id for c in self.clients]

        return ids, num_samples, losses

    # evaluate selected clients
    def evaluate(self, acc=None, loss=None):
        stats = self.test_metrics()
        client_accs = [
            (a / n) if n > 0 else 0.0
            for a, n in zip(stats[2], stats[1])
        ]
        micro_acc = sum(stats[2]) * 1.0 / max(sum(stats[1]), 1)
        macro_acc = float(np.mean(client_accs)) if client_accs else 0.0
        std_acc = float(np.std(client_accs)) if client_accs else 0.0
        tracked_acc = macro_acc if self.eval_mode == "macro" else micro_acc
        self.rs_client_acc.append([float(value) for value in client_accs])
        self.rs_client_acc_std.append(std_acc)
        self.rs_client_acc_worst.append(float(np.min(client_accs)) if client_accs else 0.0)

        if acc is None:
            self.rs_test_acc.append(tracked_acc)
        else:
            acc.append(tracked_acc)
        best_tracked = max(self.rs_test_acc) if self.rs_test_acc else tracked_acc
        print(
            "[Eval][Round {}] macro={:.4f} micro={:.4f} tracked({})={:.4f} std={:.4f} best={:.4f}".format(
                self.current_round,
                macro_acc,
                micro_acc,
                self.eval_mode,
                tracked_acc,
                std_acc,
                best_tracked,
            )
        )

    def evaluate_personalization(self, acc=None, loss=None):
        """
        Personalized evaluation protocol:
        - Each client tests on its own local test set
        - Compute client-level accuracy
        - Report macro-average across clients
        - Record best round performance
        """

        stats = self.test_metrics()

        # 每个客户端本地准确率
        client_accs = []
        for correct, num in zip(stats[2], stats[1]):
            if num == 0:
                client_accs.append(0.0)
            else:
                client_accs.append(correct / num)

        # ===============================
        # 1️⃣ Macro-average (核心指标)
        # ===============================
        macro_acc = float(np.mean(client_accs))

        # ===============================
        # 2️⃣ Micro-average (可选参考)
        # ===============================
        micro_acc = sum(stats[2]) / sum(stats[1])

        # ===============================
        # 3️⃣ Std (个性化差异指标)
        # ===============================
        acc_std = float(np.std(client_accs))
        self.rs_client_acc.append([float(value) for value in client_accs])
        self.rs_client_acc_std.append(acc_std)
        self.rs_client_acc_worst.append(float(np.min(client_accs)) if client_accs else 0.0)

        # ===============================
        # 4️⃣ 记录历史
        # ===============================
        if not hasattr(self, "best_personalized_acc"):
            self.best_personalized_acc = 0.0

        self.best_personalized_acc = max(
            self.best_personalized_acc, macro_acc
        )

        if acc is None:
            self.rs_test_acc.append(macro_acc)
        else:
            acc.append(macro_acc)

        # ===============================
        # 5️⃣ 打印信息（论文友好）
        # ===============================
        print("--------------------------------------------------")
        print("Personalized Macro Avg Accuracy: {:.4f}".format(macro_acc))
        print("Micro Avg Accuracy (reference): {:.4f}".format(micro_acc))
        print("Std Across Clients: {:.4f}".format(acc_std))
        print("Best Personalized Accuracy so far: {:.4f}".format(
            self.best_personalized_acc))
        print("--------------------------------------------------")

    def evaluate_global(self):
        """
        Evaluate all client models on global test set
        使用残差语义分类器（与client.test_metrics完全一致）
        包含warmup保护 + 语义安全加载
        """

        dataset_root = f"../dataset/{self.dataset}/"
        global_test_path = os.path.join(dataset_root, "global_test.npz")

        if not os.path.exists(global_test_path):
            print("[Global Test] global_test.npz not found.")
            return

        data = np.load(global_test_path)
        x = torch.tensor(data["x"]).float().to(self.device)
        y = torch.tensor(data["y"]).long().to(self.device)

        client_acc_list = []

        for client in self.clients:

            try:
                # ===== 1️⃣ 加载模型 =====
                model = load_item(client.role, 'model', client.save_folder_name)
                model.to(self.device)
                model.eval()

                # ===== 2️⃣ 加载语义锚点（安全模式）=====
                semantic_anchors = None
                semantic_gate = None

                try:
                    semantic_data = load_item(
                        client.role,
                        'semantic_anchors',
                        client.save_folder_name
                    )

                    if semantic_data is not None:
                        semantic_anchors = semantic_data['anchors'].to(self.device)
                        semantic_gate = semantic_data['gate'].to(self.device)

                except:
                    print(f"{client.role} semantic_anchors Not Found")

                correct = 0
                total = 0

                with torch.no_grad():

                    feats = model.base(x)
                    feats_norm = F.normalize(feats, dim=1)

                    logits_local = model.head(feats_norm)

                    # ===== 3️⃣ Warmup保护 =====
                    if self.current_round < 5 or semantic_anchors is None:
                        logits = logits_local
                    else:
                        proto_norm = F.normalize(semantic_anchors, dim=1)
                        logits_proto = torch.matmul(feats_norm, proto_norm.t())

                        gate_weights = torch.sigmoid(semantic_gate)
                        logits_proto = logits_proto * gate_weights.unsqueeze(0)

                        # 稳定版语义权重（减弱）
                        semantic_weight = min(0.3, self.current_round / 200.0)

                        logits = logits_local + semantic_weight * logits_proto

                    pred = torch.argmax(logits, dim=1)

                    correct += (pred == y).sum().item()
                    total += y.size(0)

                acc = correct / total
                client_acc_list.append(acc)

            except Exception as e:
                print(f"Client eval error: {e}")
                continue

        if len(client_acc_list) > 0:
            mean_acc = sum(client_acc_list) / len(client_acc_list)
            self.rs_global_acc.append(mean_acc)

            print(f"[Global Test Accuracy - Residual Semantic] {mean_acc:.4f}")
            print(f"[Best Global Test Accuracy so far] {max(self.rs_global_acc):.4f}")
        else:
            print("[Global Test] No valid client results.")

    def print_(self, test_acc, test_auc, train_loss):
        print("Average Test Accuracy: {:.4f}".format(test_acc))
        print("Average Test AUC: {:.4f}".format(test_auc))
        print("Average Train Loss: {:.4f}".format(train_loss))

    def check_done(self, acc_lss, top_cnt=None, div_value=None):
        for acc_ls in acc_lss:
            if top_cnt is not None and div_value is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_top and find_div:
                    pass
                else:
                    return False
            elif top_cnt is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                if find_top:
                    pass
                else:
                    return False
            elif div_value is not None:
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_div:
                    pass
                else:
                    return False
            else:
                raise NotImplementedError
        return True
