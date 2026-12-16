# clientRPRL_v4.2.py
# RPRL Client (Data-dependent α version, final recommended)
# 个人原型 = normalize((1-α) * 全局原型 + α * 本地 EMA 原型)
# α = sigmoid( (1 - cosine_similarity(local_proto, global_proto)) / temperature )  并 detach
# 关键优化：prototype consistency loss 的目标改为个性化原型 personal_protos（detach），形成完全闭环
# 训练中遍历所有本地类别构建分类器，服务器聚合本地 EMA 原型

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
from flcore.clients.clientbase import Client, load_item, save_item


class RPRLClient(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        self.num_classes = args.num_classes
        self.feature_dim = getattr(args, "feature_dim", None)   # 若未提供，训练时自动获取
        self.proto_scale = getattr(args, "proto_scale", 30.0)

        # Temperature for sigmoid (控制 α 的平滑程度)
        self.alpha_temperature = getattr(args, "alpha_temperature", 0.25)

        # 是否使用样本置信度加权（默认开启，对 α 生效）
        self.use_confidence_weight = getattr(args, "use_confidence_weight", True)

        # prototype consistency loss 权重（默认0.2）
        self.lambda_proto = getattr(args, "lambda_proto", 0.2)

        # EMA 本地原型（跨轮累积）
        self.local_proto_ema = {}                   # key: class, value: CPU tensor (归一化)

        # 本地有样本的类别
        self.local_classes = self._get_local_classes()
        self.seen_mask = torch.zeros(self.num_classes, dtype=torch.bool)
        self.seen_mask[self.local_classes] = True

        # 类别样本数（用于置信度）
        self.class_counts = self._compute_class_counts().float()

        # EMA 动量
        self.proto_ema_momentum = getattr(args, "proto_ema_momentum", 0.95)

        # 记录特征维度（如果未指定，训练时通过dummy前向设置）
        self._feature_dim_determined = False

        print(f"[Client {id}] RPRL data-dependent α v4.2 (final) | proto_scale={self.proto_scale}, "
              f"local_classes={len(self.local_classes)}, T={self.alpha_temperature}, "
              f"use_conf_weight={self.use_confidence_weight}, lambda_proto={self.lambda_proto}, proto_ema_momentum={self.proto_ema_momentum}")

    def _get_local_classes(self):
        trainloader = self.load_train_data()
        classes = set()
        for _, y in trainloader:
            for label in y:
                classes.add(int(label))
        return list(classes)

    def _compute_class_counts(self):
        """统计本地训练集中每个类别的样本数"""
        counts = torch.zeros(self.num_classes, dtype=torch.int)
        trainloader = self.load_train_data()
        for _, y in trainloader:
            for label in y:
                counts[label] += 1
        return counts

    def _determine_feature_dim(self, model, trainloader):
        if self.feature_dim is not None:
            return self.feature_dim
        model.eval()
        with torch.no_grad():
            dummy_x, _ = next(iter(trainloader))
            dummy_x = dummy_x[:1].to(self.device)
            dummy_feat = model.base(dummy_x)
            self.feature_dim = dummy_feat.shape[1]
        model.train()
        return self.feature_dim

    def _update_local_proto_ema(self, batch_protos):
        """
        用batch原型更新EMA本地原型。
        关键优化：使用 torch.no_grad() 完全阻止梯度影响 EMA 更新。
        """
        with torch.no_grad():
            for c, proto in batch_protos.items():
                proto_cpu = proto.cpu().clone()  # proto 本身已 detach，这里 clone 确保独立
                if c not in self.local_proto_ema:
                    self.local_proto_ema[c] = proto_cpu
                else:
                    self.local_proto_ema[c] = (
                        self.proto_ema_momentum * self.local_proto_ema[c] +
                        (1 - self.proto_ema_momentum) * proto_cpu
                    )
                    self.local_proto_ema[c] = F.normalize(self.local_proto_ema[c], dim=0)

    def _compute_alpha(self, class_id, global_p, local_p):
        """
        基于全局原型和本地EMA原型计算 α 值。
        α = sigmoid( (1 - cosine_similarity(local_p, global_p)) / temperature )  并 detach
        可选乘以置信度权重。
        """
        # 确保两个原型在同一设备且已归一化
        global_p = F.normalize(global_p, dim=0)
        local_p = F.normalize(local_p, dim=0)
        sim = F.cosine_similarity(local_p.unsqueeze(0), global_p.unsqueeze(0)).squeeze()
        distance = 1 - sim  # 取值范围 [0,2]
        alpha = torch.sigmoid(distance / self.alpha_temperature)

        # 可选：置信度加权
        if self.use_confidence_weight and class_id in self.local_classes:
            # 使用样本数的平方根作为置信度，归一化到 [0,1] 之间
            conf = (self.class_counts[class_id] / self.class_counts[self.local_classes].max()).sqrt()
            alpha = alpha * conf.to(alpha.device)

        # 关键：detach，使 α 成为纯机制，不参与梯度
        return alpha.detach()

    def train(self):
        trainloader = self.load_train_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        if model is None:
            model = self.model

        # 加载全局原型
        global_protos = load_item('Server', 'global_protos', self.save_folder_name) or {}
        global_protos_norm = {}
        for c, p in global_protos.items():
            global_protos_norm[c] = F.normalize(p.to(self.device), dim=0).clone().detach()

        model.to(self.device)
        model.train()

        # 确定特征维度
        if not self._feature_dim_determined:
            self.feature_dim = self._determine_feature_dim(model, trainloader)
            self._feature_dim_determined = True

        # 优化器 (只优化模型参数)
        optimizer = torch.optim.SGD(
            model.base.parameters(),
            lr=self.learning_rate,
            momentum=0.9,
            weight_decay=1e-4
        )

        start_time = time.time()
        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs)

        for step in range(max_local_epochs):
            for i, (x, y) in enumerate(trainloader):
                x, y = x.to(self.device), y.to(self.device)

                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                features = model.base(x)
                features_norm = F.normalize(features, dim=1)

                # 计算batch原型（用于更新EMA）- 使用 stop-gradient
                batch_protos = {}
                unique_labels = y.unique().tolist()
                with torch.no_grad():
                    for c in unique_labels:
                        mask = (y == c)
                        if mask.sum() == 0:
                            continue
                        class_feats = features_norm[mask]
                        proto = class_feats.mean(dim=0)
                        proto = F.normalize(proto, dim=0)
                        batch_protos[c] = proto  # 已 detach

                self._update_local_proto_ema(batch_protos)

                # 遍历所有本地类别构建个性化原型
                personal_protos = {}
                # 记录 α 仅用于打印（可选）
                alpha_vals = {}
                for c in self.local_classes:
                    # 必须有全局原型和本地EMA才能计算插值
                    if c in global_protos_norm and c in self.local_proto_ema:
                        global_p = global_protos_norm[c]
                        local_p = self.local_proto_ema[c].to(self.device)
                        alpha = self._compute_alpha(c, global_p, local_p)
                        alpha_vals[c] = alpha.item()
                        proto = (1 - alpha) * global_p + alpha * local_p
                        proto = F.normalize(proto, dim=0)
                        personal_protos[c] = proto
                    # 只有全局原型（本地尚未有EMA）：使用全局原型
                    elif c in global_protos_norm:
                        personal_protos[c] = global_protos_norm[c]
                    # 只有本地EMA（理论上罕见）：使用本地EMA
                    elif c in self.local_proto_ema:
                        personal_protos[c] = self.local_proto_ema[c].to(self.device)

                if not personal_protos:
                    continue

                # 构建分类logits
                valid_classes = list(personal_protos.keys())
                P_mat = torch.stack([personal_protos[c] for c in valid_classes])
                class_to_idx = {c: idx for idx, c in enumerate(valid_classes)}

                cos_theta = features_norm @ P_mat.T
                scaled_logits = cos_theta * self.proto_scale

                full_logits = torch.full((features_norm.shape[0], self.num_classes), -float('inf'), device=self.device)
                for c in valid_classes:
                    idx = class_to_idx[c]
                    full_logits[:, c] = scaled_logits[:, idx]

                # 交叉熵损失
                loss_ce = F.cross_entropy(full_logits, y)

                # --- prototype consistency loss (target = personal proto, detach) 形成完全闭环 ---
                proto_loss = torch.tensor(0.0, device=self.device)
                count = 0
                for c in unique_labels:
                    if c in personal_protos:
                        mask = (y == c)
                        if mask.sum() == 0:
                            continue
                        target_proto = personal_protos[c].detach()
                        feats = features_norm[mask]
                        proto_loss += ((feats - target_proto) ** 2).sum(dim=1).mean()
                        count += 1
                if count > 0:
                    proto_loss = proto_loss / count

                # 总损失
                loss = loss_ce + self.lambda_proto * proto_loss

                if i % 60 == 0:
                    # 打印一些 α 值供调试
                    alpha_str = ", ".join([f"c{k}:{v:.3f}" for k, v in list(alpha_vals.items())[:3]])
                    print(f"DEBUG Client {self.id} Batch {i}: CE={loss_ce.item():.4f}, Proto={proto_loss.item():.4f}, αs=[{alpha_str}]")

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # 训练结束后，计算最终的个人原型（用于测试）
        personal_protos_final = {}
        for c in global_protos_norm.keys():
            if c in self.local_proto_ema:
                global_p = global_protos_norm[c]
                local_p = self.local_proto_ema[c].to(self.device)
                alpha = self._compute_alpha(c, global_p, local_p)
                proto = (1 - alpha) * global_p + alpha * local_p
                proto = F.normalize(proto, dim=0)
                personal_protos_final[c] = proto.cpu()
            else:
                personal_protos_final[c] = global_protos_norm[c].cpu()

        # 补充本地有但全局无的类别
        for c in self.local_proto_ema.keys():
            if c not in personal_protos_final:
                personal_protos_final[c] = self.local_proto_ema[c]

        # 保存所需数据
        save_item(model, self.role, 'model', self.save_folder_name)
        save_item(personal_protos_final, self.role, 'personal_protos', self.save_folder_name)   # 供测试使用
        save_item(self.local_proto_ema, self.role, 'local_proto_ema', self.save_folder_name)   # 供服务器聚合
        save_item(self.seen_mask.cpu(), self.role, 'seen_mask', self.save_folder_name)

        self.train_time_cost['total_cost'] += time.time() - start_time
        self.train_time_cost['num_rounds'] += 1

    def test_metrics(self):
        testloader = self.load_test_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        if model is None:
            model = self.model
        personal_protos = load_item(self.role, 'personal_protos', self.save_folder_name) or {}
        personal_protos = {c: p.to(self.device) for c, p in personal_protos.items()}
        seen_mask = self.seen_mask.to(self.device)

        model.to(self.device)
        model.eval()

        test_acc = 0
        test_num = 0
        with torch.no_grad():
            for x, y in testloader:
                x, y = x.to(self.device), y.to(self.device)
                features = model.base(x)
                features_norm = F.normalize(features, dim=1)

                if personal_protos:
                    valid_classes = list(personal_protos.keys())
                    P_mat = torch.stack([personal_protos[c] for c in valid_classes])
                    class_to_idx = {c: idx for idx, c in enumerate(valid_classes)}
                    cos_theta = features_norm @ P_mat.T
                    scaled_logits = cos_theta * self.proto_scale

                    full_logits = torch.full((features_norm.shape[0], self.num_classes), -float('inf'), device=self.device)
                    for c in valid_classes:
                        idx = class_to_idx[c]
                        full_logits[:, c] = scaled_logits[:, idx]
                else:
                    full_logits = model.head(features_norm)

                full_logits[:, ~seen_mask] = -float('inf')
                pred = torch.argmax(full_logits, dim=1)
                test_acc += (pred == y).sum().item()
                test_num += y.shape[0]

        return test_acc, test_num