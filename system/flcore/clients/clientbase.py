import copy
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from flcore.trainmodel.models import BaseHeadSplit
from utils.data_utils import read_client_data


_ITEM_STORE = {}


def _normalize_item_path(item_path):
    if item_path is None or item_path == "":
        return "__default__"
    return os.path.abspath(item_path)


def _make_item_key(role, item_name, item_path):
    return (_normalize_item_path(item_path), role, item_name)


def _clone_item(item):
    try:
        return copy.deepcopy(item)
    except Exception:
        return item


class Client(object):
    """
    Base class for clients in federated learning.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        torch.manual_seed(0)
        self.algorithm = args.algorithm
        self.dataset = args.dataset
        self.device = args.device
        self.id = id  # integer
        self.role = 'Client_' + str(self.id)
        self.save_folder_name = args.save_folder_name_full

        self.num_classes = args.num_classes
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_epochs = args.local_epochs
        self.pin_memory = self.device == "cuda"
        self.num_workers = max(0, int(getattr(args, "num_workers", 0)))
        self.non_blocking = self.pin_memory
        self.persistent_workers = (
            self.num_workers > 0
            and os.environ.get("FEDPF_PERSISTENT_WORKERS", "0").lower() in {"1", "true", "yes"}
        )
        self.model = None
        self._train_data = None
        self._test_data = None
        self._train_loaders = {}
        self._test_loaders = {}

        if args.save_folder_name == 'temp' or 'temp' not in args.save_folder_name:
            if args.models_folder_name:
                model = load_item(self.role, 'model', args.models_folder_name)
                if model is None:
                    raise FileNotFoundError(
                        f"Preloaded model for {self.role} not found in {args.models_folder_name}."
                    )
                model = model.to(self.device)
            else:
                model = BaseHeadSplit(args, self.id).to(self.device)
            self.model = model
            save_item(self.model, self.role, 'model', self.save_folder_name)
        else:
            self.model = load_item(self.role, 'model', self.save_folder_name)

        self.train_slow = kwargs['train_slow']
        self.send_slow = kwargs['send_slow']
        self.train_time_cost = {'num_rounds': 0, 'total_cost': 0.0}
        self.send_time_cost = {'num_rounds': 0, 'total_cost': 0.0}

        self.loss = nn.CrossEntropyLoss()


    def load_train_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        if self._train_data is None:
            self._train_data = read_client_data(self.dataset, self.id, is_train=True)
        if batch_size not in self._train_loaders:
            drop_last = len(self._train_data) >= batch_size
            loader_kwargs = self._data_loader_kwargs()
            self._train_loaders[batch_size] = DataLoader(
                self._train_data,
                batch_size=batch_size,
                drop_last=drop_last,
                shuffle=True,
                **loader_kwargs,
            )
        return self._train_loaders[batch_size]

    def load_test_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        if self._test_data is None:
            self._test_data = read_client_data(self.dataset, self.id, is_train=False)
        if batch_size not in self._test_loaders:
            loader_kwargs = self._data_loader_kwargs()
            self._test_loaders[batch_size] = DataLoader(
                self._test_data,
                batch_size=batch_size,
                drop_last=False,
                shuffle=False,
                **loader_kwargs,
            )
        return self._test_loaders[batch_size]

    def _data_loader_kwargs(self):
        kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
        }
        if self.num_workers > 0:
            kwargs["persistent_workers"] = self.persistent_workers
            kwargs["prefetch_factor"] = 2
        return kwargs

    def _move_to_device(self, x):
        if isinstance(x, list):
            x[0] = x[0].to(self.device, non_blocking=self.non_blocking)
            return x
        if isinstance(x, tuple):
            return tuple(
                item.to(self.device, non_blocking=self.non_blocking)
                if torch.is_tensor(item)
                else item
                for item in x
            )
        return x.to(self.device, non_blocking=self.non_blocking)

    def _move_batch_to_device(self, x, y):
        return self._move_to_device(x), y.to(self.device, non_blocking=self.non_blocking)

    def clone_model(self, model, target):
        for param, target_param in zip(model.parameters(), target.parameters()):
            target_param.data = param.data.clone()
            # target_param.grad = param.grad.clone()

    def update_parameters(self, model, new_params):
        for param, new_param in zip(model.parameters(), new_params):
            param.data = new_param.data.clone()

    def test_metrics(self):
        testloader = self.load_test_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        if model is None:
            model = self.model
        # model.to(self.device)
        model.eval()

        test_acc = 0
        test_num = 0
        y_prob = []
        y_true = []
        
        with torch.no_grad():
            for x, y in testloader:
                x, y = self._move_batch_to_device(x, y)
                output = model(x)

                test_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]

                y_prob.append(output.detach().cpu().numpy())
                nc = self.num_classes
                if self.num_classes == 2:
                    nc += 1
                lb = label_binarize(y.detach().cpu().numpy(), classes=np.arange(nc))
                if self.num_classes == 2:
                    lb = lb[:, :2]
                y_true.append(lb)

        # y_prob = np.concatenate(y_prob, axis=0)
        # y_true = np.concatenate(y_true, axis=0)


        # auc = metrics.roc_auc_score(y_true, y_prob, average='micro')
        
        # return test_acc, test_num, auc
        return test_acc, test_num


    def train_metrics(self):
        trainloader = self.load_train_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        if model is None:
            model = self.model
        # model.to(self.device)
        model.eval()

        train_num = 0
        losses = 0
        with torch.no_grad():
            for x, y in trainloader:
                x, y = self._move_batch_to_device(x, y)
                output = model(x)
                loss = self.loss(output, y)
                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]

        return losses, train_num

    # def get_next_train_batch(self):
    #     try:
    #         # Samples a new batch for persionalizing
    #         (x, y) = next(self.iter_trainloader)
    #     except StopIteration:
    #         # restart the generator if the previous generator is exhausted.
    #         self.iter_trainloader = iter(self.trainloader)
    #         (x, y) = next(self.iter_trainloader)

    #     if type(x) == type([]):
    #         x = x[0]
    #     x = x.to(self.device)
    #     y = y.to(self.device)

    #     return x, y


def save_item(item, role, item_name, item_path=None):
    norm_path = _normalize_item_path(item_path)
    key = (norm_path, role, item_name)
    _ITEM_STORE[key] = _clone_item(item)

    if os.environ.get("FEDPF_PERSIST_STATES", "0") == "1" and item_path is not None:
        os.makedirs(item_path, exist_ok=True)
        torch.save(item, os.path.join(item_path, role + "_" + item_name + ".pt"))

def load_item(role, item_name, item_path=None):
    key = _make_item_key(role, item_name, item_path)
    if key in _ITEM_STORE:
        return _clone_item(_ITEM_STORE[key])

    if item_path is not None:
        file_path = os.path.join(item_path, role + "_" + item_name + ".pt")
        if os.path.exists(file_path):
            item = torch.load(file_path, map_location="cpu")
            _ITEM_STORE[key] = _clone_item(item)
            return _clone_item(item)

    return None


def clear_item_store(item_path=None):
    if item_path is None:
        _ITEM_STORE.clear()
        return

    norm_path = _normalize_item_path(item_path)
    stale_keys = [key for key in _ITEM_STORE if key[0] == norm_path]
    for key in stale_keys:
        del _ITEM_STORE[key]
