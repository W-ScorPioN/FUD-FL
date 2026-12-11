#!/usr/bin/env python
"""FedAvg smoke: IID then 2-shard Non-IID, CIFAR ResNet-18 (stem+GN, E=1, lr=0.01)."""
import os
import sys
import copy

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torchvision import datasets

from models.Nets import resnet18
from models.Fed import FedAvg
from models.test import test_img
from models.Update import LocalUpdate
from utils.dataset import cifar_train_transform, cifar_test_transform
from utils.sampling import cifar_iid, cifar_noniid


def device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    return torch.device('cpu')


def make_args(dev):
    class A:
        pass
    args = A()
    args.gpu = 0
    args.device = dev
    args.bs = 256
    args.verbose = False
    args.dataset = 'cifar'
    args.model = 'resnet18'
    args.local_ep = 1
    args.local_bs = 50
    args.lr = 0.01
    args.momentum = 0.9
    args.weight_decay = 5e-4
    args.num_classes = 10
    args.poison_fraction = 0.0
    args.seed = 1
    args.num_users = 10
    return args


def run_fl(name, dict_users, train, test, args, rounds=4):
    net = resnet18(10, False).to(args.device)
    last = 0.0
    n = len(dict_users)
    for rnd in range(rounds):
        w_locals = []
        for idx in range(n):
            local = LocalUpdate(args=args, dataset=train, idxs=dict_users[idx])
            w, _loss = local.train(net=copy.deepcopy(net).to(args.device))
            w_locals.append(w)
        net.load_state_dict(FedAvg(w_locals))
        acc, tl = test_img(net, test, args)
        last = float(acc)
        print('{} round={} test_acc={:.2f} loss={:.4f}'.format(name, rnd, last, tl), flush=True)
    return last


def main():
    dev = device()
    print('device', dev, flush=True)
    train = datasets.CIFAR10('../data/cifar', train=True, download=True, transform=cifar_train_transform())
    test = datasets.CIFAR10('../data/cifar', train=False, download=True, transform=cifar_test_transform())
    args = make_args(dev)

    iid_acc = run_fl('fedavg_iid', cifar_iid(train, 10), train, test, args, rounds=4)
    if iid_acc < 22:
        print('FAIL iid smoke', iid_acc)
        sys.exit(3)

    noniid_acc = run_fl('fedavg_noniid', cifar_noniid(train, 10), train, test, args, rounds=4)
    if noniid_acc < 18:
        print('FAIL noniid smoke', noniid_acc)
        sys.exit(4)

    print('SMOKE_OK iid={:.2f} noniid={:.2f}'.format(iid_acc, noniid_acc))


if __name__ == '__main__':
    main()
