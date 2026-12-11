import numpy as np
import torch
from transformers import BertTokenizer, BertModel

from models.Nets import MLP, CNNMnist, CNNCifar, resnet18, resnet101, resnet50, AlexNet, AllConvNet, MLPAdult, BertClassifier
from utils.dataset import load_dataset2


def create_model(args):
    dataset_train = None
    if not (args.model == 'bert-base-uncased' and args.dataset in ('thucnews', 'ag_news')):
        packed = load_dataset2(args)
        dataset_train = packed[0]

    if args.model == 'cnn' and args.dataset == 'cifar':
        net_glob = CNNCifar(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        net_glob = CNNMnist(args=args).to(args.device)
    elif args.model == 'resnet18' and args.dataset == 'cifar':
        net_glob = resnet18(10, False).to(args.device)
    elif args.model == 'mlp' and args.dataset == 'adult':
        net_glob = MLPAdult(dim_in=int(dataset_train[0][0].shape[0])).to(args.device)
    elif args.model == 'alexnet' and args.dataset == 'cifar':
        net_glob = AlexNet(10).to(args.device)
    elif args.model == 'mlp':
        img_size = dataset_train[0][0].shape
        len_in = 1
        for x in img_size:
            len_in *= x
        net_glob = MLP(dim_in=len_in, dim_hidden=200, dim_out=args.num_classes).to(args.device)
    elif args.model == 'resnet101' and args.dataset == 'Covid':
        net_glob = resnet101(3, False).to(args.device)
    elif args.model == 'resnet101' and args.dataset == 'celeba':
        net_glob = resnet101(2, False).to(args.device)
    elif args.model == 'resnet50' and args.dataset == 'celeba':
        net_glob = resnet50(2, False).to(args.device)
    elif args.model == 'AllConvNet' and args.dataset == 'cifar':
        net_glob = AllConvNet(args.num_channels, args.num_classes).to(args.device)
    elif args.model == 'bert-base-uncased' and args.dataset in ('thucnews', 'ag_news'):
        from utils.download import load_bert_backbone
        ncls = int(getattr(args, 'num_classes', 4) or 4)
        bert = load_bert_backbone()
        net_glob = BertClassifier(bert, ncls).to(args.device)
    else:
        exit('Error: unrecognized model')

    return net_glob
