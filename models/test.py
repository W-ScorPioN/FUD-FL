#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @python: 3.6

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import gc


def test_img(net_g, datatest, args):
    net_g.eval()
    test_loss = 0
    correct = 0
    data_loader = DataLoader(datatest, batch_size=args.bs)
    with torch.no_grad():
        for idx, (data, target) in enumerate(data_loader):
            if args.gpu != -1:
                data, target = data.to(args.device), target.to(args.device)
            log_probs = net_g(data)
            test_loss += F.cross_entropy(log_probs, target, reduction='sum').item()
            y_pred = log_probs.data.max(1, keepdim=True)[1]
            correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()

    test_loss /= len(data_loader.dataset)
    accuracy = 100.00 * correct / len(data_loader.dataset)
    if args.verbose:
        print('\nTest set: Average loss: {:.4f} \nAccuracy: {}/{} ({:.2f}%)\n'.format(
            test_loss, correct, len(data_loader.dataset), accuracy))
    return accuracy, test_loss


def test_tabular(net_g, datatest, args):  
    net_g.eval()
    dataloader = DataLoader(datatest, batch_size=args.local_bs)

    count = len(dataloader)
    total_loss = 0
    pred_probs = []
    true_ys = []
    for _, (xs, ys) in enumerate(dataloader):
        if args.gpu != -1:
            xs, ys = xs.to(args.device), ys.to(args.device)  
        out = net_g(xs)
        loss = torch.nn.BCEWithLogitsLoss()
        loss_val = loss(out, ys)

        pred_prob = torch.sigmoid(out)
        pred_probs.extend(torch.flatten(pred_prob).tolist())
        true_ys.extend(torch.flatten(ys).int().tolist())
        total_loss += loss_val.item()
    pred_ys = [int(p > 0.5) for p in pred_probs]
    return accuracy_score(true_ys, pred_ys)*100, total_loss/count


def test_text(model, dataset, args):
    test_dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.bs)
    len_test = len(test_dataloader)
    model = model.to(args.device)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_acc_test = 0
    total_loss_test = 0
    n_samples = 0

    with torch.no_grad():
        for input_ids, attention_mask, label in test_dataloader:
            test_label = label.to(args.device)
            mask = attention_mask.to(args.device)
            input_id = input_ids.to(args.device)
            output = model(input_id, mask)
            total_loss_test += criterion(output, test_label.long()).item()
            total_acc_test += (output.argmax(dim=1) == test_label).sum().item()
            n_samples += test_label.size(0)

    return 100.00 * total_acc_test / max(n_samples, 1), total_loss_test / max(len_test, 1)



