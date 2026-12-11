#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy
import torch
from torch import nn


def FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    n = float(len(w))
    for k in w_avg.keys():
        acc = w[0][k].detach().float()
        for i in range(1, len(w)):
            acc = acc + w[i][k].detach().float()
        w_avg[k] = (acc / n).to(dtype=w[0][k].dtype)
    return w_avg
