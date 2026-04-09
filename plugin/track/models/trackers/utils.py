

import numpy as np

import torch


def build_query_kalman_predictor():

    try:

        from .KF import StructuredQueryKalmanFilter

    except (ImportError, AttributeError) as exc:

        raise RuntimeError(

            'The Kalman-filter-based structured query predictor will be released later.'

        ) from exc


    return StructuredQueryKalmanFilter()


def greedy_assignment(cost, scores):

    matched_indices = []


    if cost.shape[0] == 0:

        return np.array(matched_indices, np.int32).reshape(-1, 2)


    _, indices = torch.sort(scores, descending=True)

    indices = indices.detach().cpu().numpy()


    for idx in indices:

        j = cost[:, idx].argmin()

        if cost[j][idx] < 1e16:

            cost[j, :] = 1e18

            matched_indices.append([j, idx])


    return np.array(matched_indices, np.int32).reshape(-1, 2)
