"""Step 3: train the cluster head on the (image, retrieved-text) neighbor graph.

Renamed from the former ``train_head.py``. The nearest-neighbor indices are now
computed in-line (load-if-cached-else-compute) instead of the original
"save indices, exit, please rerun" pattern, so the step runs in a single pass.
"""
import os
import torch
import numpy as np
from tac.models import ClusterHead
from utils.eval_utils import cluster_metric
from torch.utils.data import DataLoader, TensorDataset
from utils.loss_utils import DistillLoss, consistency_loss, entropy
from utils.data_utils import NeighborsDataset, mine_nearest_neighbors
from utils.paths import tac_dir

CLUSTER_NUM = {"CIFAR-10": 10, "CIFAR-20": 20, "STL-10": 10,
               "ImageNet-10": 10, "ImageNet-Dogs": 15,
               "DTD": 47, "UCF101": 101, "ImageNet": 1000, "Tiny-ImageNet-200": 200}


def infer(model, dataloader):
    model.eval()
    preds, logits_image = [], []
    with torch.no_grad():
        for iter, (image) in enumerate(dataloader):
            image = image[0].cuda()
            _, logit_image = model(image, image)
            preds.append(torch.argmax(logit_image, dim=1).cpu().numpy())
            logits_image.append(logit_image.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    logits_image = np.concatenate(logits_image, axis=0)
    return preds, logits_image


def train_head(dataset, topK=50, rdir=None):
    RESULT_DIR = rdir or tac_dir(dataset)
    if dataset in ("UCF101", "ImageNet"):  # For large cluster number
        epochs, batch_size, temperature = 100, 8192, 5.0
    else:
        epochs, batch_size, temperature = 20, 512, 0.5
    cluster_num = CLUSTER_NUM[dataset]

    nouns_embedding = np.load(os.path.join(RESULT_DIR, "retrieved_nouns_embedding.npy"))
    nouns_embedding = nouns_embedding / np.linalg.norm(nouns_embedding, axis=1, keepdims=True)
    images_embedding_train = np.load(os.path.join(RESULT_DIR, "image_embedding_train.npy"))
    images_embedding_train = images_embedding_train / np.linalg.norm(images_embedding_train, axis=1, keepdims=True)
    images_embedding_test = np.load(os.path.join(RESULT_DIR, "image_embedding_test.npy"))
    images_embedding_test = images_embedding_test / np.linalg.norm(images_embedding_test, axis=1, keepdims=True)
    labels_test = np.loadtxt(os.path.join(RESULT_DIR, "labels_test.txt"))

    model = ClusterHead(in_dim=512, num_clusters=cluster_num).cuda()
    dataset_text_train = TensorDataset(torch.from_numpy(nouns_embedding).float())
    dataset_image_train = TensorDataset(torch.from_numpy(images_embedding_train).float())
    dataset_image_test = TensorDataset(torch.from_numpy(images_embedding_test).float())


    indices_text = mine_nearest_neighbors(nouns_embedding, topk=topK)
    indices_image = mine_nearest_neighbors(images_embedding_train, topk=topK)


    neighbors = NeighborsDataset(
        dataset_text_train, dataset_image_train, indices_text, indices_image
    )
    dataloader_train = DataLoader(neighbors, batch_size=batch_size, shuffle=True, drop_last=True)
    dataloader_test = DataLoader(dataset_image_test, batch_size=batch_size, shuffle=False, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), betas=(0.9, 0.99))
    distill_loss = DistillLoss(class_num=cluster_num, temperature=temperature)

    print("Start training...")
    preds = None
    for epoch in range(epochs):
        model.train()
        loss_distill_epoch = loss_consist_epoch = loss_entropy_epoch = 0
        for iter, (text, image, neigh_text, neigh_image) in enumerate(dataloader_train):
            text = text[0].cuda()
            image = image[0].cuda()
            neigh_text = neigh_text[0].cuda()
            neigh_image = neigh_image[0].cuda()

            logit_text, logit_image = model(text, image)
            neigh_logit_text, neigh_logit_image = model(neigh_text, neigh_image)

            loss_distill = distill_loss(logit_image, neigh_logit_text) + distill_loss(
                logit_text, neigh_logit_image
            )
            loss_consist = consistency_loss(logit_text, logit_image)
            loss_entropy = entropy(logit_text) + entropy(logit_image)
            loss = loss_distill + loss_consist - 5 * loss_entropy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_distill_epoch += loss_distill.item()
            loss_consist_epoch += loss_consist.item()
            loss_entropy_epoch += loss_entropy.item()

            if (iter + 1) % 50 == 0 or iter + 1 == len(dataloader_train):
                print(
                    "[Epoch {}/{}] [Iter {}/{}] Loss Distill: {:.4f} Loss Consist: {:.4f} Loss Entropy: {:.4f}".format(
                        epoch + 1, epochs, iter + 1, len(dataloader_train),
                        loss_distill.item(), loss_consist.item(), loss_entropy.item(),
                    )
                )
        print(
            "[Epoch: {}] Loss Distill: {:.4f} Loss Consist: {:.4f} Loss Entropy: {:.4f}".format(
                epoch + 1,
                loss_distill_epoch / (iter + 1),
                loss_consist_epoch / (iter + 1),
                loss_entropy_epoch / (iter + 1),
            )
        )
        preds, confidences_image = infer(model, dataloader_test)
        cluster_metric(labels_test, preds)

    ckpt = os.path.join(RESULT_DIR, "cluster_head.pth")
    torch.save({"state_dict": model.state_dict(),
                "num_clusters": cluster_num, "in_dim": 512}, ckpt)
    print("Saved cluster head to", ckpt)
    return preds
