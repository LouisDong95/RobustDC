"""Step 2: build the per-dataset text space and retrieve text counterparts.

Merges the former ``filter_nouns.py`` and ``retrieve_text.py``:
  * filter_nouns(dataset): k-means image centers -> pick top nouns (returned in memory)
  * retrieve_text(dataset, filtered): softmax (tau) retrieval -> retrieved_nouns_embedding.npy

Only retrieved_nouns_embedding.npy is written (step3's input); the filtered noun space
is passed in memory between the two functions.

The original "compute, save, exit, please rerun" caching pattern is replaced by a
load-if-cached-else-compute flow so the whole step runs in a single pass.
"""
import os
import torch
import faiss
import numpy as np
import torch.nn.functional as F
from utils.paths import tac_dir, nouns_dir

CLUSTER_NUM = {"CIFAR-10": 10, "CIFAR-20": 20, "STL-10": 10,
               "ImageNet-10": 10, "ImageNet-Dogs": 15, "Tiny-ImageNet-200": 200}


def kmeans(X, cluster_num):
    print("Perform K-means clustering...")
    d = X.shape[1]
    X = X.astype(np.float32)
    km = faiss.Kmeans(d, cluster_num, gpu=True, spherical=True, niter=300, nredo=10)
    km.train(X)
    _, I = km.index.search(X, 1)
    print("K-means clustering done.")
    return I.reshape(-1)


def filter_nouns(dataset, cluster_num=167, topK=5, rdir=None):
    RESULT_DIR = rdir or tac_dir(dataset)

    nouns_embedding = np.load(os.path.join(nouns_dir(), "nouns_embedding_ensemble.npy"))
    nouns_embedding = nouns_embedding / np.linalg.norm(nouns_embedding, axis=1, keepdims=True)
    images_embedding = np.load(os.path.join(RESULT_DIR, "image_embedding_train.npy"))
    images_embedding = images_embedding / np.linalg.norm(images_embedding, axis=1, keepdims=True)

    nouns_embedding = torch.from_numpy(nouns_embedding).cuda().half()
    images_embedding = torch.from_numpy(images_embedding).cuda().half()


    preds = kmeans(images_embedding.cpu().numpy(), cluster_num)

    image_centers = torch.zeros((cluster_num, 512), dtype=torch.float16).cuda()
    for k in range(cluster_num):
        image_centers[k] = images_embedding[preds == k].mean(dim=0)
    image_centers = F.normalize(image_centers, dim=1)

    similarity = torch.matmul(image_centers, nouns_embedding.T)
    softmax_nouns = torch.softmax(similarity, dim=0).cpu().float()
    class_pred = torch.argmax(softmax_nouns, dim=0).long()

    selected_idx = torch.zeros_like(class_pred, dtype=torch.bool)
    for k in range(cluster_num):
        if (class_pred == k).sum() == 0:
            continue
        class_index = torch.where(class_pred == k)[0]
        softmax_class = softmax_nouns[:, class_index]
        confidence = softmax_class.max(dim=0)[0]
        rank = torch.argsort(confidence, descending=True)
        selected_idx[class_index[rank[:topK]]] = True
    selected_idx = selected_idx.cpu().numpy()

    print(selected_idx.sum(), "nouns selected.")
    return nouns_embedding[selected_idx].cpu().numpy()


def retrieve_text(dataset, filtered_nouns, tau=0.005, batch_size=8192, rdir=None):
    RESULT_DIR = rdir or tac_dir(dataset)

    nouns_embedding = filtered_nouns / np.linalg.norm(filtered_nouns, axis=1, keepdims=True)
    images_embedding = np.load(os.path.join(RESULT_DIR, "image_embedding_train.npy"))
    images_embedding = images_embedding / np.linalg.norm(images_embedding, axis=1, keepdims=True)

    nouns_embedding = torch.from_numpy(nouns_embedding).cuda().half()
    images_embedding = torch.from_numpy(images_embedding).cuda().half()
    image_num = images_embedding.shape[0]

    retrieval_embeddings = []
    for i in range(image_num // batch_size + 1):
        start = i * batch_size
        end = min(start + batch_size, image_num)
        similarity = torch.matmul(images_embedding[start:end], nouns_embedding.T)
        similarity = torch.softmax(similarity / tau, dim=1)
        retrieval_embeddings.append((similarity @ nouns_embedding).cpu())
        if i % 50 == 0:
            print(f"[Completed {i * batch_size}/{image_num}]")
    retrieval_embedding = torch.cat(retrieval_embeddings, dim=0).cuda().half()
    retrieval_embedding = F.normalize(retrieval_embedding, dim=1).cpu().numpy()
    np.save(os.path.join(RESULT_DIR, "retrieved_nouns_embedding.npy"), retrieval_embedding)


