import os
import numpy as np
import faiss


def compute_rank_thresholds(index, baad_embeddings, base_threshold, k=5):
    all_distances = [[] for _ in range(k)]

    for emb in baad_embeddings:
        D, _ = index.search(emb.reshape(1, -1), k + 1)

        # skip self-match at rank 0
        for rank in range(k):
            all_distances[rank].append(D[0][rank + 1])

    rank0_distances = np.array(all_distances[0])
    base_percentile = (rank0_distances < base_threshold).mean() * 100

    print(f"\nBase threshold: {base_threshold:.4f}")
    print(f"Derived percentile: {base_percentile:.2f}%\n")

    rank_thresholds = []

    for rank in range(k):
        rank_distances = np.array(all_distances[rank])
        rank_threshold = np.percentile(rank_distances, base_percentile)

        rank_thresholds.append(float(rank_threshold))

        print(f"Rank {rank}: {rank_threshold:.4f}")

    return rank_thresholds


def main():
    # ======================
    # LOAD FILES
    # ======================
    embeddings_path = "artifacts/embeddings.npy"
    index_path = "artifacts/index.faiss"
    threshold_path = "artifacts/threshold.txt"

    print("Loading embeddings...")
    baad_embeddings = np.load(embeddings_path)

    print("Loading FAISS index...")
    index = faiss.read_index(index_path)

    print("Loading threshold...")
    with open(threshold_path, "r") as f:
        base_threshold = float(f.read().strip())

    print("All inputs loaded successfully ✅")

    # ======================
    # COMPUTE
    # ======================
    rank_thresholds = compute_rank_thresholds(
        index,
        baad_embeddings,
        base_threshold,
        k=5
    )

    # ======================
    # SAVE
    # ======================
    save_dir = "artifacts"
    save_path = os.path.join(save_dir, "rank_thresholds.npy")

    os.makedirs(save_dir, exist_ok=True)
    np.save(save_path, rank_thresholds)

    print(f"\nSaved to: {save_path}")

    # Verify
    if os.path.exists(save_path):
        print("File saved successfully ✅")
    else:
        print("File NOT saved ❌")


if __name__ == "__main__":
    main()