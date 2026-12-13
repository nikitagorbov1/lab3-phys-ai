import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def visualize_episode(dataset_path, episode_index, output):
    dataset_path = Path(dataset_path)

    parquet_path = (
        dataset_path / "data/chunk-000/file-000.parquet"
    )

    video_path = (
        dataset_path /
        "videos/observation.images.front/chunk-000/file-000.mp4"
    )

    df = pd.read_parquet(parquet_path)

    episode = df[
        df["episode_index"] == episode_index
    ].sort_values("index")

    if episode.empty:
        raise ValueError("Эпизод не найден")

    indices = np.linspace(
        0, len(episode) - 1, 6, dtype=int
    )

    cap = cv2.VideoCapture(str(video_path))
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for ax, i in zip(axes.flat, indices):
        row = episode.iloc[i]

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(row["index"])
        )

        success, frame = cap.read()

        if success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ax.imshow(frame)

        ax.set_title(f"Frame {int(row['frame_index'])}")
        ax.axis("off")

    cap.release()

    fig.suptitle(f"Episode {episode_index}")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()

    print("Frames:", len(episode))
    print("Duration:", len(episode) / 20, "sec")
    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--output", default="episode_frames.png")

    args = parser.parse_args()

    visualize_episode(
        args.dataset,
        args.episode,
        args.output
    )
