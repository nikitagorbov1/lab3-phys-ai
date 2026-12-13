
import torch
import mujoco
import numpy as np
import imageio.v2 as imageio
import cv2
import sys

from pathlib import Path
from env import PandaPickCubeEnv
from inference import load_bc_policy, load_rl_policy

device = "cuda"
output = Path(sys.argv[1])
root = Path(sys.argv[2])

output.mkdir(parents=True, exist_ok=True)

experiments = [
    ("bc_1k", root / "checkpoints/bc_1k/best.pt"),
    ("bc_10k", root / "checkpoints/bc_10k/best.pt"),
    ("rl_expert", Path("checkpoints/rl_expert.pt"))
]

seed = int(np.random.RandomState(999).randint(0, 2**31))

for name, checkpoint in experiments:

    print("Запись:", name, flush=True)

    is_rl = name == "rl_expert"

    policy = (
        load_rl_policy(str(checkpoint), device)
        if is_rl else
        load_bc_policy(str(checkpoint), device)
    )

    env = PandaPickCubeEnv()
    obs = env.reset(seed=seed)

    width = min(640, env.model.vis.global_.offwidth)
    height = min(480, env.model.vis.global_.offheight)

    renderer = mujoco.Renderer(
        env.model, height=height, width=width
    )

    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.35, 0, 0.45]
    camera.distance = 1.6
    camera.azimuth = 135
    camera.elevation = -25

    path = output / f"{name}.mp4"

    try:
        with imageio.get_writer(
            str(path), fps=20, codec="libx264",
            macro_block_size=2
        ) as writer:

            for step in range(env.episode_length):

                with torch.no_grad():

                    if is_rl:
                        x = torch.from_numpy(
                            env.get_privileged_state()
                        ).unsqueeze(0).to(device)
                    else:
                        x = torch.from_numpy(obs).permute(
                            2, 0, 1
                        ).unsqueeze(0).float().to(device) / 255

                    action = policy(x).squeeze(0).cpu().numpy()

                obs, success, done = env.step(action)

                renderer.update_scene(env.data, camera=camera)
                frame = renderer.render().copy()

                inset = cv2.resize(obs, (126, 126))
                frame[10:136, -136:-10] = inset

                cv2.putText(
                    frame, f"{name} | Step {step + 1}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2
                )

                writer.append_data(frame)

                if done:
                    for _ in range(20):
                        writer.append_data(frame)
                    break

        print("Success:", success, flush=True)
        print("Steps:", step + 1, flush=True)
        print("Saved:", path, flush=True)

    finally:
        renderer.close()
        env.close()
