"""Evolve a small population on a synthetic course, using only pixel observations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from mario_ai.models.pixel import PixelCNN
from mario_ai.training.robot import FINISH, LIMIT, Track


def fitness(distance, steps):
    # One pixel outranks any time advantage. Prefer finishing over falling.
    return (
        np.minimum(distance, FINISH) + 50 * (distance >= FINISH) - steps / (LIMIT + 1)
    )


def breed(population, scores):
    """Keep four elites. Cross complete filters/rows, then perturb the offspring."""
    n = len(scores)
    elite = torch.tensor(np.argsort(-scores)[:4].copy())
    a, b = elite[torch.randint(4, (2, n - 4))]
    strength = torch.rand(n - 4) ** 2 * 0.45 + 0.018
    new = {}
    for name, weights in population.items():
        if not name.endswith(".weight"):
            continue
        # A neuron and its bias inherit from the same parent before mutation.
        parent = torch.rand(n - 4, weights.shape[1]) < 0.5
        scale = weights[0, 0].numel() ** -0.5
        for key in (name, name.removesuffix(".weight") + ".bias"):
            group = population[key]
            mask = parent.view(n - 4, group.shape[1], *([1] * (group.ndim - 2)))
            child = torch.where(mask, group[a], group[b])
            noise = (
                torch.randn_like(child)
                * scale
                * strength.view(-1, *([1] * (group.ndim - 1)))
            )
            new[key] = torch.cat([group[elite], child + noise])
    return new


@torch.inference_mode()
def evolve(path, generations, seed, course=7, count=24):
    if generations < 1 or count <= 4:
        raise ValueError("Нужно хотя бы одно поколение и больше четырёх моделей.")
    torch.manual_seed(seed)
    net = PixelCNN().eval()

    def candidate():
        model = PixelCNN().eval()
        for layer in model.modules():
            if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                torch.nn.init.kaiming_normal_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
        return model

    population = torch.func.stack_module_state([candidate() for _ in range(count)])[0]

    def predict(params, stack):
        return torch.func.functional_call(net, params, stack[None])[0]

    batch = torch.vmap(predict)
    best = -np.inf
    for generation in range(generations):
        game = Track(course, count)
        while not game.done.all():
            actions = batch(population, torch.from_numpy(game.pixels)).numpy() >= 0
            game.step(actions)
        scores = fitness(game.x, game.steps)
        i = int(np.argmax(scores))
        if scores[i] > best:
            best = scores[i]
            net.load_state_dict({k: v[i] for k, v in population.items()})
            path.parent.mkdir(parents=True, exist_ok=True)
            net.save(path)
            print(
                f"Поколение {generation + 1:3d}  |  {game.x[i]:3d} px  |  {game.steps[i]:3d} кадров  |  {best:.3f}",
                flush=True,
            )
        population = breed(population, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=45)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/robot.npz"))
    args = parser.parse_args()
    if args.generations < 1 or args.out.suffix != ".npz":
        parser.error("Нужны положительное число поколений и путь к файлу .npz")
    torch.set_num_threads(1)
    evolve(args.out, args.generations, args.seed)
