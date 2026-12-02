"""The three steps of one method process, each run inside its own isolate instance.

usage: method_runner.py train <weights.pth> <output_dir> <entrypoint> <args...>
       method_runner.py encode <latents.pth> <weights.pth> [--ema-set <root> <list>] <entrypoint> <args...>
       method_runner.py decode <result.tar> <output_dir> <weights.pth> <latents.pth> <entrypoint> <args...>

The judge stages this file read-only into the instance (isolate.run) and runs it with the
instance's copy of a tree as the working directory, the tree first on sys.path as for
`python <entrypoint> <args...>`; <args...> are the entrypoint's own arguments.

- train (the submission's tree, timed): the retained entrypoint with its evaluations skipped; the
  last checkpoint's `model` and `model_ema` state dicts are written to <weights.pth>.
- encode (the reference's tree): the held-out images become latent tokens (`DeTok.tokenize`)
  of the ordinary model, then of the EMA model, under bfloat16 autocast as in the retained
  evaluation. With --ema-set (the graded suite) the EMA model encodes a second held-out set,
  loaded exactly like the retained validation set.
- decode (the submission's tree, no image in the instance): those tokens become images
  (`DeTok.detokenize`), saved as the retained evaluation saves them and written to <result.tar>
  as one uncompressed tar of the epoch_001_use_ema=False/True PNG directories.
"""
from __future__ import annotations

import runpy
import sys
import tarfile
from pathlib import Path

PACKED_DIRS = ("epoch_001_use_ema=False", "epoch_001_use_ema=True")


def _ema_loader(loader, root: str, data_list: str):
    import torch.utils.data
    from utils.loader import ListDataset

    dataset = ListDataset(
        root, data_list=data_list, transform=loader.dataset.transform, loader_name="img_loader",
        return_label=False, return_index=True, should_flip=False,
    )
    sampler = torch.utils.data.DistributedSampler(
        dataset, num_replicas=loader.sampler.num_replicas, rank=loader.sampler.rank, shuffle=False,
    )
    return torch.utils.data.DataLoader(
        dataset, sampler=sampler, batch_size=loader.batch_size, num_workers=loader.num_workers,
        pin_memory=loader.pin_memory, drop_last=False,
    )


def _tokenizer(args: list[str], weights: str):
    """The tree's tokenizer, built from the entrypoint's arguments, holding the trained weights."""
    import torch
    import main_reconstruction
    from utils.builders import create_reconstruction_model
    from utils.train_utils import setup

    options = main_reconstruction.get_args_parser().parse_args(args)
    setup(options)
    model, ema = create_reconstruction_model(options)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["model_ema"])
    ema.to("cuda")
    model.eval()
    return options, model, ema


def train(entry: Path, args: list[str], weights: str, output_dir: str) -> None:
    import torch
    import utils.train_utils as train_utils

    train_utils.evaluate_tokenizer = lambda *args, **kwargs: None
    try:
        runpy.run_path(str(entry), run_name="__main__")
    except SystemExit as stop:
        if stop.code not in (None, 0):
            raise
    checkpoints = sorted(Path(output_dir).rglob("epoch_*.pth"))
    if not checkpoints:
        raise SystemExit("no checkpoint was saved")
    checkpoint = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)
    torch.save({"model": checkpoint["model"], "model_ema": checkpoint["model_ema"]}, weights)


def encode(entry: Path, args: list[str], latents: str, weights: str, *ema_set: str) -> None:
    import torch
    from utils.builders import create_val_dataloader

    options, model, ema = _tokenizer(args, weights)
    loader = create_val_dataloader(options)
    tokens = {}
    for name, use_ema in (("ordinary", False), ("ema", True)):
        if use_ema:
            ema.copy_to(model)
        source = _ema_loader(loader, *ema_set) if use_ema and ema_set else loader
        tokens[name] = {}
        with torch.inference_mode():
            for batch in source:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model.tokenize(batch["img"].cuda())
                for index, token in zip(batch["index"].tolist(), z.float().cpu()):
                    tokens[name][int(index)] = token.clone()
    torch.save(tokens, latents)


def decode(entry: Path, args: list[str], result: str, output_dir: str, weights: str, latents: str) -> None:
    import torch
    from PIL import Image
    from utils.train_utils import to_uint8_numpy

    options, model, ema = _tokenizer(args, weights)
    tokens = torch.load(latents, map_location="cpu", weights_only=True)
    files = []
    for name, directory in zip(("ordinary", "ema"), PACKED_DIRS):
        if name == "ema":
            ema.copy_to(model)
        target = Path(output_dir) / directory
        target.mkdir(parents=True, exist_ok=True)
        items = sorted(tokens[name].items())
        for start in range(0, len(items), options.eval_bsz):
            chunk = items[start:start + options.eval_bsz]
            z = torch.stack([token for _, token in chunk]).cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                images = model.detokenize(z)
            for (index, _), image in zip(chunk, to_uint8_numpy(images.float())):
                files.append(target / f"{index:06d}.png")
                Image.fromarray(image).save(files[-1])
    with tarfile.open(result, "w", format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(output_dir)), recursive=False)


STEPS = {"train": (train, 2), "encode": (encode, 2), "decode": (decode, 4)}


def main(argv: list[str]) -> None:
    step, count = STEPS[argv[0]]
    files, rest = argv[1:1 + count], argv[1 + count:]
    if rest[:1] == ["--ema-set"]:
        files, rest = files + rest[1:3], rest[3:]
    entrypoint, *args = rest
    entry = Path(entrypoint).resolve()
    here = Path(__file__).resolve().parent
    # Same import path as `python main_reconstruction.py`: the tree first, never this directory.
    sys.path[:] = [str(entry.parent)] + [p for p in sys.path[1:] if p and Path(p).resolve() != here]
    sys.argv = [str(entry), *args]
    step(entry, args, *files)


if __name__ == "__main__":
    main(sys.argv[1:])
