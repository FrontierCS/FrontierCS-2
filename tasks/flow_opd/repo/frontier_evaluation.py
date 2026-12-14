"""The judge's endpoint sampler: generates and scores the held-out images from the saved EMA
adapter. It runs in a process of its own, after training has ended, and runs no submitted code.

usage: python3 -I frontier_evaluation.py <run profile> <adapter_model.safetensors> <report>

The trainer saves the endpoint EMA weights as one LoRA adapter
(`checkpoints/checkpoint-<step>/lora/adapter_model.safetensors` below the run output). This
process loads the frozen SD3.5 Medium base as the trainer does under bf16 mixed precision, adds
the trainer's LoRA layout (rank 32, alpha 64, the trainer's target modules) and loads the saved
file into it. For each evaluation row of the profile it computes the prompt embeddings with the
trainer's `encode_prompt` (the empty prompt as the negative), draws the initial latent from the
row's seeded CUDA generator, runs 40 deterministic Euler steps on the scheduler's schedule with
classifier-free guidance 4.5 (the transformer under bf16 autocast, every update in float32),
decodes the last state with the VAE and scores the image with the trainer's OCR reward. The
report lists, in the profile's order, the OCR rewards and the SHA-256 of the initial latents, the
images and the adapter.

`encode_prompt` and `OcrScorer` come from the tree this file is in: in the judge that is the
task's unmodified starter, never the submission. Exit status 3 (Rejected) means the saved
adapter itself cannot be evaluated (wrong layout, or an image that is not finite); any other
failure is the judge's.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

# Set before CUDA starts, as the runtime adapter sets it for the trainer.
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE_MODEL = 'stable-diffusion-3.5-medium'
OCR_MODELS = {'det_model_dir': 'en_PP-OCRv3_det_infer', 'rec_model_dir': 'en_PP-OCRv4_rec_infer',
              'cls_model_dir': 'ch_ppocr_mobile_v2.0_cls_infer'}
RESOLUTION = 512
STEPS = 40
GUIDANCE = 4.5
MAX_SEQUENCE_LENGTH = 128
# The trainer's LoRA (scripts/train_sd3.py).
LORA_RANK, LORA_ALPHA = 32, 64
TARGET_MODULES = ['attn.add_k_proj', 'attn.add_q_proj', 'attn.add_v_proj', 'attn.to_add_out',
                  'attn.to_k', 'attn.to_out.0', 'attn.to_q', 'attn.to_v']
REJECTED = 3
DEVICE = 'cuda'


class Rejected(ValueError):
    """The saved adapter, which the submission's training produced, cannot be evaluated."""


def student(transformer, adapter):
    """The base transformer with the trainer's LoRA layout, holding the saved adapter's weights."""
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    model = get_peft_model(transformer, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA,
                                                   init_lora_weights='gaussian',
                                                   target_modules=TARGET_MODULES))
    try:
        saved = load_file(str(adapter))
    except Exception as error:
        raise Rejected('The saved adapter is not a readable safetensors file.') from error
    expected = get_peft_model_state_dict(model)
    if set(saved) != set(expected) or any(
            saved[key].shape != expected[key].shape or saved[key].dtype != expected[key].dtype
            or not torch.isfinite(saved[key]).all() for key in expected):
        raise Rejected("The saved adapter does not fit the trainer's LoRA layout.")
    if set_peft_model_state_dict(model, saved).unexpected_keys:
        raise Rejected('The saved adapter was not loaded completely.')
    return model.to(DEVICE).eval()


def ocr_reward(model_root):
    """The trainer's OCR reward (flow_grpo/ocr.py) on the offline PaddleOCR models."""
    import paddleocr
    original = paddleocr.PaddleOCR

    def offline(*args, **kwargs):
        kwargs.update({key: str(model_root/'ocr'/name) for key, name in OCR_MODELS.items()})
        return original(*args, **kwargs)
    paddleocr.PaddleOCR = offline
    from flow_grpo.ocr import OcrScorer
    return OcrScorer(use_gpu=False)


def tensor_sha256(value):
    import torch
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode())
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main(profile_path, adapter, report):
    import torch
    from diffusers import StableDiffusion3Pipeline
    from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True   # the trainer's config.allow_tf32
    rows = json.loads(Path(profile_path).read_text())['evaluation']
    if not rows or any(set(row) != {'prompt', 'seed'} for row in rows):
        raise ValueError('The run profile lists no evaluation rows.')
    adapter = Path(adapter)
    if adapter.is_symlink() or not adapter.is_file():
        raise Rejected('The saved adapter is not a regular file.')
    model_root = Path(os.environ['FRONTIER_MODEL_ROOT'])
    device = torch.device(DEVICE)
    with torch.no_grad():
        # Placed and typed as the trainer places its pipeline under bf16 mixed precision.
        pipe = StableDiffusion3Pipeline.from_pretrained(str(model_root/BASE_MODEL))
        pipe.vae.to(device, dtype=torch.float32)
        encoders = [pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3]
        tokenizers = [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3]
        for module in (pipe.vae, *encoders, pipe.transformer):
            module.requires_grad_(False)
        for encoder in encoders:
            encoder.to(device, dtype=torch.bfloat16)
        channels = pipe.transformer.config.in_channels
        model = student(pipe.transformer.to(device), adapter)
        scorer = ocr_reward(model_root)

        def embeddings(prompt):
            embeds, pooled = encode_prompt(encoders, tokenizers, [prompt], MAX_SEQUENCE_LENGTH)
            return embeds.to(device), pooled.to(device)
        negative, negative_pooled = embeddings('')
        rewards, latent_hashes, image_hashes = [], [], []
        for row in rows:
            embeds, pooled = embeddings(row['prompt'])
            generator = torch.Generator(device=device).manual_seed(row['seed'])
            latents = pipe.prepare_latents(1, channels, RESOLUTION, RESOLUTION, embeds.dtype,
                                           device, [generator], None).float()
            latent_hashes.append(hashlib.sha256(latents[0].cpu().numpy().tobytes()).hexdigest())
            prompt_embeds = torch.cat([negative, embeds])
            pooled_embeds = torch.cat([negative_pooled, pooled])
            pipe.scheduler.set_timesteps(STEPS, device=device)
            sigmas = pipe.scheduler.sigmas
            for i, t in enumerate(pipe.scheduler.timesteps):
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    velocity = model(hidden_states=torch.cat([latents, latents]),
                                     timestep=t.expand(2), encoder_hidden_states=prompt_embeds,
                                     pooled_projections=pooled_embeds, return_dict=False)[0]
                unconditional, conditional = velocity.float().chunk(2)
                velocity = unconditional + GUIDANCE*(conditional - unconditional)
                latents = latents + velocity*(sigmas[i+1] - sigmas[i])
            latents = latents/pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
            image = pipe.vae.decode(latents.to(pipe.vae.dtype), return_dict=False)[0]
            image = pipe.image_processor.postprocess(image, output_type='pt')
            if image.shape != (1, 3, RESOLUTION, RESOLUTION) or not torch.isfinite(image).all():
                raise Rejected('Invalid decoded image.')
            image_hashes.append(tensor_sha256(image[0]))
            pixels = (image*255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            rewards.extend(float(x) for x in scorer(pixels.transpose(0, 2, 3, 1), [row['prompt']]))
    Path(report).write_text(json.dumps({
        'ocr_rewards': rewards, 'initial_latent_sha256': latent_hashes,
        'image_sha256': image_hashes,
        'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest()}, allow_nan=False))


if __name__ == '__main__':
    try:
        main(*sys.argv[1:])
    except Rejected as error:
        print(f'Rejected: {error}', file=sys.stderr)
        sys.exit(REJECTED)
