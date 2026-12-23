"""Fixed-length clip overfit. Inputs: prompts.json, codes.npy [batch,time,4], model/."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_audio_subtokens import AudioSubtokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--out", default="slots")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--test", action="store_true")
    g.add_argument("--generate-only", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument(
        "--grouped", action="store_true", help="28-layer group-causal attention"
    )
    p.add_argument("--checkpoint-layers", type=int, default=0)
    p.add_argument("--check-every", type=int, default=64)
    p.add_argument(
        "--kv-only",
        action="store_true",
        help="Scheme B: only group leaders update in 12 global layers",
    )
    args = p.parse_args()
    if args.kv_only:
        args.grouped = True
        if args.out == "slots":
            args.out = "grouped_b"
    if args.grouped and args.out == "slots":
        args.out = "grouped"
    if args.benchmark and not args.generate_only:
        p.error("--benchmark requires --generate-only")
    torch.manual_seed(1891)
    torch.set_num_threads(3)
    root = Path(args.out)
    root.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained("model")
    symbols = ["<|music_start|>", "<|music_frame|>", "<|music_end|>"]
    tok.add_special_tokens({"additional_special_tokens": symbols})
    start, frame, end = tok.convert_tokens_to_ids(symbols)
    if not args.generate_only:
        tok.save_pretrained(root / "tokenizer")
    prompts = [
        tok.encode(
            "<|im_start|>user\n" + s + "<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        for s in json.loads(Path("prompts.json").read_text())
    ]
    q = AutoModelForCausalLM.from_pretrained(
        "model", dtype=torch.float32, attn_implementation="sdpa"
    ).cuda()
    if len(tok) > q.config.vocab_size:
        q.resize_token_embeddings(len(tok))
    audio = AudioSubtokens(q.config.hidden_size).cuda()
    b = len(prompts)
    if args.grouped:
        del audio.query
    if args.generate_only:
        state = torch.load(
            root / "last.pt", map_location="cpu", weights_only=True, mmap=True
        )
        q.load_state_dict(state["q"])
        audio.load_state_dict(state["audio"])
        audio.eval()
    else:
        codes = torch.tensor(np.load("codes.npy"), device="cuda", dtype=torch.long)
        assert (
            codes.shape[0] == len(prompts)
            and codes.shape[-1] == 4
            and 0 <= codes.min()
            and codes.max() < 1024
        )
        b, t, _ = codes.shape
    lens = [len(s) for s in prompts]
    ix = torch.arange(b, device="cuda")
    pos = torch.tensor(lens, device="cuda")
    prompt = [torch.tensor(s + [start], device="cuda") for s in prompts]
    allowed = torch.tensor([frame, end], device="cuda")

    if args.grouped:
        from qwen_grouped_attention import GroupedQwen

        grouped = GroupedQwen(
            q.model, audio, args.checkpoint_layers, kv_only=args.kv_only
        )

    def grouped_text():
        return torch.tensor(
            [[tok.eos_token_id] * (max(lens) - len(s)) + s + [start] for s in prompts],
            device="cuda",
        )

    def stop(h):
        return F.linear(h, q.lm_head.weight[allowed]).float()

    def forward(ids):
        if args.grouped:
            h = grouped.run(grouped_text(), pos + 1, ids)
            z = h[:, max(lens) :]
            return q.lm_head(h[:, max(lens) - 1]).float(), stop(z), audio.out(z).float()
        x, local = audio.frame_inputs(q.model, ids)
        seq = torch.stack(
            [
                F.pad(
                    torch.cat([q.model.embed_tokens(s), x[i]], 0),
                    (0, 0, 0, max(lens) - lens[i]),
                )
                for i, s in enumerate(prompt)
            ]
        )
        h = q.model(inputs_embeds=seq, use_cache=False).last_hidden_state
        z = h[ix[:, None], pos[:, None] + torch.arange(ids.size(1) + 1, device="cuda")]
        return (
            q.lm_head(h[ix, pos - 1]).float(),
            stop(z),
            audio.predict(q.model, z, local),
        )

    def advance(ids, past, mask):
        if args.grouped:
            h = grouped.run(None, pos + 1, ids[:, -1:], cache=past)
            return audio.out(h).float(), stop(h), past
        summary, local = audio.frame_inputs(q.model, ids[:, -audio.window :])
        y = q.model(
            inputs_embeds=summary[:, -1:],
            attention_mask=mask,
            position_ids=mask.sum(1, keepdim=True) - 1,
            past_key_values=past,
            use_cache=True,
        )
        h = y.last_hidden_state
        detail = audio.read(q.model.layers[-1], local, h.expand(-1, local.size(1), -1))[
            :, -1:
        ]
        return audio.out(h + detail).float(), stop(h), y.past_key_values

    @torch.no_grad()
    def prefix():
        if args.grouped:
            cache = {}
            h = grouped.run(
                grouped_text(), pos + 1, cache=cache, capacity=max(lens) + 1 + 4 * 900
            )
            starts = q.lm_head(h[:, -2]).argmax(-1)
            return audio.out(h[:, -1:]).float(), stop(h[:, -1:]), cache, None, starts
        ids = torch.tensor(
            [[tok.eos_token_id] * (max(lens) - len(s)) + s for s in prompts],
            device="cuda",
        )
        mask = (
            torch.arange(max(lens), device="cuda")[None, :] >= max(lens) - pos[:, None]
        ).long()
        r = q.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=mask.cumsum(1) - 1,
            use_cache=True,
        )
        starts = q.lm_head(r.last_hidden_state[:, -1]).argmax(-1)
        mask = F.pad(mask, (0, 1), value=1) if mask is not None else None
        r = q.model(
            input_ids=torch.full_like(pos[:, None], start),
            attention_mask=mask,
            position_ids=pos[:, None],
            past_key_values=r.past_key_values,
            use_cache=True,
        )
        h = r.last_hidden_state
        return audio.out(h).float(), stop(h), r.past_key_values, mask, starts

    if args.test:
        q.eval()
        a = codes[:, :8]
        with torch.no_grad():
            _, s, h = forward(a)
            alt = a.clone()
            alt[:, 4:] = (alt[:, 4:] + 27) % 1024
            _, _, changed = forward(alt)
            torch.testing.assert_close(h[:, :5], changed[:, :5])
            assert (h[:, 5:] - changed[:, 5:]).abs().max() > 1e-4
            pred, flag, past, mask, _ = prefix()
            for j in range(9):
                torch.testing.assert_close(
                    pred, h[:, j : j + 1], atol=0.002, rtol=0.002
                )
                torch.testing.assert_close(
                    flag, s[:, j : j + 1], atol=0.002, rtol=0.002
                )
                if j < 8:
                    mask = F.pad(mask, (0, 1), value=1) if mask is not None else None
                    pred, flag, past = advance(a[:, : j + 1], past, mask)
        forward(a)[2][:, 1:].square().mean().backward()
        grad = audio.codes.weight.grad.view(4, 1024, -1).norm(dim=(1, 2))
        print("causal + cache OK, grad", grad.tolist())
        assert (grad > 0).all() and torch.isfinite(grad).all()
        return

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def generate(step):
        q.eval()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        y, flag, past, mask, starts = prefix()
        first_ms = None
        if args.generate_only and not (starts == start).all():
            raise RuntimeError("Model did not select music mode")
        hist = torch.empty(b, 900, 4, device="cuda", dtype=torch.long)
        lengths = torch.full_like(pos, 900)
        for j in range(901):
            lengths.masked_fill_((lengths == 900) & (flag[:, 0].argmax(-1) == 1), j)
            if j == 900 or (j % 16 == 0 and (lengths < 900).all()):
                break
            hist[:, j] = y.reshape(b, 4, 1024).argmax(-1)
            if j == 0:
                torch.cuda.synchronize()
                first_ms = (time.perf_counter() - begin) * 1000
            mask = F.pad(mask, (0, 1), value=1) if mask is not None else None
            y, flag, past = advance(hist[:, : j + 1], past, mask)
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - begin
        if args.benchmark:
            print(
                json.dumps(
                    dict(
                        batch=b,
                        label=step,
                        prompt_lengths=lens,
                        frames=lengths.tolist(),
                        first_ms=first_ms,
                        seconds=elapsed_s,
                        allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                        reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                    )
                )
            )
        np.savez(
            root / f"free{step}",
            a=hist[:, :j].cpu().numpy(),
            end=lengths.cpu().numpy(),
            starts=starts.cpu().numpy(),
        )
        if args.generate_only:
            print("generated lengths", lengths.tolist())
            return
        print("start", starts.tolist(), start, "elapsed", elapsed_s)
        print(
            "free",
            step,
            lengths.tolist(),
            [
                float((x[: min(t, n)] == z[: min(t, n)]).float().mean()) if n else 0
                for x, z, n in zip(hist, codes, lengths.tolist())
            ],
        )
        q.train()
        return bool(
            (starts == start).all()
            and (lengths == t).all()
            and torch.equal(hist[:, :t], codes)
        )

    if args.generate_only:
        if args.benchmark:
            q.bfloat16()
            audio.bfloat16()
            original = prompts
            for step, prompts in (
                [("warmup", original[:1])]
                + [(f"solo{i}", [s]) for i, s in enumerate(original)]
                + [("batch", original)]
            ):
                b = len(prompts)
                lens = list(map(len, prompts))
                pos = torch.tensor(lens, device="cuda")
                torch.cuda.empty_cache()
                generate(step)
        else:
            generate("prompt_only")
        return

    params = list(q.parameters()) + list(audio.parameters())
    opt = torch.optim.AdamW(
        [dict(params=q.parameters()), dict(params=audio.parameters())],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )
    elapsed = time.monotonic()
    flags = torch.zeros((b, t + 1), dtype=torch.long, device="cuda")
    flags[:, -1] = 1
    for i in range(1, args.steps + 1):
        scale = min(i / 100, 1) * (
            0.1
            + 0.9
            * (1 + math.cos(math.pi * max(0, i - 100) / max(args.steps - 100, 1)))
            / 2
        )
        for g, lr in zip(opt.param_groups, [2e-5, 3e-4]):
            g["lr"] = scale * lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            text, control, logits = forward(codes)
            logits = logits[:, :t].reshape(b, t, 4, 1024)
            ce = F.cross_entropy(logits.flatten(0, 2), codes.flatten())
            gate = F.cross_entropy(control.flatten(0, 1), flags.flatten())
            loss = (
                ce
                + 0.25 * gate
                + 0.01 * F.cross_entropy(text, torch.full_like(pos, start))
            )
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if i <= 5 or i % 32 == 0:
            print(
                i,
                float(ce.detach()),
                float((logits.argmax(-1) == codes).float().mean()),
                float(gate.detach()),
                float(gn),
                round(time.monotonic() - elapsed, 2),
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
            )
            assert torch.isfinite(loss)
        if args.grouped and i % args.check_every == 0 and i != args.steps:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                text, ctrl, preds = forward(codes)
                ok = (
                    (text.argmax(-1) == start).all()
                    & (ctrl.argmax(-1) == flags).all()
                    & (preds[:, :t].reshape(b, t, 4, -1).argmax(-1) == codes).all()
                )
            print("exact teacher", i, bool(ok))
            if not ok:
                continue
        elif i != args.steps and (args.grouped or i not in {512, 2048}):
            continue
        torch.save(
            dict(q=q.state_dict(), audio=audio.state_dict(), step=i),
            root / "tmp.pt",
        )
        os.replace(root / "tmp.pt", root / "last.pt")
        if generate(i) and args.grouped:
            print("exact free; stopped at", i)
            break


if __name__ == "__main__":
    main()
