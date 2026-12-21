"""Generate a mixed training entry from the frozen four-GPU baseline."""

from pathlib import Path


def build(source):
    def edit(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    edit(
        "def main(a):",
        """def main(a):
    from cross_route import route
    assert a.temporal and a.learned_av and a.audio_code_weight == 0
    assert 0 <= a.cross_keep <= 1""",
    )
    edit(
        "    signature.update(manifests=",
        '    signature["cross_keep"]=a.cross_keep\n    signature.update(manifests=',
    )
    edit(
        '    p.add_argument("--resume",',
        '    p.add_argument("--cross-keep", type=float, required=True)\n    p.add_argument("--resume",',
    )
    edit(
        'experiment_name="learned-av-sttd20"',
        'experiment_name=f"learned-av-cross{a.cross_keep*100:g}-sttd20"',
    )
    edit(
        "        audio = audio_terms(sound.float(), wave, valid, counts)",
        """        audio = audio_terms(sound.float(), wave, valid, counts)
        if kind == "video" and condition is not None:
            condition.audio_grad = torch.autograd.grad(audio, condition, retain_graph=True)[0]""",
    )
    edit(
        "            packed_hidden.backward(proxy.grad)",
        """            # Music contributes only audio, stills and silent spans only visual.
            # Split the losses before the temporal VJP, including cross-span attention.
            audio_parts = []
            for item, h, g in zip(items, conditions, proxy.grad.split(lengths), strict=True):
                if item[0] == "music":
                    audio_parts.append(g)
                elif hasattr(h, "audio_grad"):
                    audio_parts.append(h.audio_grad * (a.audio_weight * world))
                else:
                    audio_parts.append(torch.zeros_like(g))
            route(net, packed_hidden, proxy.grad, torch.cat(audio_parts), a.cross_keep)""",
    )
    edit(
        '        result["train/loss"] = (',
        '        result["train/cross_keep"] = a.cross_keep\n        result["train/loss"] = (',
    )
    edit(
        '    p.add_argument("--cross-keep",',
        '    p.add_argument("--spatial-code",action="store_true")\n    p.add_argument("--cross-keep",',
    )
    edit(
        "    if args.codec_main_scale is None:",
        '    args.spatial_code=args.spatial_code or saved.get("spatial_code",False)\n    if args.codec_main_scale is None:',
    )
    edit(
        "            net=LearnedMedia(attention_residuals=a.attention_residuals).to(device)",
        """            if a.spatial_code:
                from spatial_media import SpatialMedia
                torch.backends.mha.set_fastpath_enabled(False)
                signature["spatial_code"]=True
                net=SpatialMedia(attention_residuals=a.attention_residuals).to(device)
            else:
                net=LearnedMedia(attention_residuals=a.attention_residuals).to(device)""",
    )
    from mixed_quality import instrument

    source = instrument(source)
    compile(source, "sequence_candidate.py", "exec")
    return source


if __name__ == "__main__":
    Path("sequence_candidate.py").write_text(
        build(Path("../learned-av-sttd20/sequence_candidate.py").read_text())
    )
