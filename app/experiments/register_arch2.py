"""Register the arch_mixers2.py parts (ideas 114-175) so that blend_compare / swap_ffn accept
them: arch_* (ARCHS2), ffn_* (FFNS2) and swapgate (WRAPS2).

It edits two files the night queue reads, so run it only outside 22:45-07:00 (the night
window), never while night_queue2.sh is running:
  ideas_more.py   MORE_WRAPS gets the new names (read from arch_mixers2, so new parts need
                  no second edit)
  arch_mixers.py  apply_arch also calls arch_mixers2.apply_arch2; one architecture at most
                  from ARCHS and ARCHS2 together; 'hyb' works with either

Idempotent (a second run changes nothing). --root picks the app folder to patch (default:
this repository), so it can be tried on a copy first:
  python experiments/register_arch2.py --root <copy of app> [--check]
"""
import argparse
import sys
from pathlib import Path

MARK = "# arch_mixers2 parts (ideas 114-175)"

IDEAS_ADD = f'''

{MARK}: the names live in arch_mixers2.py (registered 2026-12-29 by register_arch2.py)
from experiments.arch_mixers2 import ARCHS2 as _ARCHS2, FFNS2 as _FFNS2, WRAPS2 as _WRAPS2  # noqa: E402
from experiments.arch_model2 import MODEL2 as _MODEL2  # noqa: E402

MORE_WRAPS = MORE_WRAPS + _ARCHS2 + _FFNS2 + _WRAPS2 + _MODEL2
'''

IDEAS_TAIL = f'''


{MARK}: whole-model parts (arch_model2.py) go last, after qbyte and every wrapper
_more_wraps_before_model2 = more_wraps


def more_wraps(model, o, d, n, stage):  # noqa: F811
    _more_wraps_before_model2(model, o, d, n, stage)
    if stage == "outer":
        from experiments.arch_model2 import apply_model2
        apply_model2(model, o)
'''

ARCH_OLD = '''def apply_arch(model, o):
    kinds = [a for a in ARCHS if a in o and a != "hyb"]
    if not kinds:
        if "hyb" in o:
            raise ValueError("hyb needs an arch_* part")
        return model
    if len(kinds) > 1:
        raise ValueError(f"pick one architecture: {kinds}")'''

ARCH_NEW = f'''def apply_arch(model, o):
    {MARK}: apply_arch2 also handles their arch_*, ffn_* and swapgate
    from experiments.arch_mixers2 import ARCHS2, FFNS2, WRAPS2, apply_arch2
    kinds = [a for a in ARCHS if a in o and a != "hyb"]
    kinds2 = [a for a in ARCHS2 if a in o]
    if len(kinds) + len(kinds2) > 1:
        raise ValueError(f"pick one architecture: {{kinds + kinds2}}")
    if not kinds:
        if "hyb" in o and not kinds2:
            raise ValueError("hyb needs an arch_* part")
        if kinds2 or any(p in o for p in FFNS2 + WRAPS2):
            apply_arch2(model, o)
        return model'''

ARCH_TAIL_OLD = '''        elif a == "arch_fnet":
            blk.attn = CausalFNet(d)
    return model'''

ARCH_TAIL_NEW = '''        elif a == "arch_fnet":
            blk.attn = CausalFNet(d)
    from experiments.arch_mixers2 import apply_arch2
    apply_arch2(model, o)                # ffn_* and swapgate on top of an arch_* of this file
    return model'''


def patch(root: Path) -> list:
    done = []
    ideas = root / "experiments" / "ideas_more.py"
    t = ideas.read_text(encoding="utf-8")
    if MARK not in t:
        anchor = t.index("MORE_WRAPS = (")
        depth, i, end = 0, anchor, None                 # find the ")" that closes the tuple
        while True:
            c = t[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
            i += 1
        nl = t.index("\n", end) + 1
        t = t[:nl] + IDEAS_ADD + t[nl:]
        t = t.rstrip("\n") + "\n" + IDEAS_TAIL
        ideas.write_text(t, encoding="utf-8", newline="")
        done.append(str(ideas))
    arch = root / "experiments" / "arch_mixers.py"
    a = arch.read_text(encoding="utf-8")
    if MARK not in a:
        assert a.count(ARCH_OLD) == 1 and a.count(ARCH_TAIL_OLD) == 1, "arch_mixers.py changed: patch by hand"
        a = a.replace(ARCH_OLD, ARCH_NEW).replace(ARCH_TAIL_OLD, ARCH_TAIL_NEW)
        arch.write_text(a, encoding="utf-8", newline="")
        done.append(str(arch))
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--check", action="store_true", help="after patching, build every new kind once")
    args = ap.parse_args()
    root = Path(args.root)
    print("patched:", patch(root) or "nothing (already registered)")
    if args.check:
        sys.path.insert(0, str(root))
        from experiments.arch_mixers2 import ARCHS2, FFNS2, WRAPS2
        from experiments.blend_ffn import parse_spec, swap_ffn
        from pixellm.model import PRESETS, PixelLM, PixelLMConfig
        cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
        from experiments.arch_model2 import MODEL2
        kinds = ([f"swiglu+qbyte+{a}" for a in ARCHS2] + [f"swiglu+qbyte+{f}" for f in FFNS2] +
                 [f"swiglu+qbyte+{m2}" for m2 in MODEL2] +
                 ["swiglu+swapgate", "swiglu+arch_mingru+ffn_mzi", "swiglu+arch_bloch+hyb", "swiglu+arch_mingru",
                  "swiglu+qbyte+qab+bg_prior"])
        bad = []
        for k in kinds:
            parse_spec(k)
            m = swap_ffn(PixelLM(cfg), k)
            names = {type(b.attn).__name__ for b in m.blocks} | {type(b.mlp).__name__ for b in m.blocks}
            print(f"  {k:40s} {sorted(names)}")
        for k in ("swiglu+arch_mingru+arch_bloch", "swiglu+ffn_mzi+ffn_ising"):
            try:
                swap_ffn(PixelLM(cfg), k)
                bad.append(k)
            except ValueError:
                pass
        print("ALL OK" if not bad else f"should have failed: {bad}")
