"""Build research/arch2_parts.md: one row per arch_mixers2 part (ideas 114-160) with where it
goes, its idea number and title from the ledger, the activation memory at batch 16 x 511
(results/mem_arch2_<date>.log) and the stability check (results/stress_arch2_<date>.json).
Run: python experiments/arch2_table.py [--date 20261229]
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = Path(__file__).resolve().parent / "results"


def ledger_titles():
    t = (ROOT / "research" / "qubit" / "ideas.md").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"(?m)^### 案(\d+): (.+)$", t):
        n = int(m.group(1))
        if 114 <= n <= 175:
            sec = t[m.end():t.find("\n### ", m.end())]
            names = re.findall(r"部品名 `([a-z0-9_]+)`", sec) + re.findall(r"部品名 `([a-z0-9_]+)`・`([a-z0-9_]+)`", sec)
            flat = []
            for x in names:
                flat += list(x) if isinstance(x, tuple) else [x]
            for nm in set(flat):
                title = re.sub(r"[(（](?:Claude|皇杞 禱璃)[^()（）]*案[^()（）]*[)）].*$", "", m.group(2)).strip()
                out.setdefault(nm, (n, title))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20261229")
    a = ap.parse_args()
    titles = ledger_titles()
    mem = {}
    log = RES / f"mem_arch2_{a.date}.log"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            m = re.match(r"(?:OK|NG)\s+swiglu\+qbyte\+(\S+)\s+([\d.]+) GB", line)
            if m:
                mem[m.group(1)] = float(m.group(2))
            mb = re.match(r"base swiglu\+qbyte\s+([\d.]+) GB", line)
            if mb:
                mem["__base__"] = float(mb.group(1))
    stress = {}
    for suffix in ("", "_b", "_c", "_c2", "_d"):                   # later runs (re-checks) win
        sj = RES / f"stress_arch2_{a.date}{suffix}.json"
        if sj.exists():
            for r in json.loads(sj.read_text(encoding="utf-8"))["results"]:
                stress[r["kind"].split("+")[-1]] = r
    gpu = {}
    gj = RES / f"gpu_step_arch2_{a.date}.json"
    if gj.exists():
        gpu = {k.split("+")[-1] if k != "swiglu+qbyte" else "__base__": v for k, v in json.loads(gj.read_text(encoding="utf-8")).items()}
    gbase = gpu.get("__base__", {}).get("sec")
    base = stress.get("swiglu+qbyte") or next((r for r in stress.values() if r.get("kind") == "swiglu+qbyte"), None)
    from experiments.arch_mixers2 import ARCHS2, FFNS2, WRAPS2   # noqa: E402
    from experiments.arch_model2 import MODEL2                    # noqa: E402
    rows = []
    for kind in list(ARCHS2) + list(FFNS2) + list(WRAPS2) + list(MODEL2):
        n, title = titles.get(kind, ("", ""))
        where = ("注目" if kind.startswith("arch_") else "FFN" if kind.startswith("ffn_") else
                 "モデル全体" if kind in MODEL2 else "包む")
        r = dict(stress.get(kind, {}))
        if r and r.get("loss_last10") is not None and r["loss_last10"] > 2.720 + 0.5 and "stalled" not in r.get("bad", []):
            r["bad"] = list(r.get("bad", [])) + ["stalled"]        # the rule added at 05:10, applied to older runs
            r["ok"] = False
        st = ("合格" if r.get("ok") else "不合格(" + ",".join(r.get("bad", [])) + ")") if r else "未実施"
        loss = f"{r['loss_last10']:.3f}" if r.get("loss_last10") is not None else ""
        g = gpu.get(kind, {})
        gtxt = ("上限超え" if g.get("oom") else f"{g['sec'] / gbase:.2f} 倍 / {g['peak_gb']:.2f}") if g.get("sec") or g.get("oom") else ""
        rows.append(f"| 案{n} | `{kind}` | {where} | {title} | {mem.get(kind, float('nan')):.2f} | {gtxt} | {st} | {loss} | "
                    f"{r.get('gnorm_max', '')} |")
    bl = f"{base['loss_last10']:.3f}" if base else "?"
    head = ["# arch_mixers2 の部品の一覧(案114〜160)", "",
            f"自動で作った表(`app/experiments/arch2_table.py`)。メモリは本番の大きさ(batch 16、長さ 511)で逆伝播のために持つ量の見積もり"
            f"(`mem_arch2.py`、基準 swiglu+qbyte は {mem.get('__base__', 1.60):.2f} GB)。崩れの検証は `stress_arch2.py`"
            f"(本番のデータ・最適化・bf16、立ち上がりを短くした 120 ステップ。判定は nan / 膨張 / 勾配の上限頼み / 後戻り)。"
            f"最後の損失は 120 ステップでの値で、3000 ステップの結果とは比べられない(基準 swiglu+qbyte は {bl})。", "",
            f"GPU は 1ステップ(batch 16、長さ 511、bf16、AdamW)の時間を基準(swiglu+qbyte、{gbase or 0:.3f} 秒)との比で、"
            "メモリの最大 (GB) と並べた(`gpu_step_arch2.py`、上限 0.4)。", "",
            "| 案 | 部品名 | 場所 | 題 | メモリの見積もり (GB) | GPU の時間 / メモリ (GB) | 崩れの検証 | 最後の損失 | 勾配の最大 |",
            "|---|---|---|---|---|---|---|---|---|"]
    out = ROOT / "research" / "arch2_parts.md"
    out.write_text("\n".join(head + rows) + "\n", encoding="utf-8", newline="\n")
    print(out, len(rows), "rows")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
