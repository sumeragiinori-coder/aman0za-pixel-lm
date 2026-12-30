"""Build the AmaN0zA research report series (Japanese, academic style) as PDFs.

Sources are Markdown files in src/ (a small subset, converted here so nothing
needs to be installed): # / ## / ### headings (numbered automatically),
paragraphs, - / 1. lists, | tables |, ``` code ```, $$ display equations $$
(Unicode, or raw <math> MathML), **bold**, *italic*, `code`, [text](url),
> notes, and generated blocks:
  {{IDEAS}}            the idea catalogue, from research/qubit/ideas.md
  {{RESULTS:classical}} / {{RESULTS:quantum}} / {{FIG:classical}} / {{FIG:quantum}}
                       tables and SVG charts from app/experiments/results/blend_*.json
  {{SCALE}}            scale_probe results, if any
  {{TOC}}              table of contents with page numbers (two passes)

Output: pdf/*.pdf (PDF outline / bookmarks included) and out/*.html.
Printing uses Microsoft Edge headless (installed with Windows).
Run: python docs/papers/build.py            (all parts)
     python docs/papers/build.py 03          (parts whose file name starts with 03)
"""
from __future__ import annotations

import glob
import html
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # aman0za/
SRC, OUT, PDF = HERE / "src", HERE / "out", HERE / "pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
VERSION = "第1.0版"
STAMP = time.strftime("%Y年%m月%d日")

CSS = (HERE / "style.css").read_text(encoding="utf-8")


# ----------------------------------------------------------------- markdown
def inline(t: str) -> str:
    keep = []

    def stash(s):
        keep.append(s)
        return f"\x00{len(keep) - 1}\x00"

    t = re.sub(r"<math[\s\S]*?</math>", lambda m: stash(m.group(0)), t)
    t = re.sub(r"<(sub|sup|br|span|b|i)\b[^>]*>|</(sub|sup|span|b|i)>", lambda m: stash(m.group(0)), t)
    t = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"), t)
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', t)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], t)


def md_to_html(md: str, numbered=True, toc=None, level_offset=0):
    """returns html; appends (level, number, title, anchor) to toc."""
    out, lines, i = [], md.split("\n"), 0
    cnt = [0, 0, 0, 0]
    para = []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush(); i += 1; continue
        m = re.match(r"^(!?)(#{1,4})\s+(.*)$", s)
        if m:
            flush()
            lv = len(m.group(2)) + level_offset
            title = m.group(3).strip()
            unnum = bool(m.group(1))
            num = ""
            if numbered and not unnum and lv <= 3:
                cnt[lv - 1] += 1
                for k in range(lv, 4):
                    cnt[k] = 0
                num = ".".join(str(c) for c in cnt[:lv])
            anchor = f"h{len(toc) if toc is not None else 0}-{abs(hash(title)) % 10**8}"
            if toc is not None:
                toc.append((lv, num, title, anchor))
            label = f'<span class="num">{num}</span> ' if num else ""
            cls = ' class="chapter"' if lv == 1 else ""
            out.append(f'<h{lv} id="{anchor}"{cls}>{label}{inline(title)}</h{lv}>')
            i += 1; continue
        if s.startswith("```"):
            flush()
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                buf.append(lines[j]); j += 1
            out.append("<pre>" + html.escape("\n".join(buf)) + "</pre>")
            i = j + 1; continue
        if s.startswith("$$"):
            flush()
            body = s[2:]
            j = i
            if body.endswith("$$") and len(body) >= 2:
                body = body[:-2]
            else:
                buf = [body]
                j = i + 1
                while j < len(lines) and not lines[j].strip().endswith("$$"):
                    buf.append(lines[j].strip()); j += 1
                if j < len(lines):
                    buf.append(lines[j].strip()[:-2])
                body = "<br>".join(b for b in buf if b)
            out.append(f'<div class="eq">{inline(body)}</div>')
            i = j + 1; continue
        if re.match(r"^<(p|div|figure|table|svg)[ >]", s):     # raw HTML block (captions etc.)
            flush()
            out.append(s)
            i += 1; continue
        if s.startswith("{{") and s.endswith("}}"):
            flush()
            out.append(s)          # generated block, filled later
            i += 1; continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip()); i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            head, body = cells[0], [r for r in cells[1:] if not re.match(r"^:?-{2,}:?$", r[0] or "--")]
            al = []
            if len(cells) > 1 and all(re.match(r"^:?-+:?$", c or "-") for c in cells[1]):
                al = ["right" if c.endswith(":") and not c.startswith(":") else "center" if c.startswith(":") and c.endswith(":") else "left" for c in cells[1]]
            sty = lambda k: f' style="text-align:{al[k]}"' if k < len(al) and al[k] != "left" else ""
            t = "<table><thead><tr>" + "".join(f"<th{sty(k)}>{inline(c)}</th>" for k, c in enumerate(head)) + "</tr></thead><tbody>"
            t += "".join("<tr>" + "".join(f"<td{sty(k)}>{inline(c)}</td>" for k, c in enumerate(r)) + "</tr>" for r in body)
            out.append(t + "</tbody></table>")
            continue
        if s.startswith(">"):
            flush()
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip()); i += 1
            out.append('<div class="note">' + inline(" ".join(buf)) + "</div>")
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
        if m:
            flush()
            out.append(render_list(lines, i))
            while i < len(lines) and (re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) or
                                      (lines[i].startswith("  ") and lines[i].strip())):
                i += 1
            continue
        para.append(s)
        i += 1
    flush()
    return "\n".join(out)


def render_list(lines, i):
    items = []           # (indent, ordered, text)
    while i < len(lines):
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
        if m:
            items.append([len(m.group(1)), m.group(2)[0].isdigit(), m.group(3)])
        elif lines[i].startswith("  ") and lines[i].strip() and items:
            items[-1][2] += " " + lines[i].strip()
        else:
            break
        i += 1

    def build(k, ind):
        tag = "ol" if items[k][1] else "ul"
        h = [f"<{tag}>"]
        while k < len(items) and items[k][0] >= ind:
            if items[k][0] > ind:
                sub, k = build(k, items[k][0])
                h[-1] = h[-1].replace("</li>", "") + sub + "</li>"
                continue
            h.append(f"<li>{inline(items[k][2])}</li>")
            k += 1
        h.append(f"</{tag}>")
        return "".join(h), k

    return build(0, items[0][0])[0]


# ------------------------------------------------------------ generated data
def load_results():
    cls, q, state = {}, {}, {}
    for f in sorted(glob.glob(str(ROOT / "app/experiments/results/blend_*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for r in d.get("results", []):
            if "error" in r or "final_eval_bpb" not in r or "~" in r["kind"]:   # "~muon": proposal-system runs
                continue
            (q if "qbyte" in r["kind"].split("+") else cls)[r["kind"]] = r
        if any("qbyte" in r.get("kind", "") for r in d.get("results", [])):
            state = {"state": d.get("state", {}), "queue": d.get("args", {}).get("kinds", "").split(",")}
    return cls, q, state


def seed_stats():
    """seed statistics (app/experiments/stats.py), recomputed from the results files."""
    sys.path.insert(0, str(ROOT / "app/experiments"))
    import stats
    return stats, stats.compute()


def mean_rows(quantum):
    """one row per kind: the mean over its seeds (parts are sorted, so their order has no meaning)."""
    stats, _ = seed_stats()
    rows = []
    for k, v in stats.load().items():
        if ("qbyte" in k.split("+")) != quantum:
            continue
        y = [r["final_eval_bpb"] for r in v.values()]
        r = v.get(0) or next(iter(v.values()))
        rows.append({**r, "kind": k, "n": len(y), "mean": sum(y) / len(y), "lo": min(y), "hi": max(y)})
    return sorted(rows, key=lambda r: r["mean"])


def seeds_table(which="groups"):
    _, d = seed_stats()
    h = []
    R = "style='text-align:right'"
    for base in ("swiglu", "blend"):
        g = d[which][base]
        if not g:
            continue
        sds = "".join(f"<th {R}>種 {s}</th>" for s in g["seeds"])
        h.append(f'<table class="small"><thead><tr><th>種類(土台 {base})</th><th {R}>平均 bpb</th><th {R}>差の平均</th>{sds}'
                 f'<th {R}>p(補正前)</th><th {R}>p(Holm 補正)</th></tr></thead><tbody>')
        for r in g["rows"]:
            ctl = r["p"] is None
            sig = (not ctl) and r["p_holm"] < 0.05
            b, e = ("<b>", "</b>") if sig else ("", "")
            h.append(f"<tr><td>{b}<code>{html.escape(r['kind'])}</code>{e}</td><td {R}>{r['mean']:.4f}</td>"
                     + (f"<td {R}>基準</td>" if ctl else f"<td {R}>{b}{r['mean_diff']:+.4f}{e}</td>")
                     + "".join(f"<td {R}>{'—' if ctl else format(x, '+.4f')}</td>" for x in r["diff"])
                     + (f"<td {R}>—</td><td {R}>—</td></tr>" if ctl else f"<td {R}>{r['p']:.4f}</td><td {R}>{b}{r['p_holm']:.3f}{e}</td></tr>"))
        h.append(f"</tbody></table><p class='caption'>{base}: 種類 × シードの残差の標準偏差 {g['residual_sd']:.4f}"
                 f"(自由度 {g['df']})、差の 95% 区間の半幅 ±{g['ci95_half']:.4f}(補正前)。</p>")
    return "".join(h)


def control_table():
    _, d = seed_stats()
    c, new = d["control"]["primary"], d["control"]["new_seeds_only"]
    R = "style='text-align:right'"
    pf = lambda p: "&lt; 0.0001" if p < 1e-4 else f"{p:.4f}"
    if "missing" in c:
        return f'<p class="caption">(対照の実験は、あと {len(c["missing"])} 回の学習が必要。)</p>'
    h = [f"<table class='small'><thead><tr><th>比べる組(左 − 右)</th><th {R}>差の平均</th>" + "".join(f"<th {R}>種 {s}</th>" for s in c["seeds"])
         + f"<th {R}>p(Holm 補正)</th><th {R}>シード 3〜6 だけの差(p)</th></tr></thead><tbody>"]
    for r, n in zip(c["rows"], new["rows"]):
        b, e = ("<b>", "</b>") if r["p_holm"] < 0.05 else ("", "")
        nm = lambda k: html.escape(k.replace("swiglu+", ""))
        h.append(f"<tr><td><code>{nm(r['a'])}</code> − <code>{nm(r['b'])}</code></td><td {R}>{b}{r['mean_diff']:+.4f}{e}</td>"
                 + "".join(f"<td {R}>{x:+.3f}</td>" for x in r["diff"])
                 + f"<td {R}>{b}{pf(r['p_holm'])}{e}</td><td {R}>{n['mean_diff']:+.4f}({pf(n['p_holm'])})</td></tr>")
    h.append(f"</tbody></table><p class='caption'>残差の標準偏差 {c['residual_sd']:.4f}(自由度 {c['df']})、差の 95% 区間の半幅 ±{c['ci95_half']:.4f}(補正前)。</p>")
    return "".join(h)


def qpairs_table():
    _, d = seed_stats()
    R = "style='text-align:right'"
    h = [f'<table class="small"><thead><tr><th>部品(古典の側)</th><th {R}>古典</th><th {R}>+qbyte</th><th {R}>差</th><th {R}>学習時間の比</th></tr></thead><tbody>']
    for r in d["quantum_pairs"]:
        h.append(f"<tr><td><code>{html.escape(r['kind'])}</code></td><td {R}>{r['classical']:.4f}</td><td {R}>{r['quantum']:.4f}</td>"
                 f"<td {R}>{r['diff']:+.4f}</td><td {R}>{r['time_ratio']:.1f} 倍</td></tr>")
    return "".join(h) + "</tbody></table>"


def study_table(key):
    """planned two-way studies other than the main control study: gravity (案20-23) and parts alone on SwiGLU."""
    _, d = seed_stats()
    c = d["control"][key]
    R = "style='text-align:right'"
    if "missing" in c:
        return f'<p class="caption">(この比較は、あと {len(c["missing"])} 回の学習が必要。)</p>'
    h = [f"<table class='small'><thead><tr><th>種類</th><th {R}>swiglu との差</th>" + "".join(f"<th {R}>種 {s}</th>" for s in c["seeds"])
         + f"<th {R}>p(Holm 補正)</th></tr></thead><tbody>"]
    for r in sorted(c["rows"], key=lambda r: r["mean_diff"]):
        b, e = ("<b>", "</b>") if r["p_holm"] < 0.05 else ("", "")
        h.append(f"<tr><td><code>{html.escape(r['a'])}</code></td><td {R}>{b}{r['mean_diff']:+.4f}{e}</td>"
                 + "".join(f"<td {R}>{x:+.3f}</td>" for x in r["diff"])
                 + f"<td {R}>{b}{'&lt; 0.001' if r['p_holm'] < 1e-3 else format(r['p_holm'], '.3f')}{e}</td></tr>")
    h.append(f"</tbody></table><p class='caption'>残差の標準偏差 {c['residual_sd']:.4f}(自由度 {c['df']})、"
             f"差の 95% 区間の半幅 ±{c['ci95_half']:.4f}(補正前)。</p>")
    return "".join(h)


def paired_table():
    """qbyte seed study: paired t test on the seeds both kinds share."""
    _, d = seed_stats()
    R = "style='text-align:right'"
    h = [f"<table class='small'><thead><tr><th>比べる組(左 − 右)</th><th {R}>シード</th><th {R}>差の平均</th>"
         f"<th {R}>95% 区間</th><th {R}>左が悪い回数</th><th {R}>p(両側)</th></tr></thead><tbody>"]
    for r in d["paired"]:
        if "diff" not in r:
            continue
        nm = lambda k: html.escape(k.replace("swiglu+", ""))
        ss = f"{r['seeds'][0]}〜{r['seeds'][-1]}" if r["seeds"] == list(range(r["seeds"][0], r["seeds"][-1] + 1)) else ",".join(map(str, r["seeds"]))
        b, e = ("<b>", "</b>") if r["p"] is not None and r["p"] < 0.05 else ("", "")
        h.append(f"<tr><td><code>{nm(r['a'])}</code> − <code>{nm(r['b'])}</code></td><td {R}>{ss}({len(r['seeds'])} 回)</td>"
                 f"<td {R}>{b}{r['mean_diff']:+.4f}{e}</td><td {R}>±{r['ci95_half']:.4f}</td><td {R}>{r['worse']} / {len(r['seeds'])}</td>"
                 f"<td {R}>{b}{r['p']:.4f}{e}</td></tr>")
    return "".join(h) + "</tbody></table>"


ARCHS = ["arch_griffin", "arch_rwkv", "arch_mamba2", "arch_xlstm", "arch_retnet", "arch_ttt", "arch_qsann", "arch_fnet", "arch_mingru"]


def arch_table():
    """the attention replacements (memo of 2026-12-10), seed 0, each alone / +qbyte / +twist+qbyte+qtwist."""
    stats, d = seed_stats()
    runs = stats.load()
    base = runs["swiglu"][0]["final_eval_bpb"]
    div = {stats.canon(x["kind"])[0] for x in d["diverged"]}
    R = "style='text-align:right'"
    v = lambda k: runs.get(stats.canon(k)[0], {}).get(0)
    h = [f"<table class='small'><thead><tr><th>注目の代わり</th><th {R}>単独</th><th {R}>swiglu との差</th><th {R}>+qbyte</th>"
         f"<th {R}>+ねじれ+qbyte+qtwist</th><th {R}>パラメータ</th><th {R}>時間(秒)</th></tr></thead><tbody>"
         f"<tr><td>(なし:通常の注目)</td><td {R}>{base:.4f}</td><td {R}>基準</td><td {R}>{runs['swiglu+qbyte'][0]['final_eval_bpb']:.4f}</td>"
         f"<td {R}>{runs[stats.canon('swiglu+twist_depth+qbyte+qtwist')[0]][0]['final_eval_bpb']:.4f}</td>"
         f"<td {R}>{runs['swiglu'][0]['params']:,}</td><td {R}>{runs['swiglu'][0]['seconds']}</td></tr>"]
    for a in ARCHS:
        ks = [f"swiglu+{a}", f"swiglu+{a}+qbyte", f"swiglu+{a}+twist_depth+qbyte+qtwist"]
        cell = lambda k: (f"{v(k)['final_eval_bpb']:.4f}" + ("*" if stats.canon(k)[0] in div else "")) if v(k) else ("発散" if stats.canon(k)[0] in div else "—")
        r0 = v(ks[0])
        dd = f"{r0['final_eval_bpb'] - base:+.4f}" if r0 else "—"
        h.append(f"<tr><td><code>{a.replace('arch_', '')}</code></td><td {R}>{cell(ks[0])}</td><td {R}>{dd}</td><td {R}>{cell(ks[1])}</td>"
                 f"<td {R}>{cell(ks[2])}</td><td {R}>{r0['params']:,}</td><td {R}>{r0['seconds']}</td></tr>" if r0 else
                 f"<tr><td><code>{a.replace('arch_', '')}</code></td><td {R}>{cell(ks[0])}</td><td {R}>—</td><td {R}>{cell(ks[1])}</td>"
                 f"<td {R}>{cell(ks[2])}</td><td {R}>—</td><td {R}>—</td></tr>")
    return "".join(h) + "</tbody></table>"


FMTS = ["fmt_unit", "fmt_cmul", "fmt_phase", "fmt_vq", "fmt_vqn"]


def fmt_table():
    """internal data formats (案77, memo of 2026-12-11), seed 0."""
    stats, _ = seed_stats()
    runs = stats.load()
    base = runs["swiglu"][0]["final_eval_bpb"]
    R = "style='text-align:right'"
    h = [f"<table class='small'><thead><tr><th>内部の形式</th><th {R}>単独</th><th {R}>swiglu との差</th><th {R}>+qbyte</th>"
         f"<th {R}>VRAM(GB)</th><th {R}>使われた符号(1〜4 層、256 個中)</th></tr></thead><tbody>"]
    for f in FMTS:
        a, q = runs.get(f"swiglu+{f}", {}).get(0), runs.get(stats.canon(f"swiglu+{f}+qbyte")[0], {}).get(0)
        use = "—"
        if a and a.get("vq_by_layer"):
            use = " / ".join(f"{x['codes_in_use_per_group']:.0f}" for x in a["vq_by_layer"])
            top = [x["top16_share"] for x in a["vq_by_layer"] if "top16_share" in x]
            use += f"(上位 16 個の割合 {sum(top) / len(top):.2f})" if top else "(移動平均で数えた値、多めに出る)"
        h.append(f"<tr><td><code>{f}</code></td><td {R}>{a['final_eval_bpb']:.4f}</td><td {R}>{a['final_eval_bpb'] - base:+.4f}</td>"
                 f"<td {R}>{q['final_eval_bpb']:.4f}</td><td {R}>{a.get('peak_vram_gb', 0):.2f}</td><td {R}>{use}</td></tr>" if a and q else
                 f"<tr><td><code>{f}</code></td><td {R}>{a['final_eval_bpb']:.4f}</td><td {R}>{a['final_eval_bpb'] - base:+.4f}</td><td {R}>(夜間に実行中)</td><td {R}>{a.get('peak_vram_gb', 0):.2f}</td><td {R}>{use}</td></tr>" if a else
                 f"<tr><td><code>{f}</code></td><td {R} colspan='5'>(夜間に実行中)</td></tr>")
    return "".join(h) + "</tbody></table>"


def counts():
    stats, d = seed_stats()
    runs = stats.load()
    q = [k for k in runs if "qbyte" in k.split("+")]
    return {"{{N_RUNS}}": d["runs"], "{{N_KINDS}}": d["kinds"], "{{N_CLS}}": len(runs) - len(q), "{{N_Q}}": len(q),
            "{{N_SEED3}}": sum(len(v) >= 3 for v in runs.values()), "{{DATE}}": time.strftime("%Y-%m-%d")}


OLD = {"blend+neg": "blend_neg", "blend+tri": "blend_tri", "blend+quad": "blend_quad"}


def results_table(kind):
    cls, q, st = load_results()
    if kind == "classical":
        rows = mean_rows(False)
        base = {r["kind"]: r["mean"] for r in rows}
        h = ['<table class="small"><thead><tr><th>順位</th><th>種類</th><th style="text-align:right">FFN パラメータ</th>'
             '<th style="text-align:right">回数</th><th style="text-align:right">平均 bpb</th><th style="text-align:right">none との差</th>'
             '<th style="text-align:right">VRAM(GB)</th><th style="text-align:right">時間(秒)</th></tr></thead><tbody>']
        for n, r in enumerate(rows, 1):
            dn = r["mean"] - base.get("none", float("nan"))
            h.append(f"<tr><td>{n}</td><td><code>{html.escape(r['kind'])}</code></td><td style='text-align:right'>{r['ffn_params']:,}</td>"
                     f"<td style='text-align:right'>{r['n']}</td><td style='text-align:right'>{r['mean']:.4f}</td><td style='text-align:right'>{dn:+.4f}</td>"
                     f"<td style='text-align:right'>{r.get('peak_vram_gb', 0):.2f}</td><td style='text-align:right'>{r.get('seconds', 0)}</td></tr>")
        h.append("</tbody></table>")
        return "".join(h)
    if kind == "quantum":
        queue = [k for k in st.get("queue", []) if "qbyte" in k.split("+")]
        done = [k for k in queue if k in q]
        h = [f'<p class="caption">量子回路シミュレーションの進み具合: {len(done)} / {len(queue)} 種類が終了'
             + ('(予約したものはすべて終了)。</p>' if len(done) == len(queue) else '(本版の作成時点。残りは夜間に実行中)。</p>')]
        if not done:
            return "".join(h)
        h.append('<table class="small"><thead><tr><th>種類</th><th style="text-align:right">eval bpb</th>'
                 '<th style="text-align:right">古典版との差</th><th style="text-align:right">ゲート R / G / B</th>'
                 '<th style="text-align:right">もつれ R / G / B(ビット)</th></tr></thead><tbody>')
        qmodes = seed_stats()[0].QMODES
        for k in done:
            r = q[k]
            c = "+".join(p for p in k.split("+") if p != "qbyte" and p not in qmodes)
            cr = cls.get(c) or cls.get(OLD.get(c, ""))
            dc = f"{r['final_eval_bpb'] - cr['final_eval_bpb']:+.4f}" if cr else "—"
            hs = r.get("qubit_heads_RGB", [])
            g = " / ".join(f"{x.get('gate', 0):.3f}" for x in hs) or "—"
            e = " / ".join(f"{x.get('entropy_top4_vs_rest', x.get('entropy_top4_vs_bottom4', 0)):.2f}" for x in hs) or "—"
            h.append(f"<tr><td><code>{html.escape(k)}</code></td><td style='text-align:right'>{r['final_eval_bpb']:.4f}</td>"
                     f"<td style='text-align:right'>{dc}</td><td style='text-align:right'>{g}</td><td style='text-align:right'>{e}</td></tr>")
        h.append("</tbody></table>")
        return "".join(h)
    return ""


def bar_svg(items, ref=None, w=640, title=""):
    """items: [(label, value)] sorted; horizontal bars, smaller = better."""
    if not items:
        return '<p class="caption">(データなし)</p>'
    vals = [v for _, v in items]
    lo, hi = min(vals) - 0.02, max(vals) + 0.02
    rowh, L, R = (13 if len(items) <= 50 else 11.5), 210, 60     # long figures must leave room for the caption
    H = rowh * len(items) + 30
    X = lambda v: L + (v - lo) / (hi - lo) * (w - L - R)
    g = [f'<svg viewBox="0 0 {w} {H}" class="fig" xmlns="http://www.w3.org/2000/svg">']
    for k, (lab, v) in enumerate(items):
        y = 10 + k * rowh
        col = "#3b6fb6" if "qbyte" not in lab else "#7a4bb3"
        g.append(f'<text x="{L - 4}" y="{y + 9}" text-anchor="end" font-size="8.5">{html.escape(lab)}</text>')
        g.append(f'<rect x="{L}" y="{y + 1}" width="{max(0.5, X(v) - L):.1f}" height="{rowh - 3}" fill="{col}"/>')
        g.append(f'<text x="{X(v) + 3:.1f}" y="{y + 9}" font-size="8">{v:.4f}</text>')
    for name, v in (ref or {}).items():
        if lo <= v <= hi:
            g.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="6" y2="{H - 18}" stroke="#c0392b" stroke-dasharray="3 2"/>'
                     f'<text x="{X(v):.1f}" y="{H - 6}" font-size="8" text-anchor="middle" fill="#c0392b">{html.escape(name)}</text>')
    g.append("</svg>")
    return "".join(g)


def figure(kind):
    cls, q, _ = load_results()
    if kind == "classical":
        rows = mean_rows(False)
        items = [(r["kind"], r["mean"]) for r in rows if r["mean"] < 2.3]      # the far outliers are in the table
        ref = {r["kind"]: r["mean"] for r in rows if r["kind"] in ("swiglu", "none")}
        return bar_svg(items, ref)
    if kind == "quantum":
        items = sorted(((k, r["final_eval_bpb"]) for k, r in q.items()), key=lambda t: t[1])
        ref = {k: cls[k]["final_eval_bpb"] for k in ("swiglu", "none") if k in cls}
        return bar_svg(items, ref)
    return ""


def ideas_markdown():
    """the idea catalogue as Markdown, grouped by 区分 (one unnumbered ### heading per idea, so each idea is in the TOC)."""
    md = (ROOT / "research/qubit/ideas.md").read_text(encoding="utf-8")
    md = re.split(r"(?m)^## (?:土台モデル計画|比較実験)", md)[0]
    groups = {"理論": [], "構造": [], "測定": [], "実装": [], "その他": []}
    for blk in re.split(r"(?m)^### ", md)[1:]:
        title, _, body = blk.partition("\n")
        m = re.match(r"案(\d+)[:：]\s*(.*)", title)
        if not m:
            continue
        body = re.sub(r"(?m)^- \*\*(.+?)\*\*[:：]\s*", r"- **\1**: ", body.strip())
        g = re.search(r"\*\*区分\*\*[:：]\s*(理論|構造|測定|実装)", body)      # 区分 may go on: 構造(…)
        groups[g.group(1) if g else "その他"].append(f"!### 案{m.group(1)} {m.group(2)}\n\n{body}\n")
    return "\n".join(f"## {g}の案({len(v)}件)\n\n" + "\n".join(v) for g, v in groups.items() if v)


def ideas_catalog():
    md = (ROOT / "research/qubit/ideas.md").read_text(encoding="utf-8")
    md = re.split(r"(?m)^## (?:土台モデル計画|比較実験)", md)[0]
    blocks = re.split(r"(?m)^### ", md)[1:]
    out = []
    for b in blocks:
        title, _, body = b.partition("\n")
        m = re.match(r"案(\d+)[:：]\s*(.*)", title)
        if not m:
            continue
        body = re.sub(r"(?m)^- \*\*(.+?)\*\*[:：]\s*", r"- **\1**: ", body.strip())
        out.append(f"### 案{m.group(1)} {m.group(2)}\n\n{body}\n")
    return md_to_html("\n".join(out), numbered=False, toc=None, level_offset=0)


def interactions_block():
    """案42: the interaction map, recomputed from the results files."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("an", ROOT / "app/experiments/analyze.py")
    an = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "app"))
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(an)
        rows = an.interactions()
    if not rows:
        return '<p class="caption">(組み合わせの相互作用を計算できる組がまだない。)</p>'
    h = ['<table class="small"><thead><tr><th>部品 A</th><th>部品 B</th><th>文脈(共通の土台と部品)</th>'
         '<th style="text-align:right">相互作用 I</th><th style="text-align:right">回数</th><th style="text-align:right">A+B</th>'
         '<th style="text-align:right">A</th><th style="text-align:right">B</th><th style="text-align:right">文脈</th></tr></thead><tbody>']
    for r in rows:
        h.append(f"<tr><td><code>{html.escape(r['A'])}</code></td><td><code>{html.escape(r['B'])}</code></td>"
                 f"<td><code>{html.escape(r['context'])}</code></td><td style='text-align:right'>{r['interaction']:+.4f}</td><td style='text-align:right'>{len(r['seeds'])}</td>"
                 f"<td style='text-align:right'>{r['bpb']:.4f}</td><td style='text-align:right'>{r['bpb_A']:.4f}</td>"
                 f"<td style='text-align:right'>{r['bpb_B']:.4f}</td><td style='text-align:right'>{r['bpb_context']:.4f}</td></tr>")
    h.append("</tbody></table>")
    return "".join(h)


def qanalysis_block():
    """案43・63・65: analysis of the trained circuits (results/quantum_analysis.json), summarised per colour."""
    import statistics as S
    f = ROOT / "app/experiments/results/quantum_analysis.json"
    if not f.exists():
        return ('<p class="caption">(学習後の量子回路の解析は、夜間の実験で保存されるモデルがそろってから '
                '<code>python app/experiments/analyze.py quantum</code> で行う。本版の作成時点では未実施。)</p>')
    rep = json.loads(f.read_text(encoding="utf-8"))
    ok = [r for r in rep if not r.get("skipped")]
    R = "style='text-align:right'"
    h = [f'<table class="small"><thead><tr><th>色</th><th {R}>モデル数</th><th {R}>ゲートの大きさ(中央値)</th>'
         f'<th {R}>有効な次元 /256(中央値、範囲)</th><th {R}>CHSH の最大(中央値 / 最大)</th>'
         f'<th {R}>ベルを破る対 /28(中央値)</th><th {R}>信号の漏れ(最大)</th></tr></thead><tbody>']
    for c, name in enumerate("RGB"):
        ch = [r["channels"][c] for r in ok if len(r.get("channels", [])) == 3 and r["channels"][c].get("quantum")]
        if not ch:
            continue
        rk = [v["effective_rank_of_256"] for v in ch]
        cm = [v["chsh_best_mean_max"][1] for v in ch]
        h.append(f"<tr><td>{name}</td><td {R}>{len(ch)}</td><td {R}>{S.median(abs(v['gate']) for v in ch):.2f}</td>"
                 f"<td {R}>{S.median(rk):.0f}({min(rk):.0f}〜{max(rk):.0f})</td><td {R}>{S.median(cm):.2f} / {max(cm):.2f}</td>"
                 f"<td {R}>{S.median(v['pairs_violating_bell_(max>2)'] for v in ch):.0f}</td>"
                 f"<td {R}>{max(float(v['no_signalling_largest_change']) for v in ch):.1e}</td></tr>")
    h.append("</tbody></table>")
    sk = [r["kind"] for r in rep if r.get("skipped")]
    h.append(f'<p class="caption">表 13 学習後の量子回路の解析(保存された {len(rep)} 個のモデルのうち {len(ok)} 個。'
             + (f"重みが発散した {len(sk)} 個(" + "、".join(f"<code>{html.escape(k)}</code>" for k in sk) + ")は除いた。" if sk else "")
             + '種類ごとの値は <code>results/quantum_analysis.json</code>。)</p>')
    return "".join(h)

def scale_block():
    fs = sorted(glob.glob(str(ROOT / "app/experiments/results/scale_*.json")))
    if not fs:
        return '<p class="caption">(大きさを変えた比較 scale_probe は、本版の作成時点では未実施。)</p>'
    d = json.loads(Path(fs[-1]).read_text(encoding="utf-8"))
    s = d.get("summary", {})
    rows = ["<table class='small'><thead><tr><th>種類</th><th>点(パラメータ数: 平均 bpb, シード間の幅)</th>"
            "<th>当てはめ a·N^−b</th><th>1億</th><th>10億</th><th>90億</th></tr></thead><tbody>"]
    for k, v in s.get("kinds", {}).items():
        pts = "; ".join(f"{p['params']:,}: {p['mean']:.3f} (±{p['seed_spread']:.3f})" for p in v["points"])
        f = v.get("fit") or {}
        rows.append(f"<tr><td><code>{html.escape(k)}</code></td><td>{pts}</td><td>{f.get('a', '—')}, {f.get('b', '—')}</td>"
                    f"<td>{f.get('100M', '—')}</td><td>{f.get('1B', '—')}</td><td>{f.get('9B', '—')}</td></tr>")
    rows.append("</tbody></table>")
    return "".join(rows)


# ------------------------------------------------------------------ assemble
def page(title, subtitle, body, toc_html):
    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{CSS}</style></head><body>
<section class="cover"><div class="series">AmaN0zA 研究報告シリーズ</div><h1 class="title">{html.escape(title)}</h1>
<div class="subtitle">{html.escape(subtitle)}</div>
<div class="meta">{VERSION} ・ {STAMP}<br>AmaN0zA プロジェクト(執筆支援: Claude Opus 5.5 / Anthropic)</div></section>
<section class="toc"><h2 class="toch">目次</h2>{toc_html}</section>
{body}</body></html>"""


def toc_html(toc, pages=None):
    rows = []
    for lv, num, title, anchor in toc:
        if lv > 2:
            continue
        pg = pages.get(anchor, "") if pages else ""
        rows.append(f'<div class="t{lv}"><a href="#{anchor}"><span class="tn">{num}</span>'
                    f'<span class="tt">{inline(title)}</span><span class="tp">{pg}</span></a></div>')
    return "".join(rows)


def print_pdf(html_path: Path, pdf_path: Path):
    prof = OUT / f"_edge_{html_path.stem}"      # own profile, so parts can be built in parallel
    url = html_path.resolve().as_uri()
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={prof}", f"--print-to-pdf={pdf_path}", url],
                   check=True, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            return
        time.sleep(0.5)
    raise RuntimeError(f"no PDF for {html_path}")


def heading_pages(pdf_path, toc):
    import pymupdf
    doc = pymupdf.open(pdf_path)
    texts = [p.get_text() for p in doc]
    found, start = {}, 2   # skip cover + toc pages
    for lv, num, title, anchor in toc:
        key = re.sub(r"<[^>]+>|\*\*|`", "", title)[:18]
        probe = (num + " " + key).strip() if num else key
        for pi in range(start, len(texts)):
            t = texts[pi].replace("\n", " ")
            if probe in t or (num and key in t and num in t):
                found[anchor] = pi + 1
                start = pi
                break
    doc.close()
    return found


def add_outline(pdf_path, toc, pages):
    import pymupdf
    doc = pymupdf.open(pdf_path)
    outline = [[1, "目次", 2]]
    for lv, num, title, anchor in toc:
        if anchor in pages:
            outline.append([min(lv, 3), (num + " " if num else "") + re.sub(r"<[^>]+>|\*\*|`", "", title), pages[anchor]])
    # outline levels must not jump by more than one
    fixed, prev = [], 0
    for lv, t, p in outline:
        lv = min(lv, prev + 1)
        fixed.append([lv, t, p]); prev = lv
    doc.set_toc(fixed)
    doc.saveIncr() if False else doc.save(str(pdf_path) + ".tmp", garbage=3, deflate=True)
    doc.close()
    os.replace(str(pdf_path) + ".tmp", pdf_path)


def build(src: Path):
    md = src.read_text(encoding="utf-8")
    meta = dict(re.findall(r"(?m)^<!--\s*(title|subtitle|out)\s*:\s*(.*?)\s*-->$", md))
    for k, v in counts().items():
        md = md.replace(k, str(v))
        meta = {a: b.replace(k, str(v)) for a, b in meta.items()}
    md = re.sub(r"(?m)^<!--.*?-->$", "", md)
    if "{{IDEAS}}" in md:
        md = md.replace("{{IDEAS}}", ideas_markdown())
    toc = []
    body = md_to_html(md, numbered=True, toc=toc)
    gen = {"{{IDEAS}}": ideas_catalog, "{{RESULTS:classical}}": lambda: results_table("classical"),
           "{{RESULTS:quantum}}": lambda: results_table("quantum"), "{{FIG:classical}}": lambda: figure("classical"),
           "{{FIG:quantum}}": lambda: figure("quantum"), "{{SCALE}}": scale_block,
           "{{SEEDS}}": seeds_table, "{{CONFIRM}}": lambda: seeds_table("confirm"), "{{QPAIRS}}": qpairs_table, "{{CONTROL}}": control_table,
           "{{INTERACTIONS}}": interactions_block, "{{QANALYSIS}}": qanalysis_block,
           "{{GRAVITY}}": lambda: study_table("gravity"), "{{ALONE}}": lambda: study_table("alone"),
           "{{PAIRED}}": paired_table, "{{ARCH}}": arch_table, "{{FMT}}": fmt_table}
    for k, f in gen.items():
        if k in body:
            body = body.replace(k, f())
    name = meta.get("out", src.stem)
    OUT.mkdir(exist_ok=True); PDF.mkdir(exist_ok=True)
    hp, pp = OUT / f"{name}.html", PDF / f"{name}.pdf"
    for _ in range(2):     # pass 1: find pages, pass 2: print toc with page numbers
        pages = heading_pages(pp, toc) if pp.exists() and _ == 1 else None
        hp.write_text(page(meta.get("title", name), meta.get("subtitle", ""), body, toc_html(toc, pages)), encoding="utf-8")
        if pp.exists():
            pp.unlink()
        print_pdf(hp, pp)
    pages = heading_pages(pp, toc)
    add_outline(pp, toc, pages)
    import pymupdf
    n = pymupdf.open(pp).page_count
    print(f"{pp.name}: {n} pages, {len(pages)}/{len(toc)} headings located")


if __name__ == "__main__":
    sel = sys.argv[1:] or [""]
    for f in sorted(SRC.glob("*.md")):
        if any(f.name.startswith(s) for s in sel):
            build(f)
