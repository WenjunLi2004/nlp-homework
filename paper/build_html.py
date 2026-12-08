"""期末说明文档（HTML，左侧目录）：与课程论文使用同一份内容块（build_final_paper.py 导出的 JSON）。

图片以 data URI 内嵌，单个文件即可离线打开；手机宽度下目录折叠到页首，表格可左右滑动。
用法：python paper/build_html.py blocks.json 说明文档.html
"""
from __future__ import annotations

import base64
import html
import json
import re
import sys
from pathlib import Path

SECTIONS = {"背景介绍包括": "一、背景介绍与研究问题", "相关工作的优缺点总结": "二、相关工作的优缺点总结",
            "提出的模型方法的解读": "三、模型方法与扩展设计", "实验结果展示": "四、实验结果与综合分析",
            "将实现的代码和结果上传到Github": "五、代码与结果（GitHub）"}
CSS = """
:root{--bg:#f7f8fa;--fg:#1f2933;--muted:#5f6b7a;--navy:#17365d;--line:#d9dee5;--card:#fff;--accent:#dd8452}
:root:not([data-theme=light]){color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#11161d;--fg:#e6e9ee;--muted:#a3adba;--navy:#9dbbe6;--line:#2d3642;--card:#18202a;color-scheme:dark}}
:root[data-theme=dark]{--bg:#11161d;--fg:#e6e9ee;--muted:#a3adba;--navy:#9dbbe6;--line:#2d3642;--card:#18202a;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.8 "PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
.layout{display:grid;grid-template-columns:260px minmax(0,1fr);max-width:1200px;margin:0 auto}
nav{position:sticky;top:0;align-self:start;height:100vh;overflow:auto;padding:28px 18px;border-right:1px solid var(--line)}
nav h2{font-size:15px;color:var(--navy);margin:0 0 12px}nav a{display:block;color:var(--muted);text-decoration:none;font-size:14px;padding:3px 0}
nav a.sub{padding-left:14px;font-size:13px}nav a:hover{color:var(--navy)}
main{padding:28px 32px 80px;min-width:0}header h1{font-size:26px;color:var(--navy);margin:0 0 6px;line-height:1.4}
header p{color:var(--muted);margin:0 0 20px;font-size:14px}section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 24px;margin:0 0 22px}
h2.sec{font-size:21px;color:var(--navy);margin:4px 0 12px}h3{font-size:17px;margin:18px 0 6px;color:var(--navy)}
p{margin:8px 0;text-indent:2em}.cap{text-align:center;text-indent:0;font-weight:600;font-size:14px;margin-top:16px}
figure{margin:14px 0}figure img{display:block;max-width:100%;height:auto;margin:0 auto;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{text-align:center;font-size:14px;color:var(--muted)}.tw{overflow-x:auto;margin:6px 0 14px}
table{border-collapse:collapse;width:100%;font-size:13.5px;border-top:2px solid var(--fg);border-bottom:2px solid var(--fg)}
th,td{padding:5px 8px;text-align:center;vertical-align:middle;border-bottom:1px solid var(--line);white-space:normal}
th{border-bottom:1px solid var(--fg)}td:first-child,th:first-child{text-align:left}.refs p{text-indent:-2em;padding-left:2em;font-size:14px}
.note{font-size:13px;color:var(--muted);text-indent:0}
@media (max-width:820px){.layout{grid-template-columns:1fr}nav{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line)}
main{padding:18px 16px 60px}section{padding:14px 14px}table{min-width:560px}}
"""


ROOT = Path(__file__).resolve().parent.parent


def img(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    data = base64.b64encode(p.read_bytes()).decode()
    return f"data:image/png;base64,{data}"


def main(blocks_json, out):
    J = json.loads(Path(blocks_json).read_text())
    nav, body = [], []
    for si, (key, items) in enumerate(J["blocks"].items(), 1):
        sid = f"s{si}"
        title = SECTIONS[key]
        nav.append(f'<a href="#{sid}">{html.escape(title)}</a>')
        parts = [f'<section id="{sid}"><h2 class="sec">{html.escape(title)}</h2>']
        for k, it in enumerate(items):
            kind = it[0]
            if kind == "h":
                hid = f"{sid}-{k}"
                nav.append(f'<a class="sub" href="#{hid}">{html.escape(it[1])}</a>')
                parts.append(f'<h3 id="{hid}">{html.escape(it[1])}</h3>')
            elif kind in ("p", "pl"):
                t = html.escape(it[1])
                t = re.sub(r"(https://github\.com/[\w./-]+)", r'<a href="\1">\1</a>', t)
                parts.append(f"<p>{t}</p>")
            elif kind == "table":
                cap, headers, rows = it[1:4]
                th = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
                trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(v)).replace(chr(10), '<br>')}</td>" for v in r) + "</tr>" for r in rows)
                parts.append(f'<p class="cap">{html.escape(cap)}</p><div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>')
            elif kind == "fig":
                _, path, cap, expl = it
                parts.append(f'<figure><img src="{img(path)}" alt="{html.escape(cap)}"><figcaption>{html.escape(cap)}</figcaption></figure><p>{html.escape(expl)}</p>')
        parts.append("</section>")
        body.append("".join(parts))
    nav.append('<a href="#refs">六、参考文献</a>')
    body.append('<section id="refs" class="refs"><h2 class="sec">六、参考文献</h2>' + "".join(f"<p>{html.escape(r)}</p>" for r in J["refs"]) + "</section>")
    st = J["student"]
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>标签层级监督分析</title>'
           f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body>'
           f'<div class="layout"><nav><h2>目录</h2>{"".join(nav)}</nav><main><header><h1>{html.escape(J["title"])}</h1>'
           f'<p>{html.escape(st["姓名"])} · {html.escape(st["学号"])} · {html.escape(st["专业年级"])} · 自然语言处理期末大作业说明文档（与课程论文同源生成）</p></header>'
           f'{"".join(body)}</main></div></body></html>')
    Path(out).write_text(doc)
    print(out, len(doc))


if __name__ == "__main__":
    main(*sys.argv[1:])
