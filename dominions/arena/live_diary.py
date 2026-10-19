"""Serve the live-play diary (`arena/live_play.py`'s transcript.md) as one HTML page over the
tailnet, so the person reviewing turns in the client can read the harness's reasoning in a
browser (user 2026-09-05). One tab per turn across the top, the latest open; a turn written
more than once (a runner restart) shows only its newest entry. The page refreshes itself and
keeps the open tab (the URL hash).

    python -m dominions.arena.live_diary --transcript <work>/transcript.md --port 18702
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STYLE = """body{font:15px/1.45 -apple-system,Helvetica,sans-serif;max-width:60em;margin:1.5em auto;padding:0 1em;color:#222}
h1{border-top:3px solid #444;padding-top:.6em;margin-top:1.4em}h2{color:#444}h3{color:#666}
code{background:#f3f3f3;padding:0 .2em}pre{background:#f3f3f3;padding:.6em;overflow-x:auto;white-space:pre-wrap}
ul{padding-left:1.4em}.meta{color:#888;font-size:.85em}
nav{position:sticky;top:0;background:#fff;border-bottom:2px solid #444;padding:.4em 0;margin-bottom:1em}
nav a{display:inline-block;padding:.3em .7em;margin:0 .2em .2em 0;border:1px solid #bbb;border-radius:4px;color:#444;text-decoration:none}
nav a.on{background:#444;color:#fff;border-color:#444}section{display:none}section.on{display:block}"""

SCRIPT = """function show(t){document.querySelectorAll('section').forEach(s=>s.classList.toggle('on',s.id==='turn-'+t));
document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('on',a.dataset.t===String(t)));
if(location.hash!=='#turn-'+t)history.replaceState(null,'','#turn-'+t);}
const want=(location.hash.match(/turn-(\\d+)/)||[])[1];const latest=document.querySelector('nav').dataset.latest;
show(document.getElementById('turn-'+want)?want:latest);"""


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def render(md: str) -> str:
    """A small Markdown-to-HTML for what review_text writes: headings, bullets, paragraphs."""
    out, in_list = [], False
    for line in md.splitlines():
        m = re.match(r"^(#{1,3}) (.*)", line)
        if m:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h{len(m.group(1))}>{_inline(m.group(2))}</h{len(m.group(1))}>")
        elif line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
        elif line.strip():
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{_inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def turns(md: str) -> dict[int, str]:
    """{turn: newest entry text} -- a turn written more than once keeps its LAST entry."""
    out: dict[int, str] = {}
    for block in re.split(r"(?m)^(?=# Turn \d+  \()", md):
        m = re.match(r"# Turn (\d+)", block)
        if m and block.strip():
            out[int(m.group(1))] = block
    return out


def dedupe(transcript: Path) -> int:
    """Rewrite the transcript with one entry per turn (the newest); returns entries dropped."""
    md = transcript.read_text()
    kept = turns(md)
    dropped = len([b for b in re.split(r"(?m)^(?=# Turn \d+  \()", md) if re.match(r"# Turn \d+", b)]) - len(kept)
    head = re.split(r"(?m)^(?=# Turn \d+  \()", md)[0]
    transcript.write_text(head.rstrip("\n") + "".join("\n\n" + kept[t].rstrip("\n") + "\n" for t in sorted(kept)) if kept else md)
    return dropped


def page(transcript: Path, refresh: int = 15) -> str:
    md = transcript.read_text() if transcript.exists() else ""
    by_turn = turns(md)
    if not by_turn:
        return "<!doctype html><meta charset='utf-8'><p>no turns written yet</p>"
    latest = max(by_turn)
    tabs = "".join(f"<a href='#turn-{t}' data-t='{t}' onclick='show({t});return false'>Turn {t}</a>" for t in sorted(by_turn, reverse=True))
    body = "\n".join(f"<section id='turn-{t}'>{render(by_turn[t])}</section>" for t in sorted(by_turn, reverse=True))
    return (f"<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='{refresh}'>"
            f"<title>Live diary</title><style>{STYLE}</style>"
            f"<nav data-latest='{latest}'>{tabs}</nav>"
            f"<p class='meta'>{len(by_turn)} turn(s) · {html.escape(str(transcript))} · refreshes every {refresh}s</p>"
            f"{body}<script>{SCRIPT}</script>")


def serve(transcript: Path, port: int, refresh: int = 15) -> None:
    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = page(transcript, refresh).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # quiet
            return None

    print(f"[diary] serving {transcript} on port {port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--transcript", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18702)
    ap.add_argument("--refresh", type=int, default=15)
    ap.add_argument("--dedupe", action="store_true", help="rewrite the transcript with one entry per turn, then exit")
    a = ap.parse_args(argv)
    if a.dedupe:
        print(f"dropped {dedupe(a.transcript)} older duplicate entr(ies)")
        return 0
    serve(a.transcript, a.port, a.refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
