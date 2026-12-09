"""Embed catalog.json into the viewer template -> viewer.html (a single self-contained page)."""
import json
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "catalog.json"
out = sys.argv[2] if len(sys.argv) > 2 else "viewer.html"
data = json.dumps(json.load(open(src)), separators=(",", ":")).replace("</", "<\\/")
html = open("viewer_template.html").read().replace("/*__DATA__*/null", data)
open(out, "w").write(html)
print(f"wrote {out} ({len(html) // 1024} KB)")
