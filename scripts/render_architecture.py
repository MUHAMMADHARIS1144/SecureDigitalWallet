"""Render docs/architecture_flowchart.png (same flow as the Mermaid block in
docs/ARCHITECTURE.md, as an image that opens anywhere).   python scripts/render_architecture.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "architecture_flowchart.png"
INK, MUTED = "#191919", "#555555"
BLUE, BLUE_BG = "#257de0", "#e8f1fc"
ORG, ORG_BG = "#f47230", "#fdeee6"
AQ, AQ_BG = "#00b894", "#e3f7f2"
GREY, GREY_BG = "#7a7a7a", "#f1f1f1"

fig, ax = plt.subplots(figsize=(16, 11.2), dpi=150)
ax.set_xlim(0, 16); ax.set_ylim(-2.0, 10.2); ax.axis("off")
W, H = 2.75, 0.95
pos = {}

def box(key, x, y, text, edge=BLUE, bg=BLUE_BG, w=W, h=H, dashed=False):
    pos[key] = (x, y, w, h)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.14",
                                linewidth=1.8, edgecolor=edge, facecolor=bg,
                                linestyle=(0, (4, 3)) if dashed else "-"))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.2, color=INK, linespacing=1.35)

def arrow(a, b, side_a="r", side_b="l", color=MUTED, dashed=False, rad=0.0, label=None):
    def pt(k, s):
        x, y, w, h = pos[k]
        return {"r": (x + w / 2, y), "l": (x - w / 2, y), "t": (x, y + h / 2), "b": (x, y - h / 2)}[s]
    p, q = pt(a, side_a), pt(b, side_b)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, linewidth=1.6, color=color,
                                 linestyle=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1, shrinkB=1))
    if label:
        ax.text((p[0] + q[0]) / 2 + 0.12, (p[1] + q[1]) / 2, label, fontsize=8.3, color=MUTED, va="center")

def band(y0, y1, title, color):
    ax.add_patch(FancyBboxPatch((0.15, y0), 15.7, y1 - y0, boxstyle="round,pad=0.0,rounding_size=0.18",
                                linewidth=0, facecolor=color, alpha=0.35, zorder=0))
    ax.text(0.35, y1 - 0.2, title, fontsize=10.5, fontweight="bold", color=INK, va="top")

ax.text(8, 9.95, "SecureDigitalWallet - architecture and data flow", ha="center", va="center",
        fontsize=15, fontweight="bold", color=INK)

# ---- band 1 : web app --------------------------------------------------
band(7.75, 9.55, "1  Web application (Flask + SQLite)", "#dbe9fb")
box("a", 1.9, 8.45, "User browser\nregister / login")
box("b", 5.0, 8.45, "Flask app\nscrypt, CSRF, CSP,\nlogin lockout")
box("c", 8.1, 8.45, "Upload\nvalidated by decoding\nthe file's content")
box("d", 11.2, 8.45, "Fingerprint\nSHA-256 + 64-bit\nDCT perceptual hash")
box("e", 14.2, 8.45, "Fernet-encrypted vault\n+ SQLite records", w=2.6)
for u, v in zip("abcd", "bcde"):
    arrow(u, v)

# ---- band 2 : MPI (serpentine: right -> left, then left -> right) ------
band(3.65, 7.45, "2  Distributed search (mpi4py, real mpirun subprocess)", "#e3f7f2")
box("f", 14.2, 6.3, "New scan: General or\nCustom scope, 14 simulated\nsources, 4 categories", edge=ORG, bg=ORG_BG, w=2.6, h=1.15)
box("g", 11.1, 6.3, "job + progress files\nmpirun -n P\nsdw_mpi.search_worker", edge=AQ, bg=AQ_BG)
box("h", 8.1, 6.3, "MPI_Bcast\nquery fingerprint\n(40 bytes)", edge=AQ, bg=AQ_BG)
box("i", 5.1, 6.3, "MPI_Scatterv\ncandidate indices\n(block partition)", edge=AQ, bg=AQ_BG)
box("j", 5.1, 4.45, "Each rank: decode file, SHA-256 + pHash\nexact match OR similarity >= 60 %\nsim = 100 x (1 - Hamming / 64)", edge=AQ, bg=AQ_BG, w=4.1, h=1.1)
box("k", 9.3, 4.45, "MPI_Gatherv\nresult rows to rank 0", edge=AQ, bg=AQ_BG)
box("l", 12.9, 4.45, "Rank 0: de-duplicate by SHA-256,\nconfidence bands\nEXACT / STRONG / MODERATE / WEAK", edge=AQ, bg=AQ_BG, w=3.9, h=1.1)
arrow("e", "f", "b", "t", label="user starts a scan")
arrow("f", "g", "l", "r"); arrow("g", "h", "l", "r"); arrow("h", "i", "l", "r")
arrow("i", "j", "b", "t"); arrow("j", "k"); arrow("k", "l")

# ---- band 3 : analysis (right -> left, then left -> right) -------------
band(-0.05, 3.35, "3  Analysis and evidence", "#fdeee6")
box("m", 12.9, 2.2, "CUDA preprocessing\n4 custom kernels (GPU)\nor labelled CPU twins", edge=ORG, bg=ORG_BG)
box("n", 9.5, 2.2, "SDWForensicCNN: score 0-100,\nclass, backend label\ncuda | cpu-fallback", edge=ORG, bg=ORG_BG, w=3.4)
box("o", 6.3, 2.2, "EXIF forensics\nGPS withheld by default,\ntimestamp checks", edge=ORG, bg=ORG_BG)
box("p", 3.1, 2.2, "Results page\nmatches + scores\n+ metadata findings", edge=ORG, bg=ORG_BG)
box("q", 3.1, 0.7, "PDF evidence package\nReportLab + SHA-256 sidecar", edge=ORG, bg=ORG_BG, w=3.3)
box("r", 7.0, 0.7, "User review +\nexplicit consent checkbox", edge=ORG, bg=ORG_BG, w=3.3)
box("s", 11.2, 0.7, "SIMULATED NCCIA handoff\nlocal reference SDW-SIM-...\nnothing transmitted", edge=ORG, bg=ORG_BG, w=3.9, h=1.1)
arrow("l", "m", "b", "t")
arrow("m", "n", "l", "r"); arrow("n", "o", "l", "r"); arrow("o", "p", "l", "r")
arrow("p", "q", "b", "t"); arrow("q", "r"); arrow("r", "s")

# ---- audit bar ---------------------------------------------------------
ax.add_patch(FancyBboxPatch((0.5, -1.325), 15.0, 0.75, boxstyle="round,pad=0.02,rounding_size=0.14",
                            linewidth=1.8, edgecolor=GREY, facecolor=GREY_BG, linestyle=(0, (4, 3))))
ax.text(8.0, -0.95, "Hash-linked audit log (SQLite):  record_hash = SHA-256(time, actor, action, subject, payload, prev_hash)\n"
        "registration, upload, integrity checks, scan, evidence, consent and hand-off are all recorded;  verification detects "
        "CONTENT_MODIFIED and LINK_BROKEN", ha="center", va="center", fontsize=8.8, color=INK, linespacing=1.4)
ax.text(8.0, -1.72, "Simulated coverage: searches run over a synthetic offline corpus; no live web, social-media or Tor access.",
        fontsize=8.8, color=ORG, ha="center", va="center")
fig.savefig(OUT, facecolor="white", bbox_inches="tight", pad_inches=0.2)
print("wrote", OUT)
