"""The figure script must run from results/ files alone and write every figure with its data table."""
import subprocess, sys, pathlib
def test_paper_figures_build():
    r = subprocess.run([sys.executable, "scripts/make_paper_figures.py"], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-500:]
    d = pathlib.Path("results/figures/paper1")
    for stem in ("fig1_headline", "fig4_per_type", "fig3_unseen_types", "fig4_device", "fig4a_latency"):
        for ext in ("png", "pdf"): assert (d / f"{stem}.{ext}").stat().st_size > 10_000
    assert (d / "data/fig1_headline.csv").stat().st_size > 100


def test_design_figures_build():
    r = subprocess.run([sys.executable, "scripts/make_design_figures.py"], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-500:]
    assert "text overflow: none" in r.stdout and r.stdout.count("overflow: none") == 8, r.stdout[-800:]
