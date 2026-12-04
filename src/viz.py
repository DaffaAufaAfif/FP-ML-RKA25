"""Helper visualisasi: simpan figure/tabel ke outputs dan tampilkan inline.

Aturan proyek: setiap figure WAJIB disimpan 150 dpi DAN ditampilkan inline;
setiap tabel WAJIB disimpan CSV DAN ditampilkan via display().
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES_DIR, TABLES_DIR

# ---------------------------------------------------------------------------
# Gaya global
# ---------------------------------------------------------------------------
try:
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook")
except Exception:  # pragma: no cover
    pass

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.autolayout": False,
})

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 120)


def save_show(fig, name: str, dpi: int = 150):
    """Simpan figure ke outputs/figures/{name}.png lalu tampilkan inline."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.show()
    return path


def save_show_table(df: pd.DataFrame, name: str, max_rows: int = 60):
    """Simpan tabel lengkap ke outputs/tables/{name}.csv lalu tampilkan inline."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    n = len(df)
    if n <= max_rows:
        display(df)  # noqa: F821 (display disediakan IPython)
    else:
        print(f"[{name}] {n} baris (CSV lengkap: {path}). Menampilkan head/tail.")
        display(df.head(max_rows // 2))  # noqa: F821
        display(df.tail(max_rows // 2))  # noqa: F821
    return path
