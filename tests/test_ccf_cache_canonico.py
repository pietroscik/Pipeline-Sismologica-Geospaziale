"""Test: default CLI degli script standalone puntano alla cache canonica data/ccf_cache/."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestDefaultCacheCanonica:
    def test_plot_tomography_3d_volumetric(self):
        src = (PROJECT_ROOT / "scripts" / "plot_tomography_3d_volumetric.py").read_text()
        assert 'default=Path("data/ccf_cache/ccf_6pairs_0.5_2.0Hz.npz")' in src
        assert 'default=Path("data/ccf_cache/ccf_6pairs_2.0_4.0Hz.npz")' in src
        assert "runs/real_ingv/ccf_cache" not in src

    def test_extract_coda_decorrelation(self):
        src = (PROJECT_ROOT / "scripts" / "extract_coda_decorrelation.py").read_text()
        assert 'default=Path("data/ccf_cache/ccf_6pairs_0.5_2.0Hz.npz")' in src
        assert 'default=Path("data/ccf_cache/ccf_6pairs_2.0_4.0Hz.npz")' in src

    def test_artifact_inventory(self):
        src = (PROJECT_ROOT / "scripts" / "artifact_inventory.py").read_text()
        assert 'percorso="data/ccf_cache/ccf_6pairs_*.npz"' in src

    def test_cli_esplicita_preserva_vecchio_path(self):
        """I flag --cache-deep/--cache-surf/--deep-npz esistono ancora: si puo'
        passare esplicitamente il vecchio percorso runs/real_ingv/ccf_cache/."""
        src = (PROJECT_ROOT / "scripts" / "plot_tomography_3d_volumetric.py").read_text()
        assert '"--cache-deep"' in src
        assert '"--cache-surf"' in src
