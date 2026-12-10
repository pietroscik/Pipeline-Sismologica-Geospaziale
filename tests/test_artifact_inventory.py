"""Test del registro artefatti (Fase B — docs/ARTEFATTI_CONTRATTO.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from artifact_inventory import (  # noqa: E402
    ARTIFACTS,
    Artifact,
    CATEGORIES,
    STATES,
    build_inventory,
    validate_registry,
)


class TestRegistroArtefatti:
    def test_registro_valido(self):
        validate_registry(ARTIFACTS)  # non deve sollevare

    def test_id_unici(self):
        ids = [a.id for a in ARTIFACTS]
        assert len(ids) == len(set(ids))

    def test_categorie_ammesse(self):
        for a in ARTIFACTS:
            assert a.categoria in CATEGORIES

    def test_produttore_e_consumatori_dichiarati(self):
        for a in ARTIFACTS:
            assert a.produttore
            assert isinstance(a.consumatori, tuple)

    def test_artefatti_critici_presenti_nel_registro(self):
        ids = {a.id for a in ARTIFACTS}
        # Dipendenze del nightly job e cache interferometrica (doc §5)
        assert {"T-08", "T-10", "T-11", "R-07", "R-01"} <= ids

    def test_stati_contratto(self):
        assert set(STATES) == {
            "SUCCESS", "PARTIAL", "FAILED", "STALE", "MISSING",
        }

    def test_registro_invalido_rifiutato(self):
        with pytest.raises(ValueError, match="duplicato"):
            validate_registry([ARTIFACTS[0], ARTIFACTS[0]])
        with pytest.raises(ValueError, match="categoria"):
            validate_registry([
                ARTIFACTS[0].__class__(
                    id="X-00", categoria="inesistente", percorso="x",
                    produttore="p", consumatori=(), chiave_temporale="k",
                    retention="r", rigenerabile=True, data_validita="d",
                )
            ])


class TestCensimentoFilesystem:
    def test_artefatto_presente(self, tmp_path):
        f = tmp_path / "cache.npz"
        f.write_bytes(b"0123456789")
        art = Artifact(
            id="Z-01", categoria="artefatti_intermedi",
            percorso=str(f), produttore="test",
            consumatori=(), chiave_temporale="k", retention="r",
            rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato == "SUCCESS"
        assert rows[0].n_files == 1
        assert rows[0].bytes_tot == 10
        assert rows[0].ultima_produzione != ""

    def test_artefatto_missing(self, tmp_path):
        art = Artifact(
            id="Z-02", categoria="artefatti_persistenti",
            percorso=str(tmp_path / "non_esiste.duckdb"), produttore="test",
            consumatori=(), chiave_temporale="k", retention="r",
            rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato == "MISSING"
        assert rows[0].n_files == 0
        assert rows[0].ultima_produzione == ""

    def test_pattern_wildcard(self, tmp_path):
        for i in range(3):
            (tmp_path / f"ccf_{i}.npz").write_bytes(b"x")
        art = Artifact(
            id="Z-03", categoria="artefatti_intermedi",
            percorso=str(tmp_path / "ccf_*.npz"), produttore="test",
            consumatori=(), chiave_temporale="k", retention="r",
            rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato == "SUCCESS"
        assert rows[0].n_files == 3

    def test_censimento_non_modifica_nulla(self, tmp_path):
        f = tmp_path / "report.csv"
        f.write_text("a,b\n1,2\n", encoding="utf-8")
        art = Artifact(
            id="Z-04", categoria="artefatti_geotodici",
            percorso=str(f), produttore="test", consumatori=(),
            chiave_temporale="k", retention="r", rigenerabile=True,
            data_validita="d",
        )
        before = f.read_text(encoding="utf-8")
        build_inventory([art])
        assert f.read_text(encoding="utf-8") == before
