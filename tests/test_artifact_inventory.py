"""Test del registro artefatti (Fase B — docs/ARTEFATTI_CONTRATTO.md)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from artifact_inventory import (  # noqa: E402
    ARTIFACTS,
    Artifact,
    CATEGORIES,
    OBSERVED_STATES,
    STATES,
    build_inventory,
    validate_registry,
)

DOC_PATH = PROJECT_ROOT / "docs" / "ARTEFATTI_CONTRATTO.md"
# ID della matrice documentale: righe di tabella che iniziano con | T-xx o | R-xx
DOC_ID_RE = re.compile(r"^\|\s*((?:T|R)-\d{2})\s*\|", re.MULTILINE)


class TestCoperturaDocumento:
    """Un'unica fonte dichiarativa: documento e registro devono coincidere."""

    def test_registro_copre_esattamente_gli_id_del_documento(self):
        doc_ids = set(DOC_ID_RE.findall(DOC_PATH.read_text(encoding="utf-8")))
        reg_ids = {a.id for a in ARTIFACTS}
        assert doc_ids, "nessun ID trovato nel documento: il test non sta leggendo la matrice"
        assert reg_ids == doc_ids, (
            f"registro e documento divergono — "
            f"mancanti nel registro: {sorted(doc_ids - reg_ids)}, "
            f"non documentati: {sorted(reg_ids - doc_ids)}"
        )

    def test_matrice_documentale_completa(self):
        doc_ids = set(DOC_ID_RE.findall(DOC_PATH.read_text(encoding="utf-8")))
        # Tracciati: T-01..T-14; runtime: R-01..R-16 (nessun buco)
        assert doc_ids == {f"T-{i:02d}" for i in range(1, 15)} | {
            f"R-{i:02d}" for i in range(1, 17)
        }

    def test_deduplicazione_tra_alternative_che_intercettano_lo_stesso_file(
        self, tmp_path
    ):
        f = tmp_path / "alerts_log.csv"
        f.write_text("x", encoding="utf-8")
        # due alternative del gruppo {a,b} che intercettano ENTRAMBE lo stesso
        # file (via wildcard): il match deve essere contato una sola volta
        art = Artifact(
            id="Z-13", categoria="artefatti_operativi",
            percorso=str(tmp_path / "{alerts_log.*,alerts_log.csv}"),
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="d",
        )
        r = build_inventory([art])[0]
        assert r.n_matches == 1
        assert r.n_files == 1

    def test_registro_completo_senza_buchi(self):
        ids = {a.id for a in ARTIFACTS}
        assert ids == {f"T-{i:02d}" for i in range(1, 15)} | {
            f"R-{i:02d}" for i in range(1, 17)
        }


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
        # Dipendenze dei job schedulati e cache interferometrica (doc §5)
        assert {"T-08", "T-10", "T-11", "R-01", "R-03", "R-07"} <= ids

    def test_stati_contratto_e_osservativi_distinti(self):
        assert set(STATES) == {
            "SUCCESS", "PARTIAL", "FAILED", "STALE", "MISSING",
        }
        assert set(OBSERVED_STATES) == {"PRESENT", "MISSING"}

    def test_registro_invalido_rifiutato(self):
        with pytest.raises(ValueError, match="duplicato"):
            validate_registry([ARTIFACTS[0], ARTIFACTS[0]])
        with pytest.raises(ValueError, match="categoria"):
            validate_registry([
                Artifact(
                    id="X-00", categoria="inesistente", percorso="x",
                    produttore="p", consumatori=(), chiave_temporale="k",
                    retention="r", rigenerabile=True, data_validita="d",
                )
            ])
        with pytest.raises(ValueError, match="validita"):
            validate_registry([
                Artifact(
                    id="X-01", categoria="input_acquisiti", percorso="x",
                    produttore="p", consumatori=(), chiave_temporale="k",
                    retention="r", rigenerabile=True, data_validita="",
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
            rigenerabile=True, data_validita="2026-11-26",
        )
        rows = build_inventory([art])
        r = rows[0]
        assert r.stato_osservato == "PRESENT"
        assert r.data_validita_dichiarata == "2026-11-26"
        assert r.n_matches == 1
        assert r.n_files == 1
        assert r.n_directories == 0
        assert r.bytes_tot == 10
        assert r.ultima_produzione != ""

    def test_artefatto_missing(self, tmp_path):
        art = Artifact(
            id="Z-02", categoria="artefatti_persistenti",
            percorso=str(tmp_path / "non_esiste.duckdb"), produttore="test",
            consumatori=(), chiave_temporale="k", retention="r",
            rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato_osservato == "MISSING"
        assert rows[0].n_matches == 0
        assert rows[0].ultima_produzione == ""

    def test_pattern_wildcard_su_directory_intermedie(self, tmp_path):
        # caso richiesto dalla revisione: runs/*/waveforms/*.mseed
        wf = tmp_path / "run_a" / "waveforms"
        wf.mkdir(parents=True)
        (wf / "IV_CAAM_HHZ.mseed").write_bytes(b"x")
        (tmp_path / "run_b" / "interim").mkdir(parents=True)
        art = Artifact(
            id="Z-05", categoria="input_acquisiti",
            percorso=str(tmp_path) + "/*/waveforms/*.mseed",
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato_osservato == "PRESENT"
        assert rows[0].n_matches == 1

    def test_pattern_graffe_e_senza_duplicati(self, tmp_path):
        for name in ("alerts_log.csv", "alerts_log.jsonl"):
            (tmp_path / name).write_text("x", encoding="utf-8")
        art = Artifact(
            id="Z-06", categoria="artefatti_operativi",
            percorso=str(tmp_path / "{alerts_log.csv,alerts_log.jsonl}"),
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].n_matches == 2  # nessun duplicato dalle espansioni

    def test_artefatto_directory(self, tmp_path):
        (tmp_path / "run_x" / "interim").mkdir(parents=True)
        art = Artifact(
            id="Z-07", categoria="artefatti_intermedi",
            percorso=str(tmp_path / "*" / "{interim,processed}"),
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato_osservato == "PRESENT"
        assert rows[0].n_directories == 1  # R-06: contatore separato per le directory
        assert rows[0].n_files == 0

    def test_artefatto_tabellare_verificato_sul_contenitore(self, tmp_path):
        db = tmp_path / "seismic_output.duckdb"
        db.write_bytes(b"duckdb")
        art = Artifact(
            id="Z-08", categoria="input_acquisiti",
            percorso=str(db) + "#catalog_events",
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="catalog_max_ts",
        )
        rows = build_inventory([art])
        assert rows[0].stato_osservato == "PRESENT"
        art_missing = Artifact(
            id="Z-09", categoria="input_acquisiti",
            percorso=str(tmp_path / "altro.duckdb") + "#catalog_events",
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="d",
        )
        assert build_inventory([art_missing])[0].stato_osservato == "MISSING"

    def test_percorso_assoluto_fuori_dal_progetto(self, tmp_path):
        scratch = tmp_path / "content" / "tmp_waveforms"
        scratch.mkdir(parents=True)
        (scratch / "IV_CAAM_HHZ_20260101.mseed").write_bytes(b"x")
        art = Artifact(
            id="Z-10", categoria="input_acquisiti",
            percorso=str(scratch) + "/*",
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato_osservato == "PRESENT"

    def test_directory_runtime_mancante_tollerata(self, tmp_path):
        # il censimento NON deve fallire se le directory runtime non esistono
        art = Artifact(
            id="Z-11", categoria="artefatti_intermedi",
            percorso=str(tmp_path / "inesistente" / "*" / "ccf" / "*.npz"),
            produttore="test", consumatori=(), chiave_temporale="k",
            retention="r", rigenerabile=True, data_validita="d",
        )
        rows = build_inventory([art])
        assert rows[0].stato_osservato == "MISSING"

    def test_censimento_non_modifica_nulla(self, tmp_path):
        f = tmp_path / "report.csv"
        f.write_text("a,b\n1,2\n", encoding="utf-8")
        art = Artifact(
            id="Z-12", categoria="artefatti_geotodici",
            percorso=str(f), produttore="test", consumatori=(),
            chiave_temporale="k", retention="r", rigenerabile=True,
            data_validita="d",
        )
        before = f.read_text(encoding="utf-8")
        build_inventory([art])
        assert f.read_text(encoding="utf-8") == before
