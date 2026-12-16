"""Test: la vista ml_features_ready_view espone event_count_24h (issue #81)."""
import duckdb


def test_event_count_24h_in_view():
    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE raw_deltas (run_id VARCHAR, event_id VARCHAR, network VARCHAR,
            station_code VARCHAR, channel VARCHAR, arrival_epoch DOUBLE,
            arrival_iso TIMESTAMP, event_reference_epoch DOUBLE, delta_seconds DOUBLE);
        CREATE TABLE waveform_energy_hourly (run_id VARCHAR, station_code VARCHAR,
            ts TIMESTAMP, energia DOUBLE, rms DOUBLE, peak DOUBLE);
        CREATE TABLE catalog_events (event_id VARCHAR PRIMARY KEY, time TIMESTAMP,
            magnitude DOUBLE, latitude DOUBLE, longitude DOUBLE, depth_km DOUBLE,
            mag_type VARCHAR, event_location_name VARCHAR, event_type VARCHAR);
        CREATE TABLE stations (station_code VARCHAR PRIMARY KEY, network VARCHAR,
            latitude DOUBLE, longitude DOUBLE, elevation_m DOUBLE, location VARCHAR);
        CREATE TABLE station_stats (run_id VARCHAR, station_code VARCHAR,
            reference_date TIMESTAMP, base_count INTEGER, base_mean DOUBLE,
            base_std DOUBLE, base_median DOUBLE);
        CREATE TABLE deltas_spatial (run_id VARCHAR, station_code VARCHAR,
            delta_seconds DOUBLE, latitude DOUBLE, longitude DOUBLE);
        CREATE TABLE runs (run_id VARCHAR PRIMARY KEY, run_name VARCHAR,
            created_at TIMESTAMP, source_type VARCHAR);
        CREATE TABLE ml_features_timeseries (timestamp TIMESTAMP, source VARCHAR,
            numero_eventi INTEGER, energia_max DOUBLE, energia_media DOUBLE, energia_std DOUBLE,
            eventi_ultime_6h INTEGER, energia_max_ultime_6h DOUBLE, energia_media_ultime_6h DOUBLE,
            eventi_ultime_12h INTEGER, energia_max_ultime_12h DOUBLE, energia_media_ultime_12h DOUBLE,
            eventi_ultime_24h INTEGER, energia_max_ultime_24h DOUBLE, energia_media_ultime_24h DOUBLE,
            eventi_ultime_48h INTEGER, energia_max_ultime_48h DOUBLE, energia_media_ultime_48h DOUBLE,
            ora_del_giorno INTEGER, giorno_della_settimana INTEGER, is_notte INTEGER, is_weekend INTEGER,
            bvalue_rolling_24h DOUBLE, is_data_complete INTEGER,
            net_rms_log_ratio_med DOUBLE, net_peak_log_ratio_med DOUBLE, n_stations_energy DOUBLE,
            frac_stations_2x_rms DOUBLE, net_rms_log_ratio_6h DOUBLE, net_rms_log_ratio_max_24h DOUBLE,
            frac_stations_2x_6h DOUBLE, frac_stations_2x_max_24h DOUBLE,
            eventi_catalogo_6h DOUBLE, magnitudo_max_6h DOUBLE, Target_Allarme INTEGER);
    """)
    con.execute("INSERT INTO catalog_events VALUES "
                "('e1','2026-12-15 10:00:00',2.0,40.82,14.14,5,'ML','x','earthquake'),"
                "('e2','2026-12-15 12:00:00',1.8,40.83,14.15,5,'ML','x','earthquake'),"
                "('e3','2026-12-15 13:00:00',3.0,41.5,13.5,5,'ML','x','earthquake'),"
                "('e4','2026-12-15 14:00:00',1.0,40.82,14.14,5,'ML','x','earthquake')")
    con.execute("INSERT INTO raw_deltas VALUES ('r','e','IV','CAAM','HHZ',0,'2026-12-15 15:00:00',0,1.0)")
    con.execute("INSERT INTO stations VALUES ('CAAM','IV',40.82,14.14,0,'')")
    con.execute("INSERT INTO runs VALUES ('r','t','2026-12-15 16:00:00','mseed')")

    import ingest_runs_to_db as ird
    ird.create_or_replace_ml_view(con)
    cols = [r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name='ml_features_ready_view'").fetchall()]
    assert "event_count_24h" in cols
    row = con.execute(
        "SELECT event_count_24h FROM ml_features_ready_view "
        "WHERE timestamp='2026-12-15 15:00:00'").fetchone()
    assert row is not None and row[0] == 2
