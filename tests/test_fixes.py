"""Regression tests on made-up data, a few seconds: python -m unittest discover tests"""
import datetime as dt
import http.server
import io as _io
import json
import sys
import tempfile
import threading
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from geodata import download as dl                                                  # noqa: E402
from geodata.step1_extract import planning, police, postcode_level, transport       # noqa: E402
from geodata.step3_features import network, police_cover                            # noqa: E402
from geodata.step3_features.data import Points, Spine                               # noqa: E402
from geodata.step4_visualise import cartograms                                       # noqa: E402


def settings(root):
    """Stands in for the step 1 settings, writing to a temporary folder."""
    def sub(kind):
        def f(name):
            p = Path(root) / kind / name
            p.mkdir(parents=True, exist_ok=True)
            return p
        return f
    return types.SimpleNamespace(raw=sub("raw"), out=sub("out"), force=False, reprocess=False, timeout=5, keep_raw=True)


class Server(http.server.BaseHTTPRequestHandler):
    body, etag, drop_after, ranges = b"", '"1"', None, []

    def do_GET(self):
        cls, start = type(self), 0
        rng = self.headers.get("Range")
        cls.ranges.append(rng)
        if rng and self.headers.get("If-Range") == cls.etag:
            start = int(rng[6:-1])
        part = cls.body[start:]
        self.send_response(206 if start else 200)
        self.send_header("ETag", cls.etag)
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        if cls.drop_after:
            part, cls.drop_after = part[:cls.drop_after], None
        self.wfile.write(part)
        self.close_connection = True

    def log_message(self, *a):
        pass


class Download(unittest.TestCase):
    def setUp(self):
        self.web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.web.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.web.server_port}/f"
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = Path(self.tmp.name) / "f"
        Server.body, Server.etag, Server.drop_after, Server.ranges = b"a" * 3_000_000, '"1"', None, []

    def tearDown(self):
        self.web.shutdown()
        self.web.server_close()
        self.tmp.cleanup()

    def test_dropped_connection_is_retried(self):
        Server.drop_after = 2_000_000
        with mock.patch.object(dl.time, "sleep"):
            dl.download(self.url, self.dest)
        self.assertEqual(self.dest.read_bytes(), Server.body)
        self.assertEqual(len(Server.ranges), 2)

    def test_parts_of_two_versions_are_never_joined(self):
        self.dest.with_name("f.part").write_bytes(b"old" * 1000)
        self.dest.with_name("f.part.version").write_text('"0"')
        dl.download(self.url, self.dest)
        self.assertEqual(self.dest.read_bytes(), Server.body)

    def test_part_of_unknown_version_starts_again(self):
        self.dest.with_name("f.part").write_bytes(b"old" * 1000)
        dl.download(self.url, self.dest)
        self.assertEqual(self.dest.read_bytes(), Server.body)


class LandRegistry(unittest.TestCase):
    def test_failed_year_keeps_the_last_good_output(self):
        year = dt.date.today().year
        def fake(url, dest, **kw):
            if f"pp-{year - 1}" in url:
                raise dl.requests.ConnectionError("down")
            dest.write_text('"{A}","100000","%d-01-02 00:00","AB1 2CD","T","N","F","1","","S","","T","D","C","A","A"\n' % year)
            return dest
        with tempfile.TemporaryDirectory() as tmp:
            s = settings(tmp)
            out = s.out("land_registry") / "price_paid.parquet"
            out.write_bytes(b"good")
            with mock.patch.object(dl, "download", fake), self.assertRaises(dl.requests.ConnectionError):
                postcode_level.land_registry(s, {"start": year - 1})
            self.assertEqual(out.read_bytes(), b"good")

    def test_changed_older_year_is_fetched_again(self):
        year, got = dt.date.today().year, []
        def fake(url, dest, force=False, **kw):
            got.append((dest.name, force))
            dest.write_text('"{A}","100000","%d-01-02 00:00","AB1 2CD","T","N","F","1","","S","","T","D","C","A","A"\n' % year)
            return dest
        with tempfile.TemporaryDirectory() as tmp:
            s = settings(tmp)
            (s.raw("land_registry") / f"pp-{year - 1}.csv").write_text("old")
            with mock.patch.object(dl, "download", fake), mock.patch.object(dl, "changed", return_value=True):
                postcode_level.land_registry(s, {"start": year - 1})
        self.assertIn((f"pp-{year - 1}.csv", True), got)


class Planning(unittest.TestCase):
    def test_northern_ireland_sites_are_kept_where_they_are(self):
        row = {"Ref ID": "1", "Site Name": "Bessy Bell", "Technology Type": "Wind Onshore", "Mounting Type for Solar": "",
               "Development Status (short)": "Operational", "Installed Capacity (MWelec)": "9", "No. of Turbines": "6",
               "Height of Turbines (m)": "60", "Country": "Northern Ireland", "X-coordinate": "49687", "Y-coordinate": "547922"}
        with tempfile.TemporaryDirectory() as tmp:
            s = settings(tmp)
            f = Path(tmp) / "repd.csv"
            pd.DataFrame([row]).to_csv(f, index=False, encoding="cp1252")
            with mock.patch.object(planning.govuk, "find_attachment", return_value={"url": "http://x/repd.csv"}), \
                    mock.patch.object(planning.dl, "download", return_value=f):
                out, = planning.repd(s, {})
            t = pd.read_parquet(out)
        self.assertEqual((t.easting[0], t.northing[0]), (49687, 547922))


class Collisions(unittest.TestCase):
    def test_2011_codes_are_placed_by_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = settings(tmp)
            pd.DataFrame({"easting": [0.0, 1000.0], "northing": [0.0, 0.0], "lsoa21cd": ["E01000001", "E01000002"],
                          "msoa21cd": ["E02000001", "E02000001"]}).to_parquet(s.out("ons_nspl") / "nspl.parquet")
            n = 12
            pd.DataFrame({"lsoa_of_collision": ["E01000001"] * n + ["E01099999"] * n, "easting": [990.0] * 2 * n,
                          "northing": [0.0] * 2 * n, "light_conditions": 1, "speed_limit": 30, "day_of_week": 2,
                          "weather_conditions": 1}).to_parquet(s.out("road_safety") / "collision.parquet")
            lsoa, msoa = transport._collision_areas(s, {})
            got = pd.read_parquet(lsoa).set_index("lsoa21cd")["collisions"].to_dict()
            self.assertEqual(got, {"E01000001": n, "E01000002": n})
            self.assertEqual(pd.read_parquet(msoa)["collisions"].tolist(), [2 * n])


class Network(unittest.TestCase):
    def graph(self):
        return network.RoadGraph(np.array([[0.0, 0.0], [1000.0, 0.0]]), np.array([0]), np.array([1]),
                                 np.array([1000.0]), np.array(["A Road"], dtype=object))

    def test_nearest_of_several_places_at_a_junction(self):
        d = network.nearest_via_network(self.graph(), np.array([1000.0]), None, np.array([1050.0, 1060.0]), np.array([0.0, 0.0]),
                                        np.array([0.0]), np.array([0.0]))
        self.assertAlmostEqual(d[0], 1050, places=3)

    def test_postcode_far_from_any_road_is_blank(self):
        d = network.nearest_via_network(self.graph(), np.array([1000.0]), None, np.array([1000.0]), np.array([0.0]),
                                        np.array([0.0, 0.0]), np.array([0.0, 20000.0]), max_hop_m=10000)
        self.assertAlmostEqual(d[0], 1000, places=3)
        self.assertTrue(np.isnan(d[1]))


class PoliceGaps(unittest.TestCase):
    MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]

    def build(self, tmp, forces):
        """Councils A, B, C, 10 km apart; ``forces``: {force: (council, crimes per month)}."""
        x = {"A": 0.0, "B": 10000.0, "C": 20000.0}
        rows = [(m, f, "Burglary", x[c], 0.0) for f, (c, n) in forces.items() for m, k in zip(self.MONTHS, n) for _ in range(k)]
        d = Path(tmp) / "1_extract" / "police"
        d.mkdir(parents=True)
        pd.DataFrame(rows, columns=["month", "falls_within", "crime_type", "easting", "northing"]).to_parquet(d / "crimes.parquet")
        full = Spine(pa.array(["1", "2", "3"]), np.array(list(x.values())), np.zeros(3), pa.table({"lad26cd": list(x)}))
        return police_cover.build(Path(tmp), full, np.array([100.0, 100.0, 100.0])), full

    def test_incomplete_month_and_silent_force_blank_the_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, _ = self.build(tmp, {"Full": ("A", [50] * 12), "Partial": ("B", [50] * 11 + [20])})
        self.assertEqual(c.councils(), {"A"})            # C has no crimes at all: no force
        self.assertEqual(c.gaps(), {"Partial": 0.05})      # 30 of 600 missing

    def test_one_missing_crime_type(self):
        i = pd.MultiIndex.from_tuples([("F", "ASB"), ("F", "Burglary")])
        counts = pd.DataFrame([[60] * 6 + [0] * 6, [240] * 12], index=i, columns=self.MONTHS)
        c = police_cover.Cover(pd.DataFrame({"lad26cd": ["A"], "force": ["F"]}), self.MONTHS, *police_cover.shortfalls(counts))
        self.assertEqual((c.councils(), c.councils(kind="ASB"), c.councils(kind="Burglary")), (set(), set(), {"A"}))

    def test_winter_dip_is_not_a_gap(self):
        i = pd.MultiIndex.from_tuples([("F", "Bicycle theft"), ("F", "Burglary")])
        counts = pd.DataFrame([[45] * 3 + [100] * 9, [900] * 12], index=i, columns=self.MONTHS)
        self.assertEqual(police_cover.shortfalls(counts)[0], {})

    def test_old_gap_only_blanks_periods_that_hold_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, _ = self.build(tmp, {"Full": ("A", [50] * 12), "Partial": ("B", [0] + [50] * 11)})
        self.assertEqual((c.councils(), c.councils(6)), ({"A"}, {"A", "B"}))

    def test_transport_police_gap_blanks_nowhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, full = self.build(tmp, {"Full": ("A", [50] * 12), police_cover.NATIONAL: ("A", [30] * 6 + [0] * 6)})
        self.assertEqual(c.councils(), {"A"})
        P = Points(np.zeros(2), np.zeros(2), pa.table({"falls_within": ["Full", police_cover.NATIONAL]}))
        self.assertEqual(police_cover.covered_points(c, P, full).tolist(), [True, False])

    def test_newest_month_waits_for_every_force(self):
        b = _io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for m in ("2025-01", "2025-02", "2025-03", "2025-04"):
                for f in ("kent", "essex"):
                    if (m, f) != ("2025-04", "essex"):
                        z.writestr(f"{m}/{m}-{f}-street.csv", "x" * 2000)
        with zipfile.ZipFile(b) as z:
            self.assertEqual(police._settled(z, "2025-04"), "2025-03")


class AreaTotals(unittest.TestCase):
    def test_total_is_blank_where_there_is_no_data(self):
        t = pa.table({"area": ["A", "A", "N"], "ctry26cd": ["E92", "E92", "N92"], "uprn_count": [2.0, 3.0, 0.0]})
        v = {"uprn_count": {"agg": "sum", "countries": ["E", "W", "S"]}}
        got = cartograms._aggregate(cartograms._mask_countries(t, v), "area", ["A", "N"], v)["uprn_count"]
        np.testing.assert_array_equal(got, [5, np.nan])


class HexStats(unittest.TestCase):
    def test_order_matches_the_live_list(self):
        order = json.loads((REPO / "hexgame/stat_order.json").read_text())
        live = [s["id"] for s in json.loads((REPO / "hexgame/data/r6/stats.json").read_text(encoding="utf-8"))["stats"]]
        self.assertEqual(live[:len(order)], order)


if __name__ == "__main__":
    unittest.main()
