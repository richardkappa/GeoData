"""School quality for state-funded schools in England, by URN (joins to ``schools``).

* ``ofsted``          Ofsted's monthly management information: the latest inspection
  outcomes of each school, turned into one score from 1 (best) to 4.
* ``school_results``  DfE performance tables through the Explore Education Statistics
  API: KS2 reading, writing and maths, and KS4 Attainment 8 / English and maths.
"""
from __future__ import annotations

import datetime as dt
import logging
import re

import numpy as np
import pandas as pd
import pyarrow as pa

from .. import download as dl
from .. import govuk, io
from . import source

log = logging.getLogger(__name__)

OFSTED_PAGE = "government/statistical-data-sets/monthly-management-information-ofsteds-school-inspections-outcomes"
# report cards (from November 2025): five-point scale, mapped onto the 1-4 scale of the old grades
CARD = {"Exceptional": 1.0, "Strong standard": 1.5, "Expected standard": 2.0,
        "Needs attention": 3.0, "Urgent improvement": 4.0}
CARD_AREAS = ["Inclusion", "Curriculum and teaching", "Achievement", "Attendance and behaviour",
              "Personal development and wellbeing", "Leadership and governance"]
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun",
                                      "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _as_at(title: str) -> dt.date | None:
    m = re.search(r"as at (\d{1,2}) ([A-Za-z]+) (\d{4})", title)
    if not m or m.group(2)[:3].lower() not in MONTHS:
        return None
    return dt.date(int(m.group(3)), MONTHS[m.group(2)[:3].lower()], int(m.group(1)))


def latest_ofsted_csv() -> tuple[dt.date, dict]:
    files = [(d, a) for a in govuk.attachments(OFSTED_PAGE)
             if "latest inspections" in a.get("title", "") and a.get("url", "").endswith(".csv")
             and (d := _as_at(a["title"]))]
    return max(files, key=lambda x: x[0])


@source("ofsted", order=33, keys=["urn"],
        description="Ofsted latest inspection outcomes of state-funded schools (England), score 1-4 by URN")
def ofsted(settings, params):
    out = settings.out("ofsted") / "ofsted_latest.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    as_at, att = latest_ofsted_csv()
    src = dl.download(att["url"], settings.raw("ofsted") / f"ofsted_latest_{as_at:%Y%m}.csv",
                      force=settings.force, timeout=settings.timeout)
    t = pd.read_csv(src, encoding="utf-8-sig", na_values=["NULL"], dtype=str)
    # a report card is the newest judgement; else the last graded (OEIF) overall effectiveness,
    # or its quality of education where the overall grade was not given (Sept 2024 - Nov 2025)
    card = pd.concat([t[c].map(CARD) for c in CARD_AREAS if c in t], axis=1).mean(axis=1)
    oe = pd.to_numeric(t["Latest OEIF overall effectiveness"], errors="coerce")
    qe = pd.to_numeric(t["Latest OEIF quality of education"], errors="coerce")
    score = card.fillna(oe).fillna(qe)
    src_col = np.where(card.notna(), "report card", np.where(oe.notna(), "overall effectiveness",
                                                              np.where(qe.notna(), "quality of education", None)))
    date = pd.to_datetime(t["Inspection start date"].fillna(t["Inspection start date of latest OEIF graded inspection"]),
                          dayfirst=True, errors="coerce")
    df = pd.DataFrame({"urn": pd.to_numeric(t["URN"], errors="coerce").astype("Int64"),
                       "ofsted_phase": t["Ofsted phase"], "ofsted_score": score.round(2),
                       "ofsted_good_or_better": (score <= 2).where(score.notna()).astype("float"),
                       "ofsted_score_from": src_col, "ofsted_inspected": date.dt.date})
    df = df[df["urn"].notna()].drop_duplicates("urn")
    io.write_table(pa.Table.from_pandas(df, preserve_index=False), out,
                   meta={"source": att["url"], "as_at": as_at})
    log.info("ofsted: %d schools, %d with a score", len(df), int(df["ofsted_score"].notna().sum()))
    return [out]


EES = "https://api.education.gov.uk/statistics/v1"
KS2_SET = "019afee4-e5d0-72f9-9a8f-d7a1a56eac1d"   # Key stage 2 institution level - Schools (performance)
KS4_SET = "19e39901-a96c-be76-b9c2-6af54ae076d2"   # KS4 performance tables schools data


def _ees_csv(settings, set_id: str, name: str):
    meta = dl.get_json(f"{EES}/data-sets/{set_id}")
    ver = (meta.get("latestVersion") or {}).get("version", "0")
    dest = settings.raw("school_results") / f"{name}_v{ver}.csv"
    dl.download(f"{EES}/data-sets/{set_id}/csv", dest, force=settings.force, timeout=settings.timeout)
    return dest, meta


def _gz(path) -> str | None:
    """The API sends gzip; requests usually unzips it on the way, so check the file itself."""
    with open(path, "rb") as f:
        return "gzip" if f.read(2) == bytes([0x1F, 0x8B]) else None


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")             # z, c, x, low -> blank


@source("school_results", order=34, keys=["urn"],
        description="DfE KS2 and KS4 school results (England, state-funded), by URN")
def school_results(settings, params):
    out = settings.out("school_results") / "school_results.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    f2, m2 = _ees_csv(settings, params.get("ks2_data_set", KS2_SET), "ks2")
    f4, m4 = _ees_csv(settings, params.get("ks4_data_set", KS4_SET), "ks4")

    k2 = pd.read_csv(f2, compression=_gz(f2), dtype=str,
                     usecols=["time_period", "school_urn", "breakdown_topic", "breakdown", "subject",
                              "expected_standard_pupil_percent", "higher_standard_pupil_percent"])
    k2 = k2[(k2["subject"] == "Reading, writing and maths")]
    last = k2["time_period"].max()
    tot = k2[(k2["time_period"] == last) & (k2["breakdown_topic"] == "All pupils") & (k2["breakdown"] == "Total")].drop_duplicates("school_urn")
    avg = k2[(k2["time_period"] == last) & (k2["breakdown"] == "3 year average")].drop_duplicates("school_urn")
    ks2 = pd.DataFrame({"urn": tot["school_urn"],
                        "ks2_rwm_expected_pct": _num(tot["expected_standard_pupil_percent"]),
                        "ks2_rwm_higher_pct": _num(tot["higher_standard_pupil_percent"])}).set_index("urn")
    ks2["ks2_rwm_expected_3yr_pct"] = _num(avg.set_index("school_urn")["expected_standard_pupil_percent"])
    ks2["ks2_year"] = last

    k4 = pd.read_csv(f4, compression=_gz(f4), dtype=str,
                     usecols=["time_period", "school_urn", "breakdown", "version", "pupil_count",
                              "attainment8_average", "engmath_95_percent", "engmath_94_percent"])
    k4 = k4[k4["breakdown"] == "Total"].sort_values("time_period").drop_duplicates("school_urn", keep="last")
    ks4 = pd.DataFrame({"urn": k4["school_urn"], "ks4_attainment8": _num(k4["attainment8_average"]),
                        "ks4_engmath_5plus_pct": _num(k4["engmath_95_percent"]),
                        "ks4_engmath_4plus_pct": _num(k4["engmath_94_percent"]),
                        "ks4_year": k4["time_period"]}).set_index("urn")

    df = ks2.join(ks4, how="outer").reset_index()
    df["urn"] = pd.to_numeric(df["urn"], errors="coerce").astype("Int64")
    df = df[df["urn"].notna()]
    io.write_table(pa.Table.from_pandas(df, preserve_index=False), out,
                   meta={"ks2_version": (m2.get("latestVersion") or {}).get("version"),
                         "ks4_version": (m4.get("latestVersion") or {}).get("version")})
    log.info("school results: %d schools with KS2, %d with KS4", int(df["ks2_rwm_expected_pct"].notna().sum()),
             int(df["ks4_attainment8"].notna().sum()))
    return [out]
