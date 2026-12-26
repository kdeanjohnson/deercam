"""Checking the AI's recent labels: what it called each animal, newest first, until a person says it's right or
fixes it. Buck photos waiting for a name aren't here (Review asks about those); ones it matched on its own are."""
import json
from datetime import datetime, timedelta, timezone

from . import wildlife

FIXES = ("buck", "doe", "fawn", "unclear")  # besides the keys of wildlife.KINDS
KIND = """CASE WHEN d.species='other' THEN 'other' WHEN d.sex IN ('buck','doe','fawn') THEN d.sex ELSE 'unclear' END"""
OPEN = f"""d.status='analyzed' AND d.reviewed_at IS NULL AND d.crop_path IS NOT NULL AND p.path IS NOT NULL
           AND d.match_status IS NOT 'rejected' AND ({KIND}<>'buck' OR d.match_status='auto')"""
JOIN = "FROM detections d JOIN photos p USING(photo_id) LEFT JOIN cameras c USING(camera_id) LEFT JOIN bucks b ON b.id=d.buck_id"


def _since(days: int) -> str:
    return f"{datetime.now(timezone.utc) - timedelta(days=days):%Y-%m-%dT%H:%M:%S}"


def counts(conn, days: int) -> dict:
    out = dict.fromkeys(("buck", "doe", "fawn", "unclear", "other"), 0)
    out |= {r[0]: r[1] for r in conn.execute(f"SELECT {KIND}, COUNT(*) {JOIN} WHERE {OPEN} AND p.taken_utc>=? GROUP BY 1", (_since(days),))}
    return out | {"all": sum(out.values())}


def page(conn, days: int, kind: str = "all", limit: int = 24) -> list:
    """Rows still to check, newest first, with .kind."""
    where, args = "", [_since(days)]
    if kind != "all":
        where, args = f"AND {KIND}=?", args + [kind]
    return conn.execute(f"""SELECT d.id, d.crop_path, d.analysis_json, d.animal, d.buck_id, d.match_confidence, b.name AS buck, b.generic,
                                   p.path, p.taken_utc, p.meta_json, COALESCE(c.name, p.camera_id) AS camera, {KIND} AS kind
                            {JOIN} WHERE {OPEN} AND p.taken_utc>=? {where} ORDER BY p.taken_utc DESC, d.id DESC LIMIT ?""", (*args, limit)).fetchall()


def text(r) -> str:
    """The label in words: his name when it's matched to a named buck, else what kind of animal."""
    if r["kind"] == "other":
        try:
            said = json.loads(r["analysis_json"] or "{}").get("other_species")
        except ValueError:
            said = None
        return wildlife.KINDS.get(r["animal"] or wildlife.classify(said), wildlife.KINDS["other"])[0]
    if r["kind"] == "buck" and r["buck"] and not r["generic"]:
        return r["buck"]
    return {"buck": "Buck", "doe": "Doe", "fawn": "Fawn"}.get(r["kind"], "Deer, unclear")


def still_open(conn, ids: list[int]) -> list:
    """Of these, the ones nobody has decided on meanwhile."""
    marks = ",".join("?" * len(ids))
    return conn.execute(f"SELECT d.id, d.buck_id, b.generic, {KIND} AS kind {JOIN} WHERE {OPEN} AND d.id IN ({marks})", ids).fetchall()


def fix(conn, ids: list[int], label: str) -> None:
    """Say what these animals really are. Any buck they were matched to loses them; a new buck waits in Review for
    his name, everything else leaves matching for good."""
    if label not in FIXES and label not in wildlife.KINDS:
        raise ValueError(f"unknown label {label}")
    if label in wildlife.KINDS:
        species, animal, sex = "other", label, None
    else:
        species, animal, sex = "deer", None, "unknown" if label == "unclear" else label
    status, reason = ("review", "a person said this is a buck") if label == "buck" else (None, None)
    conn.executemany("""UPDATE detections SET species=?, animal=?, sex=?, buck_id=NULL, match_status=?, match_confidence=NULL,
                        match_reason=? WHERE id=?""", [(species, animal, sex, status, reason, i) for i in ids])
