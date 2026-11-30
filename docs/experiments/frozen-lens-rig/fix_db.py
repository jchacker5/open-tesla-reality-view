"""Copy the current model's lens settings (cameras.txt) and rig (rigs.txt) into a COLMAP database."""

import sqlite3
import struct
import sys
from pathlib import Path

db, txt = sys.argv[1], Path(sys.argv[2])
c = sqlite3.connect(db)
for line in (txt / "cameras.txt").read_text().splitlines():
    if line.startswith("#") or not line.strip():
        continue
    cid, model, w, h, *p = line.split()
    assert model == "OPENCV"
    c.execute(
        "update cameras set params=?, prior_focal_length=1 where camera_id=? and width=? and height=?",
        (struct.pack("8d", *map(float, p)), int(cid), int(w), int(h)),
    )
    assert c.total_changes, cid
for line in (txt / "rigs.txt").read_text().splitlines():
    if line.startswith("#") or not line.strip():
        continue
    tok = line.split()
    rig, rest = int(tok[0]), tok[4:]
    while rest:
        assert rest[0] == "CAMERA" and rest[2] == "1"
        sid, pose, rest = int(rest[1]), list(map(float, rest[3:10])), rest[10:]
        cur = c.execute(
            "update rig_sensors set sensor_from_rig=? where rig_id=? and sensor_id=? and sensor_type=0",
            (struct.pack("7d", *pose), rig, sid),
        )
        assert cur.rowcount == 1, sid
c.commit()
print("ok")
