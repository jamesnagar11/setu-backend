import json
import sqlite3
from collections import Counter


class Catalog:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS edges(parent TEXT,target TEXT,label TEXT,context TEXT,heading TEXT,PRIMARY KEY(parent,target,label,context,heading));
        CREATE INDEX IF NOT EXISTS target_edges ON edges(target);
        CREATE TABLE IF NOT EXISTS jobs(url TEXT PRIMARY KEY,status TEXT,count INTEGER,detail TEXT);
        CREATE TABLE IF NOT EXISTS assets(url TEXT PRIMARY KEY,final TEXT,mime TEXT,digest TEXT);
        CREATE TABLE IF NOT EXISTS extracted(url TEXT PRIMARY KEY,title TEXT,blocks TEXT);
        CREATE TABLE IF NOT EXISTS extraction_versions(url TEXT PRIMARY KEY,version INTEGER);
        CREATE TABLE IF NOT EXISTS direct(url TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS uploaded(id TEXT PRIMARY KEY,fingerprint TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS parents(id TEXT PRIMARY KEY,url TEXT,spans TEXT);
        CREATE TABLE IF NOT EXISTS vectors(cache_key TEXT PRIMARY KEY,data BLOB);
        CREATE TABLE IF NOT EXISTS coverage(url TEXT PRIMARY KEY,spans INTEGER,uncovered INTEGER,expected INTEGER,recovered INTEGER);
        CREATE TABLE IF NOT EXISTS evidence(url TEXT PRIMARY KEY,data TEXT);
        """)

    def edge(self, parent, target, label="", context="", heading=""):
        self.db.execute(
            "INSERT OR IGNORE INTO edges VALUES(?,?,?,?,?)",
            (parent, target, label, context, heading),
        )

    def mark(self, url, status, count=0, detail=""):
        self.db.execute(
            "INSERT OR REPLACE INTO jobs VALUES(?,?,?,?)", (url, status, count, detail)
        )
        self.db.commit()

    def pending(self, records):
        """Return changed or unacknowledged points for this collection."""
        import hashlib

        batch = []
        for point in records:
            fingerprint = hashlib.sha256(
                json.dumps(point, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            row = self.db.execute(
                "SELECT fingerprint FROM uploaded WHERE id=?", (point["id"],)
            ).fetchone()
            if not row or row[0] != fingerprint:
                batch.append((point, fingerprint))
        return batch

    def acknowledge(self, batch):
        self.db.executemany(
            "INSERT OR REPLACE INTO uploaded VALUES(?,?)",
            ((p["id"], digest) for p, digest in batch),
        )
        self.db.commit()

    def references(self, urls):
        return [
            dict(parent=p, target=u, label=l, context=c, heading=h)
            for u in urls
            for p, l, c, h in self.db.execute(
                "SELECT parent,label,context,heading FROM edges WHERE target=? ORDER BY parent,label,context,heading",
                (u,),
            )
        ]

    def report(self, manifest, root, manifest_rows=()):
        rows = [
            dict(url=u, status=s, points=n, reason=d, seed=u in manifest)
            for u, s, n, d in self.db.execute("SELECT * FROM jobs ORDER BY url")
        ]
        summary = {}
        for row in rows:
            key = row["status"]
            summary[key] = summary.get(key, 0) + 1
        report = dict(
            seed_count=len(manifest),
            accounted_seeds=sum(r["seed"] for r in rows),
            summary=summary,
            resources=rows,
        )
        outcomes = {r["url"]: r for r in rows}
        report["manifest_rows"] = [
            dict(
                row,
                status=outcomes.get(row["canonical_url"], {}).get("status", "pending"),
            )
            for row in manifest_rows
        ]
        report["discovered_count"] = sum(not row["seed"] for row in rows)
        report["fetched_formats"] = dict(
            self.db.execute("SELECT mime,COUNT(*) FROM assets GROUP BY mime")
        )
        rules = Counter()
        quality = Counter()
        for (saved,) in self.db.execute("SELECT data FROM evidence"):
            for point in json.loads(saved):
                rules.update(point["rules_applied"])
                quality.update(point["quality_flags"])
        report["coverage"] = dict(
            zip(
                (
                    "inventoried_spans",
                    "uncovered_spans",
                    "expected_points",
                    "fallback_blocks",
                ),
                self.db.execute(
                    "SELECT coalesce(sum(spans),0),coalesce(sum(uncovered),0),coalesce(sum(expected),0),coalesce(sum(recovered),0) FROM coverage c JOIN jobs j USING(url) WHERE j.status!='duplicate'"
                ).fetchone(),
            )
        )
        report["pending_documents"] = sum(
            summary.get(s, 0) for s in ("ready", "failed")
        )
        report["pending_points"] = self.db.execute(
            "SELECT coalesce(sum(max(0,c.expected-CASE WHEN j.status IN ('indexed','partial','reference-only') THEN j.count ELSE 0 END)),0) FROM coverage c JOIN jobs j USING(url) WHERE j.status!='duplicate'"
        ).fetchone()[0]
        report["source_failures_by_stage"] = dict(
            self.db.execute(
                "SELECT CASE WHEN detail LIKE 'index:%' THEN 'index' WHEN status='blocked' THEN 'blocked' ELSE 'acquisition' END,count(*) FROM jobs WHERE status IN ('failed','blocked') GROUP BY 1"
            )
        )
        report["linked_gaps"] = [
            {
                "url": url,
                "label": label,
                "referring_pages": parents,
                "status": status,
                "reason": detail,
            }
            for url, label, parents, status, detail in self.db.execute("""
                SELECT j.url, MAX(NULLIF(e.label,'')), COUNT(DISTINCT e.parent), j.status, j.detail
                FROM jobs j JOIN edges e ON e.target=j.url
                WHERE j.status IN ('failed','blocked','partial','reference-only')
                GROUP BY j.url ORDER BY 3 DESC,j.url
            """)
        ]
        report["rule_counts"] = dict(rules)
        report["quality_flags"] = dict(quality)
        import tempfile
        from pathlib import Path

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf8", dir=root, delete=False
        ) as tmp:
            json.dump(report, tmp, ensure_ascii=False, indent=2)
        Path(tmp.name).replace(root / "report.json")
        return report
