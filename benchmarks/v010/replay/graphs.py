"""Inspect a single-engine nsys SQLite export with CUDA graph node tracing."""
import sqlite3
import statistics
import sys
from pathlib import Path

db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + '?mode=ro', uri=True)
rows = db.execute("""
    WITH graphs AS (
      SELECT k.correlationId id, k.graphId graph, k.globalPid pid,
             min(k.start) first_gpu, count(*) n, count(distinct k.graphNodeId) nodes
      FROM CUPTI_ACTIVITY_KIND_KERNEL k WHERE k.graphId > 0 GROUP BY 1,2,3
    )
    SELECT g.graph, g.n, g.nodes, (r.end-r.start)/1e3, (first_gpu-r.start)/1e3
    FROM graphs g JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
    ON r.correlationId=g.id AND (r.globalTid >> 24)=(g.pid >> 24)
    JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
    ORDER BY first_gpu
""").fetchall()
# Select by kernel count for this build only. Exclude the first verify submission.
v = [r for r in rows if r[1] > 1000][1:]
if not v:
    raise ValueError('missing graph nodes or changed graph shape')
print('verify launches', len(v), 'distinct kernel nodes', sorted({r[2] for r in v}))
for i, key in [(3, 'launch_us'), (4, 'first_gpu_us')]:
    x = sorted(r[i] for r in v)
    print(key, 'median', statistics.median(x), 'p95', x[int(.95 * len(x))])
for row in db.execute("""
    SELECT s.value,k.gridX,k.gridY,k.gridZ,k.registersPerThread,
           count(*),round(avg(k.end-k.start)*.001,2)
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
    WHERE s.value LIKE 'attn_part_tc%' GROUP BY 1,2,3,4,5
"""):
    print(*row)
