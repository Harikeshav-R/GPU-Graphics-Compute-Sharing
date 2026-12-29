"""A03: summarize Nsight Systems 2024.7 exports without emitting trace identities."""
import sqlite3
import sys


with sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True) as db:
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def report(label, sql):
        print(label, db.execute(sql).fetchall())

    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "OPENGL_API", "OPENGL_WORKLOAD"):
        if table not in tables:
            print(table, "absent")
            continue
        report(table + " rows, positive spans", f"SELECT count(*), sum(end > start) FROM {table}")
        if table == "CUPTI_ACTIVITY_KIND_KERNEL":
            report("affine kernels", """SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                   JOIN StringIds s ON k.shortName=s.id WHERE s.value='affine' AND k.end>k.start""")
        if table == "OPENGL_API":
            report("GL calls", """SELECT s.value, count(*) FROM OPENGL_API a JOIN StringIds s ON a.nameId=s.id
                   WHERE s.value IN ('glDrawArrays','glReadPixels','glClear','eglSwapBuffers') GROUP BY s.value""")
        if table == "OPENGL_WORKLOAD":
            report("GL batch boundaries", """SELECT a.value, b.value, count(*) FROM OPENGL_WORKLOAD w
                   LEFT JOIN StringIds a ON w.nameId=a.id LEFT JOIN StringIds b ON w.endNameId=b.id
                   GROUP BY a.value, b.value LIMIT 12""")

    if "GPU_METRICS" in tables:
        report("GPU metric rows, timestamps, types", """SELECT count(*), count(DISTINCT timestamp),
               count(DISTINCT typeId) FROM GPU_METRICS""")
        report("sampled names", """SELECT DISTINCT t.metricName FROM GPU_METRICS g
               JOIN TARGET_INFO_GPU_METRICS t USING (typeId, metricId) ORDER BY 1""")
    else:
        print("GPU_METRICS absent")
    if "DIAGNOSTIC_EVENT" in tables:
        report("diagnostic severity, count, loss mentions", """SELECT severity, count(*),
               sum(text LIKE '%drop%' OR text LIKE '%lost%' OR text LIKE '%overflow%')
               FROM DIAGNOSTIC_EVENT GROUP BY severity""")
