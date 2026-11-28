"""Portable reliability summaries (no optional dependencies)."""
import csv
import io
import html

def summary_rows(report):
    rows=[]
    for name,r in report.results.items():
        rows.append(dict(method=name,eri=r["eri"],mean_distance=r["mean_distance"],
                         candidates=r["candidates"],admissible=r["admissible"],
                         defined=r["defined"],clipped=r["clipped"],
                         coverage=r["admissibility_rate"],
                         defined_rate=r["defined_rate"],
                         certified_reportable=r["certified_reportable"]))
    return rows

def to_csv(report):
    rows=summary_rows(report)
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
    return out.getvalue()

def to_html(report):
    rows=summary_rows(report)
    def cell(v):
        return html.escape("N/A" if v is None else (format(v,".6g") if isinstance(v,float) else str(v)))
    headers="".join("<th>"+cell(k)+"</th>" for k in rows[0])
    body="".join("<tr>"+"".join("<td>"+cell(v)+"</td>" for v in r.values())+"</tr>" for r in rows)
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><title>ERI-Bench reliability report</title>'
            '<style>body{font:16px system-ui;margin:2rem;line-height:1.5}table{border-collapse:collapse}th,td{padding:.5rem;border-bottom:1px solid #aaa;text-align:right}th:first-child,td:first-child{text-align:left}</style>'
            '<h1>ERI-Bench reliability report</h1><p>Protocol: '+cell(report.protocol)+
            '</p><p>Replicates per endpoint: '+cell(report.replicates)+'; seed: '+cell(report.seed)+
            '; shared forward rows: '+cell(report.forward_rows)+'</p><p>Self-noise (left/right): '+
            cell(report.self_noise[0])+' / '+cell(report.self_noise[1])+
            '</p><table><thead><tr>'+headers+'</tr></thead><tbody>'+body+
            '</tbody></table><p>All estimators reuse the same calls. Missing scores are not zero. '
            'Confidence intervals are marginal fixed-pair intervals, not aggregate or deployment guarantees. '
            'Forward rows are not FLOPs. Consistency is not faithfulness.</p></html>')
