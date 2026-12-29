import csv
import html
from datetime import datetime
from pathlib import Path

RESULTS_PATH = Path("outputs/results.csv")
LABELS_PATH = Path("labels.csv")
OUTPUT_PATH = Path("outputs/report.html")


def load_labels(path: Path) -> dict[str, int]:
    labels = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels[row["clip_id"].strip()] = int(row["label"])
    return labels


def load_results(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_report() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing {RESULTS_PATH}. Run run_pipeline.py first.")

    rows = load_results(RESULTS_PATH)
    labels = load_labels(LABELS_PATH)

    total = len(rows)
    stage2_called = sum(1 for r in rows if str(r.get("verifier_called", "")).lower() == "true")
    stage2_skipped = total - stage2_called
    compute_saved_pct = (stage2_skipped / total * 100) if total else 0.0

    tp = tn = fp = fn = 0
    for r in rows:
        cid = r["clip_id"].strip()
        pred = int(r["prediction"])
        truth = labels.get(cid)
        if truth is None:
            continue
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 0:
            tn += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 1 and pred == 0:
            fn += 1

    evaluated = tp + tn + fp + fn
    accuracy = ((tp + tn) / evaluated * 100) if evaluated else 0.0
    precision = (tp / (tp + fp) * 100) if (tp + fp) else 0.0
    recall = (tp / (tp + fn) * 100) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    far = (fp / (fp + tn) * 100) if (fp + tn) else 0.0

    normal_scores = [float(r["fused_score"]) for r in rows if int(r["prediction"]) == 0]
    theft_scores = [float(r["fused_score"]) for r in rows if int(r["prediction"]) == 1]
    margin = (min(theft_scores) - max(normal_scores)) if (normal_scores and theft_scores) else 0.0

    bars_html = ""
    table_rows_html = ""
    for r in rows:
        cid = html.escape(r["clip_id"])
        event = html.escape(r.get("stage1_event", ""))
        zone = html.escape(r.get("zone", ""))
        pose_score = float(r["pose_score"])
        v_score = r.get("verifier_score", "")
        v_score_fmt = f"{float(v_score):.4f}" if v_score != "" else "skipped"
        fused = float(r["fused_score"])
        pred = int(r["prediction"])
        peak_t = r.get("peak_time_sec", "")
        reasoning = html.escape(r.get("reasoning", ""))

        bar_color = "#dc2626" if pred == 1 else "#059669"
        badge_cls = "badge-alert" if pred == 1 else "badge-normal"
        badge_txt = "THEFT ALERT" if pred == 1 else "NORMAL"
        truth = labels.get(r["clip_id"].strip())
        truth_txt = "—" if truth is None else ("Theft (1)" if truth == 1 else "Normal (0)")
        match_icon = "—" if truth is None else ("✓" if truth == pred else "✗")
        match_cls = "match-ok" if truth == pred else "match-bad"

        bars_html += f"""
        <div class="bar-row">
          <div class="bar-label">{cid}</div>
          <div class="bar-track">
            <div class="bar-fill" style="width: {min(fused * 100, 100):.1f}%; background: {bar_color};"></div>
            <div class="threshold-line" style="left: 55%;" title="Decision threshold (~0.55)"></div>
          </div>
          <div class="bar-value">{fused:.4f}</div>
        </div>
        """

        table_rows_html += f"""
        <tr>
          <td class="mono fw">{cid}</td>
          <td class="mono">{event}</td>
          <td><span class="pill">{zone}</span></td>
          <td class="num">{pose_score:.4f}</td>
          <td class="num">{v_score_fmt}</td>
          <td class="num fw">{fused:.4f}</td>
          <td><span class="badge {badge_cls}">{badge_txt}</span></td>
          <td class="center">{truth_txt} <span class="{match_cls}">{match_icon}</span></td>
          <td class="num">{peak_t}s</td>
          <td class="reason">{reasoning}</td>
        </tr>
        """

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Retail Theft Detection — Validation Report</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #1d4ed8;
      --green: #059669;
      --red: #dc2626;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 32px 24px 56px;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      border-bottom: 2px solid var(--border);
      padding-bottom: 18px;
      margin-bottom: 28px;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .eyebrow {{
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 4px;
    }}
    h1 {{ margin: 0; font-size: 28px; letter-spacing: -0.02em; }}
    .meta {{ font-size: 13px; color: var(--muted); text-align: right; }}
    .grid-kpi {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{ font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 28px; font-weight: 700; margin: 6px 0 2px; letter-spacing: -0.02em; }}
    .kpi-sub {{ font-size: 12px; color: var(--muted); }}
    .two-col {{
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 16px;
      margin-bottom: 24px;
    }}
    @media (max-width: 860px) {{
      .two-col {{ grid-template-columns: 1fr; }}
      .meta {{ text-align: left; }}
    }}
    h2 {{
      font-size: 16px;
      margin: 0 0 14px;
      font-weight: 700;
    }}
    .bar-row {{
      display: grid;
      grid-template-columns: 150px 1fr 64px;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
      font-size: 13px;
    }}
    .bar-label {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--text); }}
    .bar-track {{
      position: relative;
      height: 16px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .threshold-line {{
      position: absolute;
      top: 0; bottom: 0;
      width: 2px;
      background: #0f172a;
      opacity: 0.55;
    }}
    .bar-value {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; text-align: right; font-weight: 600; }}
    .cm {{
      width: 100%;
      border-collapse: collapse;
      text-align: center;
      font-size: 13px;
      margin-top: 8px;
    }}
    .cm th, .cm td {{ border: 1px solid var(--border); padding: 14px 10px; }}
    .cm th {{ background: #f1f5f9; font-weight: 600; color: var(--muted); font-size: 12px; }}
    .cm-good {{ background: #ecfdf5; color: #065f46; font-weight: 700; font-size: 18px; }}
    .cm-zero {{ background: #ffffff; color: #94a3b8; font-size: 16px; }}
    .table-wrap {{ overflow-x: auto; }}
    table.results {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    table.results th {{
      text-align: left;
      padding: 10px 12px;
      border-bottom: 2px solid var(--border);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      white-space: nowrap;
    }}
    table.results td {{
      padding: 11px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
    .fw {{ font-weight: 600; }}
    .num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
    .center {{ text-align: center; white-space: nowrap; }}
    .pill {{
      display: inline-block;
      background: #f1f5f9;
      color: #334155;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 600;
    }}
    .badge {{
      display: inline-block;
      padding: 3px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.03em;
      white-space: nowrap;
    }}
    .badge-alert {{ background: #fef2f2; color: #b91c1c; }}
    .badge-normal {{ background: #ecfdf5; color: #047857; }}
    .match-ok {{ color: var(--green); font-weight: 700; }}
    .match-bad {{ color: var(--red); font-weight: 700; }}
    .reason {{ color: var(--muted); font-size: 12px; max-width: 280px; }}
    .note {{
      margin-top: 20px;
      font-size: 12px;
      color: var(--muted);
      background: #f1f5f9;
      padding: 12px 16px;
      border-radius: 8px;
    }}
    .legend {{ font-size: 11px; color: var(--muted); margin-top: 8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <div class="eyebrow">Hybrid Computer Vision Pipeline · YOLO11n-pose + CLIP</div>
        <h1>Retail Theft Detection — Validation Report</h1>
      </div>
      <div class="meta">
        Generated: {generated_at}<br />
        Evaluated Clips: {total} ({stage2_skipped} filtered at Stage 1)
      </div>
    </header>

    <section class="grid-kpi">
      <div class="card">
        <div class="kpi-label">Accuracy</div>
        <div class="kpi-val" style="color: var(--green);">{accuracy:.1f}%</div>
        <div class="kpi-sub">{tp + tn} / {evaluated} clips matched</div>
      </div>
      <div class="card">
        <div class="kpi-label">Precision / Recall</div>
        <div class="kpi-val">{precision:.0f}% / {recall:.0f}%</div>
        <div class="kpi-sub">F1 Score: {f1:.1f}%</div>
      </div>
      <div class="card">
        <div class="kpi-label">False Alarm Rate</div>
        <div class="kpi-val">{far:.1f}%</div>
        <div class="kpi-sub">{fp} false positive(s)</div>
      </div>
      <div class="card">
        <div class="kpi-label">Stage 2 Compute Saved</div>
        <div class="kpi-val" style="color: var(--accent);">{compute_saved_pct:.0f}%</div>
        <div class="kpi-sub">CLIP skipped on {stage2_skipped}/{total} clips</div>
      </div>
      <div class="card">
        <div class="kpi-label">Class Separation Margin</div>
        <div class="kpi-val">+{margin:.2f}</div>
        <div class="kpi-sub">Gap: max normal vs. min theft</div>
      </div>
    </section>

    <section class="two-col">
      <div class="card">
        <h2>Fused Suspicion Score by Clip</h2>
        {bars_html}
        <div class="legend">Green = classified normal · Red = theft alert · Vertical line marks ~0.55 decision threshold.</div>
      </div>

      <div class="card">
        <h2>Confusion Matrix</h2>
        <table class="cm">
          <thead>
            <tr>
              <th></th>
              <th>Predicted Normal (0)</th>
              <th>Predicted Theft (1)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>Actual Normal (0)</th>
              <td class="cm-good">TN: {tn}</td>
              <td class="cm-zero">FP: {fp}</td>
            </tr>
            <tr>
              <th>Actual Theft (1)</th>
              <td class="cm-zero">FN: {fn}</td>
              <td class="cm-good">TP: {tp}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Per-Clip Inference Breakdown</h2>
      <div class="table-wrap">
        <table class="results">
          <thead>
            <tr>
              <th>Clip ID</th>
              <th>Stage 1 Event</th>
              <th>Zone</th>
              <th>Pose Score</th>
              <th>CLIP Score</th>
              <th>Fused</th>
              <th>Decision</th>
              <th>Ground Truth</th>
              <th>Peak</th>
              <th>Reasoning</th>
            </tr>
          </thead>
          <tbody>
            {table_rows_html}
          </tbody>
        </table>
      </div>
      <div class="note">
        <strong>Scope note:</strong> Results reflect an initial {total}-clip sanity-check set designed to validate the two-stage architecture and Stage 1 compute gating. Next recommended benchmark: 20–50+ clips covering crowded aisles, dim lighting, occlusions, and large personal bags.
      </div>
    </section>
  </div>
</body>
</html>
"""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(doc, encoding="utf-8")
    print(f"Report generated: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    build_report()
