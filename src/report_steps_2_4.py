"""Render evaluation tables from saved measurements."""
from study_core import *

MAIN=['Adaptive audited','Fixed + learned gate','Gaussian adaptive control',
      'Grad-CAM confidence','Probability-retention heuristic']

def md(frame, digits=4):
    def fmt(value):
        if pd.isna(value): return '—'
        if isinstance(value,(float,np.floating)): return f'{value:.{digits}f}'
        return str(value).replace('|','\\|').replace('\n',' ')
    rows=['| '+' | '.join(map(str,frame.columns))+' |',
          '| '+' | '.join(['---']*len(frame.columns))+' |']
    rows += ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(rows)

def summary_table(frame,policies=MAIN):
    d=frame[frame.policy.isin(policies)]
    out=[]
    for policy in policies:
        z=d[d.policy==policy];row={'Policy':policy}
        for col in ['aurc','mean_iou','joint_failure']:
            row[col]=f'{z[col].mean():.4f} ± {z[col].std(ddof=1):.4f}'
        out.append(row)
    return pd.DataFrame(out)

def candidate_ceiling(candidates, rows):
    c=candidates[candidates.row.isin(rows)]
    e=c[c.method.isin(['Grad-CAM','Integrated Gradients']) & c.valid_map.astype(bool) & c.numerical_pass.astype(bool)]
    out=[]
    for name,z in [('All 20 candidates (diagnostic oracle)',c),('Audited Grad-CAM/IG candidates',e),('Gaussian 5 areas',c[c.method=='Gaussian prior'])]:
        best_iou=z.groupby('row').iou.max().reindex(rows).fillna(0)
        no_success=z.assign(_failure=z.failure.astype(float)).groupby('row')['_failure'].min().reindex(rows).fillna(1)
        out.append({'candidate_family':name,'n_images':len(rows),'no_candidate_iou_ge_0.30':(best_iou<.30).mean(),
                    'no_joint_success_candidate':no_success.mean(),'oracle_mean_iou':best_iou.mean()})
    return pd.DataFrame(out)

LEGACY_TITLES = {
    "Selector-validation": "Selector Validation",
    "Параметри Random Forest": "Random Forest Tuning",
    "ISIC: summary": "ISIC 2017 Policy Summary",
    "ISIC: окрема перевірка внеску ознак": "ISIC 2017 Feature Ablations",
    "ISIC: paired bootstrap": "ISIC 2017 Paired Bootstrap",
    "ISIC: components": "ISIC 2017 Failure Components",
    "ISIC: класифікація": "ISIC 2017 Classification",
    "ISIC: межа сімейства кандидатів": "ISIC 2017 Candidate Upper Bounds",
    "Чисельні перевірки": "ISIC 2017 Integrated Gradients Completeness",
    "Залежність карт від голови: development sanity-check": "Classifier Head Randomization",
    "Додаткова номінальна калібрація": "Exploratory Risk Calibration",
    "PH2: summary": "PH2 Policy Summary",
    "PH2: paired bootstrap": "PH2 Paired Bootstrap",
    "PH2: components": "PH2 Failure Components",
    "PH2: абляції": "PH2 Feature Ablations",
    "PH2: межа сімейства кандидатів": "PH2 Candidate Upper Bounds",
    "PH2: класифікація": "PH2 Classification",
    "PH2: чисельна перевірка IG": "PH2 Integrated Gradients Completeness",
    "PH2: summary, bootstrap, components і класифікація": "PH2 Evaluation Status"
}

LEGACY_STATUS = {
    "Розділ": "Section",
    "Статус": "Status",
    "Не обчислено — немає архіву PH2": "Unavailable: missing PH2 archive",
    "Не обчислено": "Unavailable",
    "MEL AUROC / частка прогнозів SK": "Melanoma AUROC / SK prediction fraction"
}


def results_tables(markdown):
    sections = []
    heading = None
    table = []

    for line in markdown.splitlines():
        if line.startswith("## "):
            if table:
                sections.append((heading, table))
            title = line.removeprefix("## ").strip()
            heading = LEGACY_TITLES.get(title, title)
            table = []
        elif heading and line.startswith("|") and line.rstrip().endswith("|"):
            if heading == "PH2 Evaluation Status":
                for previous, current in LEGACY_STATUS.items():
                    line = line.replace(previous, current)
            table.append(line)

    if table:
        sections.append((heading, table))

    return "\n\n".join(
        "### " + heading + "\n\n" + "\n".join(rows)
        for heading, rows in sections
    )


ABLATION_POLICIES = [
    "Adaptive audited",
    "Adaptive no prior_overlap",
    "Adaptive no spatial",
    "Adaptive no interventions",
    "Adaptive includes Grad-CAM++",
]


def classification_table(metrics):
    return pd.DataFrame([
        {"metric": key, "value": value}
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    ])


def build_report():
    validation = pd.read_csv(R / "step2_selector_validation.csv").rename(
        columns={
            "dev_aurc": "aurc",
            "dev_iou": "mean_iou",
            "dev_joint_failure": "joint_failure",
        }
    )
    tuning = pd.read_csv(R / "step2_rf_tuning.csv")
    tuning["max_depth"] = tuning.max_depth.map(
        lambda depth: "None" if depth == -1 else str(int(depth))
    )

    isic_ranking = pd.read_csv(R / "ranking_summary.csv")
    isic_metrics = json.loads((R / "classification_metrics.json").read_text())["locked_test"]
    isic_bootstrap = pd.read_csv(R / "paired_bootstrap.csv")
    isic_rows = np.sort(pd.read_csv(R / "selected_test_predictions.csv", usecols=["row"]).row.unique())
    isic_candidates = pd.read_csv(R / "step2_candidates_with_prior_overlap.csv")
    isic_ig = pd.read_csv(R / "ig_completeness.csv")
    isic_ig_summary = pd.DataFrame([{
        "n_images": len(isic_ig),
        "fallback_128_fraction": (isic_ig.ig_nodes_used == 128).mean(),
        "final_IG_pass_fraction": isic_ig.ig_numerical_pass.mean(),
        "median_absolute_completeness_error": isic_ig.ig_absolute_error.median(),
        "median_stabilized_error": isic_ig.ig_stabilized_error.median(),
        "median_raw_relative_error": isic_ig.ig_relative_error.median(),
        "max_raw_relative_error": isic_ig.ig_relative_error.max(),
        "max_absolute_error": isic_ig.ig_absolute_error.max(),
    }])

    sections = [
        ("Selector Validation", md(summary_table(validation))),
        ("Random Forest Tuning", md(tuning, digits=6)),
        ("ISIC 2017 Policy Summary", md(summary_table(isic_ranking))),
        ("ISIC 2017 Feature Ablations", md(summary_table(isic_ranking, ABLATION_POLICIES))),
        ("ISIC 2017 Paired Bootstrap", md(isic_bootstrap.drop(columns=["interpretation"], errors="ignore"))),
        ("ISIC 2017 Failure Components", md(pd.read_csv(R / "isic_test_components.csv"))),
        ("ISIC 2017 Classification", md(classification_table(isic_metrics))),
        ("ISIC 2017 Candidate Upper Bounds", md(candidate_ceiling(isic_candidates, isic_rows))),
        ("ISIC 2017 Integrated Gradients Completeness", md(isic_ig_summary)),
    ]

    sanity = R / "development_head_randomization.csv"
    if sanity.exists():
        correlations = (
            pd.read_csv(sanity)
            .groupby("method")
            .head_randomization_spearman.agg(["count", "mean", "median", "min", "max"])
            .reset_index()
        )
        sections.append(("Classifier Head Randomization", md(correlations)))

    if (R / "minimum_calibratable_risk.json").exists():
        calibration = pd.read_csv(R / "primary_calibration_summary.csv")
        sections.append(("Exploratory Risk Calibration", md(calibration)))

    ph2_classification = R / "ph2_classification.json"
    if ph2_classification.exists():
        ph2_ranking = pd.read_csv(R / "ph2_ranking_summary.csv")
        ph2_candidates = pd.read_csv(R / "ph2_candidates.csv")
        ph2_rows = np.sort(ph2_candidates.row.unique())
        ph2_metrics = json.loads(ph2_classification.read_text())
        sections.extend([
            ("PH2 Policy Summary", md(summary_table(ph2_ranking))),
            ("PH2 Paired Bootstrap", md(pd.read_csv(R / "ph2_paired_bootstrap.csv"))),
            ("PH2 Failure Components", md(pd.read_csv(R / "ph2_components.csv"))),
            ("PH2 Feature Ablations", md(summary_table(ph2_ranking, ABLATION_POLICIES))),
            ("PH2 Candidate Upper Bounds", md(candidate_ceiling(ph2_candidates, ph2_rows))),
            ("PH2 Classification", md(classification_table(ph2_metrics))),
        ])

        ph2_ig_file = R / "ph2_ig_completeness.csv"
        if ph2_ig_file.exists():
            ph2_ig = pd.read_csv(ph2_ig_file)
            ph2_ig_summary = pd.DataFrame([{
                "n_images": len(ph2_ig),
                "fallback_128_fraction": (ph2_ig.ig_nodes_used == 128).mean(),
                "final_IG_pass_fraction": ph2_ig.ig_numerical_pass.mean(),
                "median_absolute_error": ph2_ig.ig_absolute_error.median(),
                "median_stabilized_error": ph2_ig.ig_stabilized_error.median(),
            }])
            sections.append(("PH2 Integrated Gradients Completeness", md(ph2_ig_summary)))
    else:
        sections.append((
            "PH2 Evaluation Status",
            "| Dataset | Status |\n| --- | --- |\n| PH2 | Unavailable: missing PH2 archive |",
        ))

    target = R / "FINAL_SUMMARY.md"
    body = "\n\n".join(f"## {heading}\n\n{table}" for heading, table in sections)
    target.write_text(body + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    print(build_report())
