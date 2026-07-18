"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.section37_interpretability import *  # noqa: F401,F403

# ============================================================
# 4.1 Export the consolidated Excel workbook
# ============================================================
excel_path = OUT_DIR / 'AC_article_section_all_results.xlsx'
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    pd.DataFrame({
        'Item': ['DataPath', 'FAST_RUN', 'BestPreprocess', 'n_samples', 'n_wavelengths', 'n_targets', 'OutputDir'],
        'Value': [str(DATA_PATH), FAST_RUN, BEST_PREPROCESS, len(X_raw), len(wavelengths), len(TARGET_NAMES), str(OUT_DIR)]
    }).to_excel(writer, sheet_name='README', index=False)
    overview.to_excel(writer, sheet_name='3_1_Dataset_overview', index=False)
    presence_df.to_excel(writer, sheet_name='3_1_Label_coverage', index=False)
    summary_df.to_excel(writer, sheet_name='3_1_Target_summary', index=False)
    corr.to_excel(writer, sheet_name='3_1_Target_correlation')
    split_df.to_excel(writer, sheet_name='3_2_Split_overview', index=False)
    prep_df.to_excel(writer, sheet_name='3_2_Preprocess_benchmark', index=False)
    baseline_summary.to_excel(writer, sheet_name='3_2_Baseline_summary', index=False)
    baseline_metrics.to_excel(writer, sheet_name='3_2_Baseline_by_target', index=False)
    wgan_log.to_excel(writer, sheet_name='3_3_WGAN_log', index=False)
    ratio_df.to_excel(writer, sheet_name='3_3_WGAN_ratio', index=False)
    sim_df.to_excel(writer, sheet_name='3_3_WGAN_similarity', index=False)
    peak_df.to_excel(writer, sheet_name='3_3_Peak_descriptors', index=False)
    all_compare_summary.to_excel(writer, sheet_name='3_4_Model_comparison', index=False)
    all_compare_metrics.to_excel(writer, sheet_name='3_4_Model_by_target', index=False)
    prediction_df.to_excel(writer, sheet_name='3_4_Final_predictions', index=False)
    ablation_summary_df.to_excel(writer, sheet_name='3_5_Ablation_summary', index=False)
    ablation_metric_df.to_excel(writer, sheet_name='3_5_Ablation_by_target', index=False)
    loso_summary_df.to_excel(writer, sheet_name='3_6_LOSO_summary', index=False)
    loso_metric_df.to_excel(writer, sheet_name='3_6_LOSO_by_target', index=False)
    uq_summary_df.to_excel(writer, sheet_name='3_6_UQ_summary', index=False)
    coverage_cal.to_excel(writer, sheet_name='3_6_UQ_calibrated', index=False)
    system_target_metrics.to_excel(writer, sheet_name='3_7_System_target', index=False)
    importance_df.to_excel(writer, sheet_name='3_7_Key_wavelengths', index=False)
    band_df.to_excel(writer, sheet_name='3_7_Band_importance', index=False)
    if 'loso_common_fewshot_metric_df' in globals():
        loso_common_fewshot_metric_df.to_excel(
            writer, sheet_name='3_6_Fewshot_by_repeat', index=False
        )
    if 'loso_common_fewshot_summary' in globals():
        loso_common_fewshot_summary.to_excel(
            writer, sheet_name='3_6_Fewshot_summary', index=False
        )
print('Excel exported:', excel_path)

# Create a figure index.
fig_index = pd.DataFrame([{'Figure': p.name, 'Path': str(p)} for p in sorted(FIG_DIR.glob('*.png'))])
fig_index.to_csv(TABLE_DIR / 'figure_index.csv', index=False, encoding='utf-8-sig')
display(fig_index)

# Save ensemble model weights.
for i, m in enumerate(models):
    torch.save(m.state_dict(), MODEL_DIR / f'final_transformer_ensemble_{i+1}.pt')

# Create a compressed result package.
zip_path = OUT_DIR.with_suffix('.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in OUT_DIR.rglob('*'):
        if p.is_file():
            zf.write(p, p.relative_to(OUT_DIR.parent))
print('ZIP exported:', zip_path)

