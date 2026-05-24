import scripts  # noqa: F401 — sets up sys.path for thesis_code imports
import os

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

refs = [
    os.path.join(_PROJ_ROOT, 'thesis_figures/pareto_comparison/coord50-5-1_K3_pareto_comparison.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/pareto_comparison/coord100-10-2b_K6_pareto_comparison.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/pareto_comparison/barreto_Christ75_pareto_comparison.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/pareto_comparison/barreto_Or117_pareto_comparison.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/convergence/convergence_prodhon_n50.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/convergence/convergence_prodhon_n100.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/ablation/ablation_pareto_n20.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/ablation/ablation_pareto_n50.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/ablation/ablation_pareto_n100.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/ilp_comparison/ilp_comparison_pareto.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/k_sensitivity/k_sensitivity_pareto_front.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/k_sensitivity/k_sensitivity_hv_trend.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/k_sensitivity/k_sensitivity_objectives.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/k_sensitivity/k_sensitivity_empty_airport.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/data_distribution/data_distribution_prodhon_n20.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/data_distribution/data_distribution_prodhon_n100.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/data_distribution/data_distribution_barreto_Or117.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/data_distribution/data_distribution_barreto_Gaspelle6.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/data_distribution/data_distribution_changzhou_n100.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/case_study/常州_n40_K4_pareto.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/case_study/常州_n80_K6_pareto.png'),
    os.path.join(_PROJ_ROOT, 'thesis_figures/case_study/常州_n100_K6_pareto.png'),
]

print('=== Path Verification ===')
for ref in refs:
    exists = os.path.exists(ref)
    mtime = os.path.getmtime(ref) if exists else 'N/A'
    status = 'OK' if exists else 'MISSING'
    print(f'[{status}] {ref} (mtime={mtime})')
