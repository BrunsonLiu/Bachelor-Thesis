"""
统一可视化生成脚本 — 一键生成论文全部图片

使用方法: python regenerate_all.py
"""
import scripts  # noqa: F401 — sets up sys.path for thesis_code imports
import os
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, '..', 'thesis_figures')


def run_script(module_path: str, description: str):
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        from importlib import import_module
        mod = import_module(module_path)
        if hasattr(mod, 'main'):
            mod.main()
        else:
            print(f"  (no main() found, assuming script ran on import)")
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
    print(f"  Done in {time.time() - t0:.1f}s")


def main():
    print("=" * 60)
    print("  论文全部图片统一生成")
    print(f"  输出目录: {os.path.abspath(FIG_DIR)}")
    print("=" * 60)

    pipelines = [
        ('visualization.gen_ilp_comparison',       '图5.3  ILP精确求解对比'),
        ('visualization.gen_pareto_comparison_figures', '图5.4/5.5 Pareto前沿对比'),
        ('visualization.gen_convergence_figures',   '图5.6/5.7 收敛曲线'),
        ('visualization.regen_ablation',            '图5.8  消融实验Pareto对比'),
        ('visualization.visualize_k_sensitivity',   '图5.9/5.10/5.11 K值敏感性分析'),
    ]

    for module_path, desc in pipelines:
        run_script(module_path, desc)

    print(f"\n{'='*60}")
    print("  全部图片生成完毕！")
    print(f"  请检查: {os.path.abspath(FIG_DIR)}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
