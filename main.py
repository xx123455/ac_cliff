import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.helpers import load_config, set_seed, ensure_dir
from src.evaluation.experiment import ExperimentRunner
from src.evaluation.visualization import (
    plot_training_curves, plot_model_comparison, plot_scatter_predictions,
    plot_error_distribution, plot_ablation_results, plot_cliff_pairs,
    plot_statistical_comparison,
)


def run_experiment(args):
    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    runner = ExperimentRunner(config)
    targets = args.targets.split(",") if args.targets else config["data"]["targets"]
    models = args.models.split(",") if args.models else None
    fig_dir = os.path.join(config.get("evaluation", {}).get("save_dir", "results"), "figures")
    ensure_dir(fig_dir)
    for target_id in targets:
        print(f"\n{'='*60}")
        print(f"Running experiments for target: {target_id}")
        print(f"{'='*60}")
        results = runner.run_single_target(target_id, model_names=models)
        for model_name, result in results.items():
            if "history" in result:
                plot_training_curves(
                    result["history"],
                    save_path=os.path.join(fig_dir, f"{target_id}_{model_name}_training.png"),
                    model_name=model_name,
                )
            if "predictions" in result:
                preds = result["predictions"]
                cliff_labels = preds.get("cliff_labels")
                plot_scatter_predictions(
                    preds["targets"], preds["predictions"], cliff_labels,
                    save_path=os.path.join(fig_dir, f"{target_id}_{model_name}_scatter.png"),
                    model_name=model_name,
                )
                plot_error_distribution(
                    preds["targets"], preds["predictions"], cliff_labels,
                    save_path=os.path.join(fig_dir, f"{target_id}_{model_name}_error.png"),
                    model_name=model_name,
                )
        summary = runner.get_results_summary(target_id)
        plot_model_comparison(
            summary,
            save_path=os.path.join(fig_dir, f"{target_id}_model_comparison.png"),
        )
        comparison = runner.statistical_comparison(target_id)
        if comparison:
            plot_statistical_comparison(
                comparison,
                save_path=os.path.join(fig_dir, f"{target_id}_statistical.png"),
            )
    runner.save_results()
    print("\nAll experiments completed!")


def run_ablation(args):
    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    runner = ExperimentRunner(config)
    targets = args.targets.split(",") if args.targets else [config["data"]["targets"][0]]
    fig_dir = os.path.join(config.get("evaluation", {}).get("save_dir", "results"), "figures")
    ensure_dir(fig_dir)
    for target_id in targets:
        print(f"\nRunning ablation for target: {target_id}")
        ablation_results = runner.run_ablation(target_id)
        plot_ablation_results(
            ablation_results,
            save_path=os.path.join(fig_dir, f"{target_id}_ablation.png"),
        )
        ablation_summary = []
        for name, result in ablation_results.items():
            row = {"ablation": name}
            row.update(result["metrics"])
            ablation_summary.append(row)
        import pandas as pd
        ablation_df = pd.DataFrame(ablation_summary)
        ablation_df.to_csv(
            os.path.join(config.get("evaluation", {}).get("save_dir", "results"), f"{target_id}_ablation_results.csv"),
            index=False,
        )
    print("Ablation experiments completed!")


def run_data_pipeline(args):
    config = load_config(args.config)
    from src.data.pipeline import DataPipeline
    pipeline = DataPipeline(config)
    targets = args.targets.split(",") if args.targets else config["data"]["targets"]
    for target_id in targets:
        print(f"\nProcessing target: {target_id}")
        split_data, cliff_labels, cliff_pairs_df = pipeline.run(target_id)
        print(f"  Molecules: {len(split_data['train']['smiles']) + len(split_data['val']['smiles']) + len(split_data['test']['smiles'])}")
        print(f"  Cliff molecules: {int(sum(cliff_labels))}")
        print(f"  Cliff pairs: {len(cliff_pairs_df) if cliff_pairs_df is not None else 0}")
    print("Data pipeline completed!")


def main():
    parser = argparse.ArgumentParser(description="分子活性断崖预测系统")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    exp_parser = subparsers.add_parser("experiment", help="Run experiments")
    exp_parser.add_argument("--config", type=str, default=None, help="Config file path")
    exp_parser.add_argument("--targets", type=str, default=None, help="Comma-separated target IDs")
    exp_parser.add_argument("--models", type=str, default=None, help="Comma-separated model names")
    abl_parser = subparsers.add_parser("ablation", help="Run ablation experiments")
    abl_parser.add_argument("--config", type=str, default=None, help="Config file path")
    abl_parser.add_argument("--targets", type=str, default=None, help="Comma-separated target IDs")
    data_parser = subparsers.add_parser("data", help="Run data pipeline only")
    data_parser.add_argument("--config", type=str, default=None, help="Config file path")
    data_parser.add_argument("--targets", type=str, default=None, help="Comma-separated target IDs")
    args = parser.parse_args()
    if args.command == "experiment":
        run_experiment(args)
    elif args.command == "ablation":
        run_ablation(args)
    elif args.command == "data":
        run_data_pipeline(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
