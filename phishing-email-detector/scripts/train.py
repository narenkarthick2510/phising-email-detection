"""
Training Script
Run this to generate sample data and train the phishing detection model.
Usage: python scripts/train.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from pathlib import Path
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from data.generate_sample_data import generate_dataset
from backend.ml.trainer import PhishingModelTrainer
from backend.database.models import get_db

console = Console()


def main():
    console.rule("[bold cyan]Phishing Email Detection System - Training[/bold cyan]")

    # Step 1: Generate sample dataset if needed
    dataset_path = "data/sample/emails_dataset.csv"
    if not Path(dataset_path).exists():
        console.print("[yellow]Generating sample dataset...[/yellow]")
        generate_dataset(dataset_path, n_each=300)
        console.print(f"[green]✓ Dataset generated: {dataset_path}[/green]")
    else:
        console.print(f"[green]✓ Using existing dataset: {dataset_path}[/green]")

    # Step 2: Initialize trainer
    trainer = PhishingModelTrainer()

    # Step 3: Load dataset
    console.print("\n[cyan]Loading and preprocessing dataset...[/cyan]")
    df = trainer.load_dataset(dataset_path)
    console.print(f"[green]✓ Loaded {len(df)} emails[/green]")

    # Step 4: Prepare features
    console.print("[cyan]Extracting features...[/cyan]")
    X, y = trainer.prepare_features(df)
    console.print(f"[green]✓ Feature matrix: {X.shape}[/green]")
    console.print(f"  Phishing: {(y==1).sum()} | Safe: {(y==0).sum()}")

    # Step 5: Train all models
    console.print("\n[cyan]Training models...[/cyan]")
    results = trainer.train_all_models(X, y)

    # Step 6: Display results table
    table = Table(title="Model Comparison", show_header=True, header_style="bold magenta")
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Accuracy", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1 Score", justify="right")
    table.add_column("ROC-AUC", justify="right")

    for name, data in results.items():
        if "metrics" not in data:
            continue
        m = data["metrics"]
        is_best = name == trainer.best_model_name
        style = "[bold green]" if is_best else ""
        table.add_row(
            f"{style}{'★ ' if is_best else ''}{name}[/bold green]" if is_best else name,
            f"{m['accuracy']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['roc_auc']:.4f}",
        )

    console.print(table)

    # Step 7: Save best model
    save_path = trainer.save_model()
    console.print(f"\n[green]✓ Best model saved: {save_path}[/green]")
    console.print(f"[green]✓ Best model: {trainer.best_model_name} (F1={trainer.best_score:.4f})[/green]")

    # Step 8: Log to database
    db = get_db()
    for name, data in results.items():
        if "metrics" in data:
            m = data["metrics"]
            db.log_training_run({
                "model_name": name,
                "accuracy": m.get("accuracy"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "roc_auc": m.get("roc_auc"),
                "dataset_size": len(df),
                "version": "v1",
            })

    console.rule("[bold green]Training Complete![/bold green]")
    console.print("\nNext steps:")
    console.print("  1. Start backend: [cyan]uvicorn backend.api.main:app --reload[/cyan]")
    console.print("  2. Start frontend: [cyan]cd frontend && npm run dev[/cyan]")
    console.print("  3. API docs: [cyan]http://localhost:8000/docs[/cyan]")
    console.print("  4. Dashboard: [cyan]http://localhost:5173[/cyan]")


if __name__ == "__main__":
    main()
