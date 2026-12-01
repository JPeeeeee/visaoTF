"""
Análise complementar para o Relatório de Visão Computacional (UFPR):
1. Inspeção visual dos erros no conjunto de teste (ex.: Civic -> Polo)
2. Avaliação com limiar de confiança (rejeição < 50%, conforme artigo base)
3. Comparação quantitativa e gráfica: Sem Fine-Tuning vs. Com Fine-Tuning
"""

import argparse
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from train_resnet50 import CLASSES, SEED, build_dataframe, create_tf_dataset, split_dataset


def evaluate_saved_model(model_path: Path, test_ds: tf.data.Dataset) -> np.ndarray:
    model = tf.keras.models.load_model(model_path)
    y_prob = model.predict(test_ds, verbose=0)
    return y_prob


def analyze_errors_and_threshold(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    output_dir: Path,
):
    y_true = test_df["label"].values
    y_pred = np.argmax(y_prob, axis=1)
    confidences = np.max(y_prob, axis=1)
    correct_mask = y_pred == y_true

    overall_acc = accuracy_score(y_true, y_pred)
    mean_conf_correct = confidences[correct_mask].mean()
    mean_conf_wrong = confidences[~correct_mask].mean()

    lines = []
    lines.append("ANÁLISE DE CONFIANÇA E REJEIÇÃO (MODELO COM FINE-TUNING)")
    lines.append("=" * 65)
    lines.append(f"Total no teste: {len(y_true)} | Acertos: {correct_mask.sum()} | Erros: {(~correct_mask).sum()}")
    lines.append(f"Acurácia padrão (sem rejeição): {overall_acc * 100:.2f}%")
    lines.append(f"Confiança média nos acertos:    {mean_conf_correct * 100:.2f}%")
    lines.append(f"Confiança média nos erros:      {mean_conf_wrong * 100:.2f}%")
    lines.append("")
    lines.append(f"{'Limiar':<10} {'Aceitas':<12} {'Rejeitadas':<12} {'Erros Barrados':<16} {'Acurácia (Aceitas)':<20}")
    lines.append("-" * 72)

    for thresh in [0.50, 0.60, 0.70, 0.80]:
        accept_mask = confidences >= thresh
        rejected_total = (~accept_mask).sum()
        rejected_errors = ((~accept_mask) & (~correct_mask)).sum()
        rejected_correct = ((~accept_mask) & correct_mask).sum()
        acc_accepted = accuracy_score(y_true[accept_mask], y_pred[accept_mask]) if accept_mask.any() else 0.0
        lines.append(
            f"{thresh:>6.0%}    "
            f"{accept_mask.sum():>4d} ({accept_mask.mean()*100:>5.1f}%)  "
            f"{rejected_total:>4d} (certas:{rejected_correct:>2d}) "
            f"{rejected_errors:>4d} / {(~correct_mask).sum():<3d}        "
            f"{acc_accepted * 100:>6.2f}%"
        )

    # Resumo dos pares de confusão
    lines.append("\nPARES DE ERRO MAIS FREQUENTES:")
    error_df = test_df.copy()
    error_df["pred_idx"] = y_pred
    error_df["true_name"] = [CLASSES[i] for i in y_true]
    error_df["pred_name"] = [CLASSES[i] for i in y_pred]
    error_df["confidence"] = confidences
    errors_only = error_df[~correct_mask].copy()

    pair_counts = (
        errors_only.groupby(["true_name", "pred_name"])
        .agg(qtd=("filepath", "count"), conf_media=("confidence", "mean"))
        .sort_values("qtd", ascending=False)
    )
    for (t_name, p_name), row in pair_counts.iterrows():
        lines.append(f"  - {t_name} -> {p_name}: {int(row['qtd'])} casos (confiança média: {row['conf_media']*100:.1f}%)")

    summary_text = "\n".join(lines)
    print(summary_text)

    out_txt = output_dir / "analise_erros_limiar.txt"
    out_txt.write_text(summary_text + "\n", encoding="utf-8")
    print(f"\n[Salvo] {out_txt}")

    # Seleção de 8 exemplos representativos de erro para figura qualitativa
    # 4 Civic -> Polo (incluindo alta e baixa confiança), 2 Polo -> Q3, 2 Civic -> Q3
    civic_polo = errors_only[(errors_only["true_name"] == "Civic") & (errors_only["pred_name"] == "Polo")].sort_values(
        "confidence", ascending=False
    )
    polo_q3 = errors_only[(errors_only["true_name"] == "Polo") & (errors_only["pred_name"] == "Q3")].sort_values(
        "confidence", ascending=False
    )
    civic_q3 = errors_only[(errors_only["true_name"] == "Civic") & (errors_only["pred_name"] == "Q3")].sort_values(
        "confidence", ascending=False
    )

    selected_rows = []
    if len(civic_polo) >= 4:
        # 2 de maior confiança e 2 de menor confiança
        selected_rows.extend([civic_polo.iloc[0], civic_polo.iloc[1], civic_polo.iloc[-2], civic_polo.iloc[-1]])
    else:
        selected_rows.extend([row for _, row in civic_polo.iterrows()])

    for subset in [polo_q3, civic_q3]:
        if len(subset) >= 2:
            selected_rows.extend([subset.iloc[0], subset.iloc[-1]])
        else:
            selected_rows.extend([row for _, row in subset.iterrows()])

    selected_rows = selected_rows[:8]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    axes = axes.flatten()

    for idx, row in enumerate(selected_rows):
        ax = axes[idx]
        img = mpimg.imread(row["filepath"])
        ax.imshow(img)
        ax.axis("off")
        conf_pct = row["confidence"] * 100
        status_50 = " [Rejeitado <50%]" if row["confidence"] < 0.50 else ""
        ax.set_title(
            f"Real: {row['true_name']} → Prev: {row['pred_name']}\n"
            f"Confiança: {conf_pct:.1f}%{status_50}\n"
            f"({row['year']}, {row['color']})",
            fontsize=9.5,
            fontweight="bold" if row["confidence"] >= 0.50 else "normal",
            color="#b22222" if row["confidence"] >= 0.50 else "#b36b00",
        )

    for idx in range(len(selected_rows), 8):
        axes[idx].axis("off")

    fig.suptitle(
        "Exemplos Reais de Erros de Classificação no Conjunto de Teste (ResNet50)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out_fig = output_dir / "exemplos_erros.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Gráfico salvo] {out_fig}")


def compare_ablation(
    test_df: pd.DataFrame,
    y_prob_ft: np.ndarray,
    y_prob_no_ft: np.ndarray,
    output_dir: Path,
):
    y_true = test_df["label"].values
    y_pred_ft = np.argmax(y_prob_ft, axis=1)
    y_pred_no_ft = np.argmax(y_prob_no_ft, axis=1)

    acc_no_ft = accuracy_score(y_true, y_pred_no_ft)
    acc_ft = accuracy_score(y_true, y_pred_ft)

    p_no, r_no, f1_no, _ = precision_recall_fscore_support(y_true, y_pred_no_ft, labels=range(len(CLASSES)))
    p_ft, r_ft, f1_ft, _ = precision_recall_fscore_support(y_true, y_pred_ft, labels=range(len(CLASSES)))

    cm_no = confusion_matrix(y_true, y_pred_no_ft)
    cm_ft = confusion_matrix(y_true, y_pred_ft)

    lines = []
    lines.append("ESTUDO DE ABLAÇÃO: SEM FINE-TUNING vs. COM FINE-TUNING (6 ÉPOCAS)")
    lines.append("=" * 70)
    lines.append(f"Acurácia Geral Sem Fine-Tuning (6 épocas só topo):       {acc_no_ft * 100:.2f}%")
    lines.append(f"Acurácia Geral Com Fine-Tuning (3 topo + 3 fine-tuning): {acc_ft * 100:.2f}%")
    lines.append(f"Ganho absoluto de acurácia:                              +{(acc_ft - acc_no_ft) * 100:.2f} p.p.")
    lines.append(f"Total de erros no teste (800 imgs): {int((y_pred_no_ft != y_true).sum())} -> {int((y_pred_ft != y_true).sum())}")
    lines.append(f"Erros Civic -> Polo:                {cm_no[0, 1]} -> {cm_ft[0, 1]}")
    lines.append("\nF1-Score por classe:")
    for i, cls in enumerate(CLASSES):
        lines.append(f"  - {cls:<10}: Sem FT = {f1_no[i]:.4f} | Com FT = {f1_ft[i]:.4f} (dif: {f1_ft[i]-f1_no[i]:+.4f})")

    lines.append("\nRelatório completo SEM Fine-Tuning:")
    lines.append(classification_report(y_true, y_pred_no_ft, target_names=CLASSES, digits=4))

    summary_text = "\n".join(lines)
    print(summary_text)
    out_txt = output_dir / "comparacao_ablacao.txt"
    out_txt.write_text(summary_text + "\n", encoding="utf-8")

    # Figura comparativa: (Esquerda) Matriz de Confusão Sem Fine-Tuning | (Direita) F1-score por classe (Sem vs Com FT)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    sns.heatmap(
        cm_no,
        annot=True,
        fmt="d",
        cmap="Oranges",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=axes[0],
    )
    axes[0].set_title(
        f"Matriz de Confusão — Sem Fine-Tuning\n(Acurácia: {acc_no_ft*100:.2f}% | 6 épocas só topo)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Modelo Previsto")
    axes[0].set_ylabel("Modelo Real")

    x = np.arange(len(CLASSES))
    width = 0.36
    bars1 = axes[1].bar(x - width / 2, f1_no * 100, width, label=f"Sem Fine-Tuning ({acc_no_ft*100:.2f}%)", color="#e68a2e")
    bars2 = axes[1].bar(x + width / 2, f1_ft * 100, width, label=f"Com Fine-Tuning ({acc_ft*100:.2f}%)", color="#2b6cb0")

    axes[1].set_title("Comparação de F1-Score por Classe no Teste", fontsize=11.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CLASSES)
    axes[1].set_ylabel("F1-Score (%)")
    axes[1].set_ylim(70, 103)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower right")

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    plt.tight_layout()
    out_fig = output_dir / "comparacao_finetuning.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Gráfico salvo] {out_fig}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset/DVM-CAR"))
    parser.add_argument("--output-dir", type=Path, default=Path("resultados"))
    parser.add_argument("--model-ft", type=Path, default=Path("resultados/resnet50_carros.keras"))
    parser.add_argument("--model-no-ft", type=Path, default=Path("resultados/sem_finetuning/resnet50_carros.keras"))
    parser.add_argument("--max-per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--only-errors", action="store_true")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    df = build_dataframe(args.dataset_dir, max_per_class=args.max_per_class)
    _, _, test_df = split_dataset(df)
    test_ds = create_tf_dataset(test_df, len(CLASSES), batch_size=args.batch_size, training=False)

    y_prob_ft = evaluate_saved_model(args.model_ft, test_ds)
    analyze_errors_and_threshold(test_df, y_prob_ft, args.output_dir)

    if not args.only_errors and args.model_no_ft.exists():
        y_prob_no_ft = evaluate_saved_model(args.model_no_ft, test_ds)
        compare_ablation(test_df, y_prob_ft, y_prob_no_ft, args.output_dir)


if __name__ == "__main__":
    main()
