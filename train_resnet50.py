"""
Trabalho de Visão Computacional - UFPR
Classificação de Modelos de Carros utilizando Transfer Learning com ResNet50
Baseado no artigo: "Um sistema para reconhecimento de carros utilizando Deep Learning"
Dataset: DVM-CAR (Honda Civic, Volkswagen Polo, Audi Q3, Jeep Renegade)
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

# Configurações globais reproduzíveis (conforme metodologia do artigo)
SEED = 42
IMG_SIZE = (224, 224)
CLASSES = ["Civic", "Polo", "Q3", "Renegade"]
MODEL_PATHS = {
    "Civic": "Honda/Civic",
    "Polo": "Volkswagen/Polo",
    "Q3": "Audi/Q3",
    "Renegade": "Jeep/Renegade",
}


def build_dataframe(dataset_dir: Path, max_per_class: int | None = None) -> pd.DataFrame:
    """
    Percorre as pastas estruturadas por Marca/Modelo/Ano/Cor do DVM-CAR
    e constrói um DataFrame associando o caminho de cada imagem à sua classe.
    """
    records = []
    for label_idx, class_name in enumerate(CLASSES):
        rel_folder = MODEL_PATHS[class_name]
        folder_path = dataset_dir / rel_folder
        if not folder_path.exists():
            raise FileNotFoundError(
                f"Pasta não encontrada: {folder_path}. Execute 'python3 download_dataset.py' primeiro."
            )

        images = sorted(folder_path.rglob("*.jpg"))
        if max_per_class is not None and len(images) > max_per_class:
            rng = np.random.default_rng(SEED)
            indices = rng.choice(len(images), size=max_per_class, replace=False)
            images = [images[i] for i in sorted(indices)]

        for img_path in images:
            # Estrutura DVM-CAR: Marca/Modelo/Ano/Cor/arquivo.jpg
            parts = img_path.relative_to(folder_path).parts
            year = parts[0] if len(parts) >= 2 else "Unknown"
            color = parts[1] if len(parts) >= 3 else "Unknown"
            records.append(
                {
                    "filepath": str(img_path),
                    "model": class_name,
                    "label": label_idx,
                    "year": year,
                    "color": color,
                }
            )

    df = pd.DataFrame(records)
    return df


def split_dataset(df: pd.DataFrame):
    """
    Divide o dataset em 60% treino, 20% validação e 20% teste (estratificado por classe),
    seguindo a proporção definida na Seção 3.2 do artigo.
    """
    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        stratify=df["label"],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=SEED,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def create_tf_dataset(
    df: pd.DataFrame,
    num_classes: int,
    batch_size: int = 32,
    training: bool = False,
) -> tf.data.Dataset:
    """
    Cria o pipeline de carregamento, redimensionamento para 224x224 pixels,
    Data Augmentation (no treino) e normalização com preprocess_input da ResNet50.
    """
    filepaths = df["filepath"].values
    labels = tf.keras.utils.to_categorical(df["label"].values, num_classes=num_classes)

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(df), seed=SEED, reshuffle_each_iteration=True)

    # Camada de Data Augmentation (rotação, zoom, espelhamento horizontal e ajuste de brilho)
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomBrightness(factor=0.10),
        ],
        name="data_augmentation",
    )

    def load_and_preprocess(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img_bytes, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        if training:
            img = data_augmentation(img, training=True)
        img = preprocess_input(img)
        return img, label

    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_resnet50_classifier(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    """
    Constrói o modelo único baseado na arquitetura ResNet50 com Transfer Learning (ImageNet).
    As últimas camadas são substituídas por GlobalAveragePooling2D, camada Dense com ReLU e saída Softmax.
    """
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base_model.trainable = False  # Congela a base inicialmente para treinar o topo

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(256, activation="relu", name="dense_relu")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ResNet50_Car_Classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_top_layers_for_finetuning(
    model: tf.keras.Model, base_model: tf.keras.Model, num_unfreeze: int = 40
):
    """
    Descongela as últimas 40 camadas da ResNet50 (mantendo BatchNormalization congeladas)
    com taxa de aprendizado reduzida para Fine-Tuning, conforme descrito na Seção 3.2 do artigo.
    """
    base_model.trainable = True
    for layer in base_model.layers[:-num_unfreeze]:
        layer.trainable = False
    for layer in base_model.layers[-num_unfreeze:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def plot_training_history(history_dict: dict, output_path: Path):
    """Gera e salva os gráficos de Loss e Acurácia de treino e validação ao longo das épocas."""
    epochs = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Curva de Loss
    axes[0].plot(epochs, history_dict["loss"], label="Treino", linewidth=2)
    axes[0].plot(epochs, history_dict["val_loss"], label="Validação", linewidth=2)
    axes[0].set_title("Perda (Loss) durante o Treinamento", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Perda (Categorical Crossentropy)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Curva de Acurácia
    axes[1].plot(epochs, history_dict["accuracy"], label="Acurácia (Treino)", linewidth=2)
    axes[1].plot(epochs, history_dict["val_accuracy"], label="Acurácia (Validação)", linewidth=2)
    axes[1].set_title("Acurácia durante o Treinamento", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Gráfico salvo] Curvas de Loss e Acurácia: {output_path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path):
    """Gera e salva a Matriz de Confusão no conjunto de teste."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_title("Matriz de Confusão - Classificação de Modelos (ResNet50)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Modelo Previsto (Predicted label)")
    ax.set_ylabel("Modelo Real (True label)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Gráfico salvo] Matriz de Confusão: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Treinamento e avaliação da ResNet50 no dataset DVM-CAR (UFPR - Visão Computacional)"
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset/DVM-CAR"),
        help="Diretório raiz onde os dados do DVM-CAR foram baixados.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("resultados"),
        help="Diretório para salvar o modelo (.keras/.h5) e os gráficos.",
    )
    parser.add_argument(
        "--epochs-head",
        type=int,
        default=5,
        help="Número de épocas de treinamento inicial (topo da rede).",
    )
    parser.add_argument(
        "--epochs-finetune",
        type=int,
        default=5,
        help="Número de épocas de Fine-Tuning (últimas 40 camadas descongeladas).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Tamanho do lote (batch size).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Limite opcional de imagens por classe (None = usa todas as 21.964 imagens).",
    )
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("1. CARREGAMENTO DO DATASET DVM-CAR E CRIAÇÃO DO DATAFRAME")
    print("=" * 70)
    df = build_dataframe(args.dataset_dir, max_per_class=args.max_per_class)
    print(f"Total de imagens mapeadas: {len(df)}")
    for cls_name in CLASSES:
        count = (df["model"] == cls_name).sum()
        print(f"  - {cls_name}: {count} imagens")

    train_df, val_df, test_df = split_dataset(df)
    print(
        f"\nDivisão do dataset (60/20/20):\n"
        f"  - Treino (60%):    {len(train_df)} imagens\n"
        f"  - Validação (20%): {len(val_df)} imagens\n"
        f"  - Teste (20%):     {len(test_df)} imagens"
    )

    train_ds = create_tf_dataset(train_df, len(CLASSES), batch_size=args.batch_size, training=True)
    val_ds = create_tf_dataset(val_df, len(CLASSES), batch_size=args.batch_size, training=False)
    test_ds = create_tf_dataset(test_df, len(CLASSES), batch_size=args.batch_size, training=False)

    print("\n" + "=" * 70)
    print("2. CONSTRUÇÃO DO MODELO RESNET50 (TRANSFER LEARNING - IMAGENET)")
    print("=" * 70)
    model, base_model = build_resnet50_classifier(num_classes=len(CLASSES))
    model.summary()

    combined_history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}

    if args.epochs_head > 0:
        print(f"\n[Fase 1] Treinando camadas densas do topo por {args.epochs_head} épocas...")
        h1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs_head,
        )
        for k in combined_history:
            combined_history[k].extend(h1.history[k])

    if args.epochs_finetune > 0:
        print(
            f"\n[Fase 2] Fine-Tuning: descongelando as últimas 40 camadas da ResNet50 por {args.epochs_finetune} épocas..."
        )
        unfreeze_top_layers_for_finetuning(model, base_model, num_unfreeze=40)
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs_finetune,
        )
        for k in combined_history:
            combined_history[k].extend(h2.history[k])

    print("\n" + "=" * 70)
    print("3. AVALIAÇÃO NO CONJUNTO DE TESTE E GERAÇÃO DE GRÁFICOS")
    print("=" * 70)
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"\n-> Resultado Final no Conjunto de Teste (20%):")
    print(f"   Loss de Teste:     {test_loss:.4f}")
    print(f"   Acurácia de Teste: {test_acc * 100:.2f}%")

    # Predições no conjunto de teste para Matriz de Confusão e Relatório
    y_prob = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_df["label"].values

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    print("\nRelatório de Classificação por Modelo:\n")
    print(report)

    report_path = args.output_dir / "relatorio_classificacao.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("TRABALHO DE VISÃO COMPUTACIONAL - UFPR\n")
        f.write("Classificador de Carros com ResNet50 (Dataset DVM-CAR)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total de imagens utilizadas: {len(df)}\n")
        f.write(f"Treino: {len(train_df)} | Validação: {len(val_df)} | Teste: {len(test_df)}\n")
        f.write(f"Loss no Teste: {test_loss:.4f}\n")
        f.write(f"Acurácia no Teste: {test_acc * 100:.2f}%\n\n")
        f.write(report)

    plot_training_history(combined_history, args.output_dir / "loss_acuracia.png")
    plot_confusion_matrix(y_true, y_pred, args.output_dir / "matriz_confusao.png")

    model_path = args.output_dir / "resnet50_carros.keras"
    model.save(model_path)
    print(f"[Modelo salvo] {model_path}")


if __name__ == "__main__":
    main()
