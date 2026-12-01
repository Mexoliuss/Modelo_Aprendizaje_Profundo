import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from PIL import Image
from collections import Counter
import hashlib
import math


# ============================================================
# 1. CONFIGURACION
# ============================================================

# Carpeta donde se encuentran las imagenes
IMAGE_DIR = Path(r"./DDBB local/imagenes_224")

# Archivo de referencias
REFERENCES_CSV = Path(r"./DDBB local/Referencias.csv")

# Carpeta donde se guardaran los resultados
OUTPUT_DIR = Path("aed_resultados")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Cantidad maxima de imagenes para la muestra visual
MAX_SAMPLE_IMAGES = 20

sns.set_theme(style="whitegrid")


# ============================================================
# 2. CARGA Y LIMPIEZA DE DATOS
# ============================================================

def cargar_referencias(path):

    try:
        data = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    except UnicodeDecodeError:
        data = pd.read_csv(path, sep=";", encoding="cp1252")

    # Eliminar columnas completamente vacias
    data = data.dropna(axis=1, how="all")

    # Limpiar nombres de columnas
    data.columns = data.columns.str.strip()

    # Limpiar nombres de imagenes
    data["Imagen"] = (
        data["Imagen"]
        .astype(str)
        .str.strip()
        .str.strip('"')
    )

    # Convertir atributos numericos
    for col in data.columns:
        if col not in ["Imagen", "Nombre"]:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    return data


df = cargar_referencias(REFERENCES_CSV)

print("=" * 60)
print("INFORMACION GENERAL DEL DATASET")
print("=" * 60)

print(f"Cantidad de registros: {len(df)}")
print(f"Cantidad de columnas: {len(df.columns)}")
print(f"Cantidad de identidades: {df['Identidad'].nunique()}")
print("\nColumnas:")
print(df.columns.tolist())

print("\nPrimeros registros:")
print(df.head())

print("\nValores faltantes:")
print(df.isnull().sum())


# ============================================================
# 3. IDENTIFICACION DE CARACTERISTICAS
# ============================================================

# Columnas que no representan atributos faciales
columnas_no_features = [
    "Identidad",
    "Imagen",
    "Nombre"
]

# Caracteristicas binarias codificadas como 1 y -1
feature_cols = []

for col in df.columns:

    if col in columnas_no_features:
        continue

    valores = set(df[col].dropna().unique())

    if valores.issubset({-1, 1}) and len(valores) > 0:
        feature_cols.append(col)

print("\nCaracteristicas detectadas:")
print(feature_cols)


# ============================================================
# 4. DISTRIBUCION DE SEXOS
# ============================================================

print("\n" + "=" * 60)
print("DISTRIBUCION DE SEXOS")
print("=" * 60)

sex_counts = df["hombre"].value_counts().reindex([1, -1], fill_value=0)

sex_labels = ["Hombres", "Mujeres"]

sex_values = [
    sex_counts.loc[1],
    sex_counts.loc[-1]
]

sex_percentages = (
    np.array(sex_values) / sum(sex_values) * 100
)

print(f"Hombres: {sex_values[0]} ({sex_percentages[0]:.2f}%)")
print(f"Mujeres: {sex_values[1]} ({sex_percentages[1]:.2f}%)")

plt.figure(figsize=(8, 6))

bars = plt.bar(
    sex_labels,
    sex_values
)

plt.title("Distribucion de sexos")
plt.ylabel("Cantidad de imagenes")
plt.xlabel("Sexo")

for bar, percentage in zip(bars, sex_percentages):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(bar.get_height())}\n({percentage:.1f}%)",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_distribucion_sexos.png", dpi=300)
plt.show()


# ============================================================
# 5. MATRIZ DE CORRELACION DE CARACTERISTICAS
# ============================================================

correlation = df[feature_cols].corr(method="pearson")

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5
)

plt.title("Matriz de correlacion de caracteristicas faciales")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_matriz_correlacion.png",
    dpi=300
)

plt.show()

print("\nMatriz de correlacion:")
print(correlation.round(3))


# ============================================================
# 6. BALANCE DE CLASES (IDENTIDADES)
# ============================================================

print("\n" + "=" * 60)
print("BALANCE DE CLASES")
print("=" * 60)

class_counts = df["Identidad"].value_counts().sort_index()

print(class_counts)

plt.figure(figsize=(12, 6))

bars = plt.bar(
    class_counts.index.astype(str),
    class_counts.values
)

plt.title("Balance de clases por identidad")
plt.xlabel("Identidad")
plt.ylabel("Cantidad de imagenes")
plt.xticks(rotation=45)

for bar in bars:

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        int(bar.get_height()),
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_balance_clases.png",
    dpi=300
)

plt.show()


# ============================================================
# 7. DISTRIBUCION DE CARACTERISTICAS FACIALES
# ============================================================

feature_distribution = {}

for col in feature_cols:

    present = (df[col] == 1).sum()
    absent = (df[col] == -1).sum()

    feature_distribution[col] = {
        "Presente": present,
        "Ausente": absent
    }

feature_df = pd.DataFrame(
    feature_distribution
).T

print("\nDistribucion de caracteristicas:")
print(feature_df)

ax = feature_df.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Distribucion de caracteristicas faciales")
ax.set_xlabel("Caracteristica")
ax.set_ylabel("Cantidad de imagenes")
ax.legend(title="Estado")

plt.xticks(rotation=35, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_distribucion_caracteristicas.png",
    dpi=300
)

plt.show()


# ============================================================
# 8. DISTRIBUCION DE SEXOS POR IDENTIDAD
# ============================================================

sex_by_identity = pd.crosstab(
    df["Identidad"],
    df["hombre"]
)

sex_by_identity = sex_by_identity.reindex(
    columns=[1, -1],
    fill_value=0
)

sex_by_identity.columns = ["Hombres", "Mujeres"]

print("\nDistribucion de sexos por identidad:")
print(sex_by_identity)

ax = sex_by_identity.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

ax.set_title("Distribucion de sexos por identidad")
ax.set_xlabel("Identidad")
ax.set_ylabel("Cantidad de imagenes")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_sexos_por_identidad.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. ANALISIS DE DIMENSIONES DE LAS IMAGENES
# ============================================================

image_info = []
missing_images = []
image_hashes = {}

for _, row in df.iterrows():

    image_path = IMAGE_DIR / row["Imagen"]

    if not image_path.exists():

        missing_images.append(row["Imagen"])
        continue

    try:

        with Image.open(image_path) as img:

            width, height = img.size

            image_info.append({
                "Imagen": row["Imagen"],
                "Identidad": row["Identidad"],
                "Ancho": width,
                "Alto": height,
                "Relacion": width / height,
                "Modo": img.mode
            })

            # Calcular hash para detectar imagenes duplicadas
            img_hash = hashlib.md5(
                image_path.read_bytes()
            ).hexdigest()

            image_hashes.setdefault(img_hash, []).append(
                row["Imagen"]
            )

    except Exception as e:

        print(f"Error leyendo {row['Imagen']}: {e}")


image_df = pd.DataFrame(image_info)

print("\n" + "=" * 60)
print("DIMENSIONES DE LAS IMAGENES")
print("=" * 60)

if not image_df.empty:

    print(image_df[["Ancho", "Alto", "Relacion"]].describe())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(
        image_df["Ancho"],
        bins=15,
        kde=True,
        ax=axes[0]
    )

    axes[0].set_title("Distribucion del ancho")
    axes[0].set_xlabel("Ancho (pixeles)")

    sns.histplot(
        image_df["Alto"],
        bins=15,
        kde=True,
        ax=axes[1]
    )

    axes[1].set_title("Distribucion del alto")
    axes[1].set_xlabel("Alto (pixeles)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "06_dimensiones_imagenes.png",
        dpi=300
    )

    plt.show()

    image_df.to_csv(
        OUTPUT_DIR / "dimensiones_imagenes.csv",
        index=False
    )


# ============================================================
# 10. CONTROL DE INTEGRIDAD
# ============================================================

print("\n" + "=" * 60)
print("CONTROL DE INTEGRIDAD")
print("=" * 60)

print(f"Registros totales: {len(df)}")
print(f"Imagenes encontradas: {len(image_df)}")
print(f"Imagenes faltantes: {len(missing_images)}")

if missing_images:

    print("\nImagenes faltantes:")

    for img in missing_images:
        print(img)

duplicates = [
    files
    for files in image_hashes.values()
    if len(files) > 1
]

print(f"\nGrupos de imagenes duplicadas: {len(duplicates)}")

for group in duplicates:
    print(group)

# Registros con atributos faltantes
print("\nRegistros con atributos faltantes:")

print(
    df[feature_cols]
    .isnull()
    .sum()
)


# ============================================================
# 11. MUESTRA VISUAL DE IMAGENES
# ============================================================

valid_images = []

for _, row in df.iterrows():

    image_path = IMAGE_DIR / row["Imagen"]

    if image_path.exists():
        valid_images.append((row["Imagen"], image_path))


sample_size = min(
    MAX_SAMPLE_IMAGES,
    len(valid_images)
)

if sample_size > 0:

    # Seleccion equidistante para evitar mostrar solo
    # las primeras identidades
    indices = np.linspace(
        0,
        len(valid_images) - 1,
        sample_size,
        dtype=int
    )

    sample = [valid_images[i] for i in indices]

    cols = 5
    rows = math.ceil(sample_size / cols)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(15, rows * 3)
    )

    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for ax, (filename, path) in zip(axes, sample):

        with Image.open(path) as img:

            ax.imshow(img.convert("RGB"))
            ax.set_title(filename, fontsize=9)
            ax.axis("off")

    plt.suptitle("Muestra de imagenes del dataset")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "07_muestra_imagenes.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 12. EXPORTACION DE RESULTADOS
# ============================================================

df.to_csv(
    OUTPUT_DIR / "referencias_limpias.csv",
    index=False
)

feature_df.to_csv(
    OUTPUT_DIR / "distribucion_caracteristicas.csv"
)

correlation.to_csv(
    OUTPUT_DIR / "matriz_correlacion.csv"
)

class_counts.to_csv(
    OUTPUT_DIR / "balance_clases.csv"
)

sex_by_identity.to_csv(
    OUTPUT_DIR / "sexos_por_identidad.csv"
)

print("\n" + "=" * 60)
print("AED FINALIZADO")
print("=" * 60)

print(f"Resultados guardados en: {OUTPUT_DIR.resolve()}")
