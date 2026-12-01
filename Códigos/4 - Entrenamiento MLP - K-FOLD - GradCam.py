import copy
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, Subset
from torchvision import models, transforms

# ============================================================
# 1. CONFIGURACION
# ============================================================

MODELO_CELEBA = "./CelebA/Modelos_entrenados/resnet50_mlp_DROP_layer2.pth"
RUTA_CSV = "./DDBB local/identidades.csv"
CARPETA_IMAGENES = "./DDBB local/imagenes_224"

RUTA_SALIDA = "./Resultados/modelo_13_identidades.pth"
CARPETA_RESULTADOS = "./Resultados/resultados_kfold_gradcam_DROP"

P_DROPOUT = 0.3
NUM_IDENTIDADES = 13
BATCH_SIZE = 32
EPOCHS = 30                 # Maximo de epocas en cada fold
LEARNING_RATE = 1e-3
K_FOLDS = 5                 # 5 particiones estratificadas
TEST_SIZE = 0.20            # Test externo: aprox. 20% por identidad
NUM_GRADCAM = 13            # Hasta 1 ejemplo de cada identidad
SEED = 42
N_BINS_ECE = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CARPETA_RESULTADOS = Path(CARPETA_RESULTADOS)

def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)

fijar_semilla(SEED)
print(f"Dispositivo: {DEVICE}")
print(f"Modelo CelebA: {MODELO_CELEBA}")

# ============================================================
# 2. LEER CSV: MISMO FORMATO DE TU CODIGO
# ============================================================

def cargar_csv(ruta_csv):
    df = pd.read_csv(
        ruta_csv, sep=";", skiprows=1, header=None,
        usecols=[0, 1], names=["identidad", "imagen"], dtype=str
    )
    df = df.dropna(subset=["identidad", "imagen"])
    df["identidad"] = df["identidad"].str.strip()
    df["imagen"] = df["imagen"].str.strip().str.strip('"').str.strip()
    df = df[(df["identidad"] != "") & (df["imagen"] != "")].copy()
    df["identidad"] = df["identidad"].astype(int)

    df["ruta"] = df["imagen"].apply(
        lambda nombre: str(Path(CARPETA_IMAGENES) / nombre)
    )
    inexistentes = df[~df["ruta"].apply(lambda ruta: Path(ruta).is_file())]
    if not inexistentes.empty:
        raise FileNotFoundError(
            "No se encontraron estas imagenes:\n"
            + "\n".join(inexistentes["ruta"].tolist()[:10])
        )

    # Evitar que la misma imagen entre en entrenamiento y test.
    if df["ruta"].duplicated().any():
        ejemplos = df.loc[df["ruta"].duplicated(), "ruta"].head(5).tolist()
        raise ValueError(f"El CSV contiene rutas de imagen duplicadas: {ejemplos}")

    identidades = sorted(df["identidad"].unique())
    if len(identidades) != NUM_IDENTIDADES:
        raise ValueError(
            f"Se encontraron {len(identidades)} identidades; "
            f"se esperaban {NUM_IDENTIDADES}."
        )

    mapa_identidades = {
        int(identidad): indice for indice, identidad in enumerate(identidades)
    }
    df["etiqueta"] = df["identidad"].map(mapa_identidades).astype(int)
    df = df.reset_index(drop=True)

    print("\nImagenes por identidad:")
    print(df.groupby("identidad").size().to_string())
    return df, mapa_identidades


# ============================================================
# 3. TEST EXTERNO (NUNCA PARTICIPA EN LA VALIDACION CRUZADA)
# ============================================================

def separar_test_externo(df):
    rng = np.random.default_rng(SEED)
    indices_entrenamiento = []
    indices_test = []

    # Separacion por identidad, garantizando presencia de TODAS las clases tanto en el test como en train/val.
    for identidad, grupo in df.groupby("identidad", sort=True):
        indices = grupo.index.to_numpy().copy()
        rng.shuffle(indices)
        n_test = max(1, round(len(indices) * TEST_SIZE))

        if len(indices) - n_test < K_FOLDS:
            raise ValueError(
                f"Identidad {identidad}: tiene {len(indices)} imagenes, "
                f"y quedarian {len(indices) - n_test} para K-Fold. "
                f"Se necesitan al menos {K_FOLDS} imagenes fuera de test "
                "por identidad; reduci K_FOLDS o agrega imagenes."
            )

        indices_test.extend(indices[:n_test].tolist())
        indices_entrenamiento.extend(indices[n_test:].tolist())

    df_train_val = df.loc[indices_entrenamiento].reset_index(drop=True)
    df_test = df.loc[indices_test].reset_index(drop=True)

    assert set(df_train_val["ruta"]).isdisjoint(set(df_test["ruta"]))
    print(f"\nDatos train/val para K-Fold: {len(df_train_val)}")
    print(f"Datos test externo (reservado): {len(df_test)}")
    return df_train_val, df_test


# ============================================================
# 4. DATASET Y TRANSFORMACIONES
# ============================================================

transformacion = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


class DatasetIdentidades(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, indice):
        fila = self.df.iloc[indice]
        with Image.open(fila["ruta"]) as imagen:
            imagen = ImageOps.exif_transpose(imagen).convert("RGB")
            imagen = transformacion(imagen)
        return imagen, int(fila["etiqueta"])


def crear_loader(dataset, shuffle=False, semilla=SEED):
    generador = torch.Generator().manual_seed(semilla)
    return DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
        num_workers=0, pin_memory=(DEVICE.type == "cuda"),
        generator=generador
    )


# ============================================================
# 5. CARGAR RESNET50 PREENTRENADA, SIN MODIFICAR SUS PESOS
# ============================================================

def cargar_resnet(ruta_modelo):
    ruta = Path(ruta_modelo)
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe el modelo: {ruta.resolve()}")

    checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Formato de checkpoint no reconocido.")

    estado = checkpoint
    for clave in ("resnet_state_dict", "model_state_dict", "state_dict"):
        if clave in checkpoint:
            estado = checkpoint[clave]
            break

    pesos_resnet = {}
    for clave, valor in estado.items():
        nueva_clave = clave
        for prefijo in ("module.", "model."):
            if nueva_clave.startswith(prefijo):
                nueva_clave = nueva_clave[len(prefijo):]
        for prefijo in ("resnet.", "backbone."):
            if nueva_clave.startswith(prefijo):
                nueva_clave = nueva_clave[len(prefijo):]
        if nueva_clave.startswith(("fc.", "mlp.")):
            continue
        pesos_resnet[nueva_clave] = valor

    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Identity()  # Extrae 2048 caracteristicas por imagen.
    resultado = resnet.load_state_dict(pesos_resnet, strict=False)
    if resultado.missing_keys or resultado.unexpected_keys:
        raise RuntimeError(
            "Los pesos no coinciden con la ResNet50 esperada.\n"
            f"Faltantes: {resultado.missing_keys[:10]}\n"
            f"Inesperados: {resultado.unexpected_keys[:10]}"
        )

    for parametro in resnet.parameters():
        parametro.requires_grad = False
    resnet.eval()
    print("ResNet50 cargada. Backbone congelado.")
    return resnet.to(DEVICE)

# ============================================================
# 6. MLP: 2048 -> 512 -> 12 Y MODELO COMPLETO PARA GRAD-CAM
# ============================================================

class MLP(nn.Module):
    def __init__(self, num_identidades, p_drop):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(512, num_identidades)
        )

    def forward(self, x):
        return self.red(x)


class ModeloIdentidades(nn.Module):
    def __init__(self, resnet, num_identidades, p_drop):
        super().__init__()
        self.resnet = resnet
        self.mlp = MLP(num_identidades, p_drop)

    def forward(self, x, para_gradcam=False):
        # Entrenamiento convencional: backbone congelado y sin autograd.
        # Grad-CAM: SI se necesitan gradientes de activaciones, aun
        # cuando requires_grad=False para TODOS los pesos de la ResNet.
        if para_gradcam:
            caracteristicas = self.resnet(x)
        else:
            with torch.no_grad():
                caracteristicas = self.resnet(x)
        return self.mlp(caracteristicas)


# ============================================================
# 7. EXTRAER EMBEDDINGS SOLO UNA VEZ PARA K-FOLD
# ============================================================

def extraer_caracteristicas(resnet, dataframe):
    resnet.eval()
    loader = crear_loader(DatasetIdentidades(dataframe))
    caracteristicas, etiquetas = [], []

    with torch.no_grad():
        for imagenes, y in loader:
            z = resnet(imagenes.to(DEVICE))
            caracteristicas.append(z.cpu())
            etiquetas.append(y.long())

    x = torch.cat(caracteristicas)
    y = torch.cat(etiquetas)
    print(f"Embeddings calculados: {tuple(x.shape)}")
    return TensorDataset(x, y)

# ============================================================
# 8. ENTRENAMIENTO Y EVALUACION DE LA MLP
# ============================================================

def evaluar_mlp(mlp, loader, devolver_predicciones=False):
    mlp.eval()
    criterio = nn.CrossEntropyLoss()
    perdida_total, correctas, total = 0.0, 0, 0
    reales, predicciones, probabilidades = [], [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = mlp(x)
            perdida = criterio(logits, y)
            pred = logits.argmax(dim=1)
            n = len(y)
            perdida_total += perdida.item() * n
            correctas += (pred == y).sum().item()
            total += n
            if devolver_predicciones:
                reales.extend(y.cpu().tolist())
                predicciones.extend(pred.cpu().tolist())
                probabilidades.append(F.softmax(logits, dim=1).cpu().numpy())

    if total == 0:
        raise ValueError("No hay ejemplos para evaluar.")
    resultado = {"loss": perdida_total / total, "accuracy": correctas / total}
    if devolver_predicciones:
        resultado["y_true"] = reales
        resultado["y_pred"] = predicciones
        resultado["probabilidades"] = np.concatenate(probabilidades, axis=0)
    return resultado


def entrenar_mlp(mlp, loader_train, epocas, loader_val=None, titulo=""):
    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(mlp.parameters(), lr=LEARNING_RATE)
    mejor_loss = float("inf")
    mejor_epoca = None
    mejor_estado = None
    mejor_metricas = None

    for epoca in range(1, epocas + 1):
        mlp.train()
        perdida_total, correctas, total = 0.0, 0, 0

        for x, y in loader_train:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizador.zero_grad()
            logits = mlp(x)
            perdida = criterio(logits, y)
            perdida.backward()
            optimizador.step()

            n = len(y)
            perdida_total += perdida.item() * n
            correctas += (logits.argmax(dim=1) == y).sum().item()
            total += n

        train_loss, train_acc = perdida_total / total, correctas / total
        mensaje = (
            f"{titulo} Epoca {epoca:02d}/{epocas:02d} | "
            f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}"
        )

        if loader_val is not None:
            val = evaluar_mlp(mlp, loader_val)
            mensaje += (
                f" | Val loss: {val['loss']:.4f}"
                f" | Val acc: {val['accuracy']:.4f}"
            )
            # Cada fold elige su epoca segun menor perdida de validacion.
            if val["loss"] < mejor_loss:
                mejor_loss = val["loss"]
                mejor_epoca = epoca
                mejor_estado = copy.deepcopy(mlp.state_dict())
                mejor_metricas = {
                    "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                    "train_loss": train_loss, "train_accuracy": train_acc
                }
        print(mensaje)

    if loader_val is not None:
        mlp.load_state_dict(mejor_estado)
        return {"mejor_epoca": mejor_epoca, **mejor_metricas}

    # En entrenamiento final se usan todas las epocas elegidas por CV.
    return {"epocas_entrenadas": epocas,
            "train_loss": train_loss, "train_accuracy": train_acc}


# ============================================================
# 9. VALIDACION CRUZADA K-FOLD ESTRATIFICADA
# ============================================================

def validacion_cruzada(dataset_train_val):
    etiquetas = dataset_train_val.tensors[1].numpy()
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    resumen_folds = []

    for i, (indices_train, indices_val) in enumerate(
        skf.split(np.zeros(len(etiquetas)), etiquetas), start=1
    ):
        print(f"\n{'=' * 22} FOLD {i}/{K_FOLDS} {'=' * 22}")
        print(f"Imagenes train: {len(indices_train)} | val: {len(indices_val)}")

        train = Subset(dataset_train_val, indices_train.tolist())
        val = Subset(dataset_train_val, indices_val.tolist())
        loader_train = crear_loader(train, shuffle=True, semilla=SEED + i)
        loader_val = crear_loader(val)

        # IMPORTANTE: cada fold usa una MLP NUEVA; jamas se arrastran pesos.
        fijar_semilla(SEED + i)
        mlp = MLP(NUM_IDENTIDADES, P_DROPOUT).to(DEVICE)
        metricas = entrenar_mlp(
            mlp, loader_train, EPOCHS, loader_val, titulo=f"Fold {i} |"
        )
        resumen_folds.append({"fold": i, "n_train": len(train),
                              "n_val": len(val), **metricas})
        print(f"Mejor epoca fold {i}: {metricas['mejor_epoca']}")

    tabla = pd.DataFrame(resumen_folds)
    tabla.to_csv(CARPETA_RESULTADOS / "resultados_folds.csv", index=False)
    print("\n========== RESUMEN DE VALIDACION CRUZADA ==========")
    print(tabla.to_string(index=False))
    print(f"Val Accuracy media: {tabla['val_accuracy'].mean():.4f}")
    print(f"Val Accuracy desv.: {tabla['val_accuracy'].std(ddof=1):.4f}")
    print(f"Val Loss media: {tabla['val_loss'].mean():.4f}")

    # Regla simple y reproducible para escoger cantidad de epocas.
    # El modelo final se entrenara desde cero sobre TODO train/val.
    epocas_final = max(1, int(round(float(tabla["mejor_epoca"].median()))))
    print(f"Epocas seleccionadas para modelo final: {epocas_final}")
    return tabla, epocas_final


# ============================================================
# 10. GRAD-CAM: CAPTURAR ACTIVACIONES Y SUS GRADIENTES
# ============================================================

def generar_gradcam(modelo, ruta_imagen, etiqueta_real, mapa_inverso, ruta_salida):
    modelo.eval()
    with Image.open(ruta_imagen) as img:
        original = ImageOps.exif_transpose(img).convert("RGB")
    original = original.resize((224, 224), resample=Image.Resampling.BILINEAR)

    x = transformacion(original).unsqueeze(0).to(DEVICE)
    x.requires_grad_(True)  # Imprescindible con backbone congelado.

    memoria = {}

    def capturar_activaciones(modulo, entradas, salida):
        memoria["activaciones"] = salida.detach()

        def capturar_gradientes(gradiente):
            memoria["gradientes"] = gradiente.detach()

        salida.register_hook(capturar_gradientes)

    # Salida de ultimo bloque convolucional: tipicamente [1, 2048, 7, 7].
    hook = modelo.resnet.layer4[-1].register_forward_hook(capturar_activaciones)

    try:
        with torch.enable_grad():
            logits = modelo(x, para_gradcam=True)
            probabilidades = torch.softmax(logits, dim=1)
            pred_idx = int(logits.argmax(dim=1).item())
            confianza = float(probabilidades[0, pred_idx].detach().cpu())

            modelo.zero_grad(set_to_none=True)
            logits[0, pred_idx].backward()

        activaciones = memoria["activaciones"]
        gradientes = memoria["gradientes"]
        pesos = gradientes.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((pesos * activaciones).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear",
                            align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        mapa_calor = cam.detach().cpu().numpy()
    finally:
        hook.remove()

    imagen_np = np.asarray(original).astype(np.float32) / 255.0
    colores = plt.get_cmap("jet")(mapa_calor)[..., :3]
    fusion = np.clip(0.60 * imagen_np + 0.40 * colores, 0.0, 1.0)

    real = mapa_inverso[int(etiqueta_real)]
    pred = mapa_inverso[pred_idx]
    acierto = "ACIERTO" if int(etiqueta_real) == pred_idx else "ERROR"

    fig, ejes = plt.subplots(1, 3, figsize=(11, 4))
    ejes[0].imshow(original)
    ejes[0].set_title(f"Imagen original\nID real: {real}")
    ejes[1].imshow(mapa_calor, cmap="jet", vmin=0, vmax=1)
    ejes[1].set_title("Grad-CAM\nResNet50 layer4[-1]")
    ejes[2].imshow(fusion)
    ejes[2].set_title(
        f"Superposicion - {acierto}\nPred: {pred} ({confianza:.1%})"
    )
    for ax in ejes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"imagen": Path(ruta_imagen).name, "real": real,
            "prediccion": pred, "confianza": confianza, "acierto": acierto,
            "archivo": str(ruta_salida)}


def generar_gradcams_de_test(modelo, df_test, mapa_identidades):
    carpeta = CARPETA_RESULTADOS / "gradcam"
    carpeta.mkdir(parents=True, exist_ok=True)
    mapa_inverso = {indice: identidad for identidad, indice in mapa_identidades.items()}

    # Priorizar una imagen por identidad para tener ejemplos variados.
    ejemplos = df_test.groupby("identidad", sort=True).head(1)
    if len(ejemplos) < NUM_GRADCAM:
        otros = df_test.drop(ejemplos.index)
        ejemplos = pd.concat([ejemplos, otros], ignore_index=True)
    ejemplos = ejemplos.head(NUM_GRADCAM)

    registros = []
    for numero, (_, fila) in enumerate(ejemplos.iterrows(), start=1):
        destino = carpeta / f"gradcam_{numero:02d}_real_{fila['identidad']}.png"
        registro = generar_gradcam(
            modelo, fila["ruta"], int(fila["etiqueta"]), mapa_inverso, destino
        )
        registros.append(registro)
        print(f"Grad-CAM {numero}/{len(ejemplos)}: {destino}")

    pd.DataFrame(registros).to_csv(
        CARPETA_RESULTADOS / "registro_gradcam.csv", index=False
    )

# ============================================================
# 11. ERROR DE CALIBRACIÓN
# ============================================================

def calcular_ece(probabilidades, etiquetas_reales, n_bins= N_BINS_ECE):

    probabilidades = np.asarray(probabilidades, dtype=np.float64)
    etiquetas_reales = np.asarray(etiquetas_reales, dtype=int)

    if probabilidades.ndim != 2 or probabilidades.shape[0] == 0:
        raise ValueError("Se esperan probabilidades con forma [N, num_clases], N > 0.")
    if len(etiquetas_reales) != len(probabilidades):
        raise ValueError("La cantidad de etiquetas y predicciones no coincide.")
    if n_bins < 1:
        raise ValueError("n_bins debe ser positivo.")
    if not np.isfinite(probabilidades).all():
        raise ValueError("Se encontraron probabilidades no finitas.")

    predicciones = probabilidades.argmax(axis=1)
    confianzas = probabilidades.max(axis=1)
    aciertos = (predicciones == etiquetas_reales).astype(np.float64)
    if np.any((confianzas < 0) | (confianzas > 1)):
        raise ValueError("Las confianzas deben estar entre 0 y 1.")

    # Incluye confianza 0 en el primer bin y 1 en el ultimo.
    bins = np.minimum((confianzas * n_bins).astype(int), n_bins - 1)
    total = len(confianzas)
    ece = 0.0
    registros = []

    for i in range(n_bins):
        mascara = bins == i
        cantidad = int(mascara.sum())
        limite_inferior, limite_superior = i / n_bins, (i + 1) / n_bins
        if cantidad:
            confianza_media = float(confianzas[mascara].mean())
            accuracy_bin = float(aciertos[mascara].mean())
            error = abs(accuracy_bin - confianza_media)
            ece += (cantidad / total) * error
        else:
            confianza_media, accuracy_bin, error = np.nan, np.nan, np.nan

        registros.append({
            "bin": i + 1,
            "limite_inferior": limite_inferior,
            "limite_superior": limite_superior,
            "cantidad": cantidad,
            "confianza_media": confianza_media,
            "accuracy": accuracy_bin,
            "error_absoluto": error,
        })

    return float(ece), pd.DataFrame(registros)


def guardar_diagrama_confiabilidad(tabla_bins, ece, destino, titulo):
    fig, ax = plt.subplots(figsize=(7, 6))
    tabla_con_datos = tabla_bins[tabla_bins["cantidad"] > 0]
    ancho = 1 / len(tabla_bins)
    centros = (tabla_con_datos["limite_inferior"] +
               tabla_con_datos["limite_superior"]) / 2

    ax.bar(centros, tabla_con_datos["accuracy"], width=ancho * 0.9,
           alpha=0.75, label="Proporcion real de aciertos")
    ax.plot([0, 1], [0, 1], "k--", label="Calibracion perfecta")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confianza predicha",
           ylabel="Accuracy observada", title=f"{titulo} | ECE = {ece:.4f}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)

# ============================================================
# 12. PROGRAMA PRINCIPAL
# ============================================================

def main():
    inicio = time.time()
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    Path(RUTA_SALIDA).parent.mkdir(parents=True, exist_ok=True)

    df, mapa_identidades = cargar_csv(RUTA_CSV)
    df_train_val, df_test = separar_test_externo(df)
    resnet = cargar_resnet(MODELO_CELEBA)

    # Extraer features UNA sola vez, ya que ResNet no se entrena.
    print("\nExtrayendo caracteristicas de train/val...")
    dataset_train_val = extraer_caracteristicas(resnet, df_train_val)
    print("Extrayendo caracteristicas de test externo (sin entrenar)...")
    dataset_test = extraer_caracteristicas(resnet, df_test)

    # 5 entrenamientos INDEPENDIENTES para medir variabilidad.
    tabla_folds, epocas_finales = validacion_cruzada(dataset_train_val)

    # Modelo final nuevo, entrenado con el 100% de train/val.
    print("\n========== ENTRENAMIENTO DEL MODELO FINAL ==========")
    fijar_semilla(SEED + 100)
    modelo_final = ModeloIdentidades(resnet, NUM_IDENTIDADES, P_DROPOUT).to(DEVICE)
    loader_train = crear_loader(dataset_train_val, shuffle=True, semilla=SEED + 100)
    metricas_train = entrenar_mlp(
        modelo_final.mlp, loader_train, epocas_finales, titulo="Final |"
    )

    # Test externo: se evalua UNA sola vez, despues de elegir epocas por CV.
    resultado_test = evaluar_mlp(
        modelo_final.mlp, crear_loader(dataset_test), devolver_predicciones=True
    )
    reales = resultado_test.pop("y_true")
    predicciones = resultado_test.pop("y_pred")
    probabilidades_test = resultado_test.pop("probabilidades")
    precision, recall, f1, _ = precision_recall_fscore_support(
        reales, predicciones, labels=list(range(NUM_IDENTIDADES)),
        average="macro", zero_division=0
    )
    acc_test = accuracy_score(reales, predicciones)
    
    # ECE convencional (Dropout desactivado, igual que accuracy y loss).
    ece_test, bins_test = calcular_ece(probabilidades_test, reales)
    bins_test.to_csv(CARPETA_RESULTADOS / "ece_test_bins.csv", index=False)
    guardar_diagrama_confiabilidad(
        bins_test, ece_test, CARPETA_RESULTADOS / "reliability_test.png",
        "Test externo (prediccion convencional)"
    )
    
    resultado_test.update({
        "accuracy": float(acc_test), "precision_macro": float(precision),
        "recall_macro": float(recall), "f1_macro": float(f1)
    })

    print("\n========== RESULTADOS FINALES ==========")
    print(f"Accuracy CV: {tabla_folds['val_accuracy'].mean():.4f} "
          f"+/- {tabla_folds['val_accuracy'].std(ddof=1):.4f}")
    print(f"Epocas modelo final: {epocas_finales}")
    print(f"Test externo | Loss: {resultado_test['loss']:.4f} "
          f"| Accuracy: {resultado_test['accuracy']:.4f} "
          f"| Precision macro: {resultado_test['precision_macro']:.4f} "
          f"| Recall macro: {resultado_test['recall_macro']:.4f} "
          f"| F1 macro: {resultado_test['f1_macro']:.4f}")

    etiquetas_originales = [
        identidad for identidad, indice in sorted(
            mapa_identidades.items(), key=lambda par: par[1]
        )
    ]
    matriz = confusion_matrix(
        reales, predicciones, labels=list(range(NUM_IDENTIDADES))
    )
    pd.DataFrame(
        matriz, index=etiquetas_originales, columns=etiquetas_originales
    ).to_csv(CARPETA_RESULTADOS / "matriz_confusion_test.csv")

    # Guardar solo MLP, como en el script original; para cargarla
    # hay que usar la misma ResNet definida por MODELO_CELEBA.
    torch.save({
        "mlp_state_dict": modelo_final.mlp.state_dict(),
        "identidades": mapa_identidades,
        "epoca": epocas_finales,
        "metricas_train": metricas_train,
        "metricas_test": resultado_test,
        "resultados_kfold": tabla_folds.to_dict(orient="records"),
        "modelo_celeba": MODELO_CELEBA,
    }, RUTA_SALIDA)
    print(f"Modelo final guardado en: {RUTA_SALIDA}")

    print("\n========== GENERANDO GRAD-CAM EN TEST ==========")
    generar_gradcams_de_test(modelo_final, df_test, mapa_identidades)

    resumen = {
        "semilla": SEED, "k_folds": K_FOLDS, "epocas_maximas": EPOCHS,
        "epocas_finales": epocas_finales,
        "n_train_val": len(df_train_val), "n_test": len(df_test),
        "cv_accuracy_media": float(tabla_folds["val_accuracy"].mean()),
        "cv_accuracy_desviacion": float(tabla_folds["val_accuracy"].std(ddof=1)),
        "cv_val_loss_media": float(tabla_folds["val_loss"].mean()),
        "test": resultado_test,
        "tiempo_total_segundos": time.time() - inicio,
    }
    with open(CARPETA_RESULTADOS / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(f"\nArchivos de resultados: {CARPETA_RESULTADOS.resolve()}")
    print(f"Tiempo total: {resumen['tiempo_total_segundos']:.2f} segundos")


if __name__ == "__main__":
    main()
