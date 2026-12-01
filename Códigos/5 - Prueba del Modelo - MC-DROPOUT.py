
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import numpy as np

# Importamos las clases y funciones del script de entrenamiento.
from entrenamiento_kfold_gradcam import (
    MODELO_CELEBA,
    NUM_IDENTIDADES,
    DEVICE,
    cargar_resnet,
    ModeloIdentidades,
)

# ============================================================
# CONFIGURACIÓN
# ============================================================
# Checkpoint de la MLP entrenada con las 13 identidades.
RUTA_MODELO_LOCAL = "./Resultados/modelo_13_identidades.pth"

# Imagen que queremos probar. Cambiar en cada ejecución.
RUTA_IMAGEN = "./test_pureIA/imagen_prueba_messi.jpg"

RUTA_CSV_IDENTIDADES = "./DDBB local/Referencias.csv"

P_DROPOUT = 0.3

def cargar_nombres():
    df = pd.read_csv(
        RUTA_CSV_IDENTIDADES,
        sep=";",
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()

    df["Identidad"] = pd.to_numeric(
        df["Identidad"], errors="coerce"
    )
    df["Nombre"] = df["Nombre"].astype(str).str.strip()

    df = df.dropna(subset=["Identidad", "Nombre"])

    df["Identidad"] = df["Identidad"].astype(int)

    # Cada identidad se asocia con su nombre.
    return (
        df.drop_duplicates(subset=["Identidad"])
        .set_index("Identidad")["Nombre"]
        .to_dict()
    )


# ============================================================
# PREPROCESAMIENTO DE LA IMAGEN
# Mismo criterio que la base local:
# alto = 224, proporciones conservadas, padding negro lateral.
# ============================================================

def preparar_imagen(ruta):
    with Image.open(ruta) as imagen:
        imagen = ImageOps.exif_transpose(imagen)
        imagen = imagen.convert("RGB")

        ancho, alto = imagen.size

        if alto < ancho:
            raise ValueError(
                "La imagen es horizontal (ancho mayor que alto). "
                "Este preprocesamiento espera imágenes verticales "
                "o cuadradas, como las usadas en el entrenamiento."
            )

        # Redimensionar proporcionalmente hasta que el alto sea 224.
        nuevo_ancho = round(ancho * 224 / alto)
        imagen = imagen.resize(
            (nuevo_ancho, 224),
            Image.Resampling.LANCZOS
        )

        if nuevo_ancho > 224:
            raise ValueError(
                "La imagen no cabe en 224x224 con el alto en 224."
            )

        # Agregar padding negro a ambos lados.
        lienzo = Image.new("RGB", (224, 224), (0, 0, 0))
        x = (224 - nuevo_ancho) // 2
        lienzo.paste(imagen, (x, 0))

    # Normalización idéntica a la del entrenamiento.
    import torchvision.transforms as T

    transformacion = T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return lienzo, transformacion(lienzo).unsqueeze(0)


# ============================================================
# CARGAR MODELO
# ============================================================

def cargar_modelo():
    ruta = Path(RUTA_MODELO_LOCAL)

    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo local: {ruta.resolve()}"
        )

    # Usar weights_only=False solo para un checkpoint propio y confiable.
    checkpoint = torch.load(
        ruta,
        map_location="cpu",
        weights_only=False
    )

    # Recuperar la ResNet correspondiente al entrenamiento original.
    ruta_resnet = checkpoint.get("modelo_celeba", MODELO_CELEBA)
    resnet = cargar_resnet(ruta_resnet)

    modelo = ModeloIdentidades(
        resnet,
        NUM_IDENTIDADES,
        P_DROPOUT
    ).to(DEVICE)

    modelo.mlp.load_state_dict(checkpoint["mlp_state_dict"])
    modelo.eval()

    # El checkpoint contiene identidad original -> índice de salida.
    mapa_identidades = {
        int(identidad): int(indice)
        for identidad, indice in checkpoint["identidades"].items()
    }

    # Invertir el mapa para obtener índice -> identidad original.
    identidad_por_indice = {
        indice: identidad
        for identidad, indice in mapa_identidades.items()
    }

    return modelo, identidad_por_indice


# ============================================================
# PREDICCIÓN MC-DROPOUT Y GRÁFICO
# ============================================================

# Cantidad de predicciones estocásticas para una misma imagen.
# Cuantas más pasadas, más estable será la estimación, a costa de tiempo.
MC_PASADAS = 100

# Umbrales opcionales para rechazar una predicción.
# Dejarlos en None desactiva el rechazo automático.
UMBRAL_CONFIANZA = 0.7
UMBRAL_DESVIO = 0.1   


def activar_mc_dropout(modelo):
    modelo.eval()

    capas_dropout = 0
    for modulo in modelo.modules():
        if isinstance(modulo, torch.nn.Dropout):
            modulo.train()
            capas_dropout += 1

    if capas_dropout == 0:
        raise RuntimeError(
            "No se encontraron capas Dropout en el modelo. "
            "Verificá que ModeloIdentidades incluya nn.Dropout."
        )

    return capas_dropout


def predecir_mc_dropout(modelo, tensor, n_pasadas=MC_PASADAS):

    activar_mc_dropout(modelo)

    predicciones = []

    with torch.no_grad():
        for _ in range(n_pasadas):
            logits = modelo(tensor)
            probabilidades = F.softmax(logits, dim=1)
            predicciones.append(probabilidades[0].cpu())

    predicciones = torch.stack(predicciones, dim=0)

    probabilidades_promedio = predicciones.mean(dim=0)
    desvio_por_clase = predicciones.std(dim=0, unbiased=False)

    return (
        probabilidades_promedio.numpy(),
        desvio_por_clase.numpy(),
        predicciones.numpy()
    )

def probar_imagen():
    modelo, identidad_por_indice = cargar_modelo()
    nombres = cargar_nombres()
    imagen_original, tensor = preparar_imagen(RUTA_IMAGEN)
    tensor = tensor.to(DEVICE)

    probabilidades, desvios, predicciones = predecir_mc_dropout(
        modelo,
        tensor,
        MC_PASADAS
    )

    indice_predicho = int(probabilidades.argmax())
    identidad_predicha = identidad_por_indice[indice_predicho]

    nombre_predicho = nombres.get(
        identidad_predicha,
        f"Identidad {identidad_predicha}"
    )

    confianza = float(probabilidades[indice_predicho])
    incertidumbre_prediccion = float(desvios[indice_predicho])

    # Cuántas pasadas individuales eligieron la clase ganadora.
    frecuencia_clase = float(
        (predicciones.argmax(axis=1) == indice_predicho).mean()
    )

    # Entropía de la distribución promedio: mayor valor implica
    # una distribución más repartida entre las identidades.
    epsilon = 1e-12
    # Cálculo explícito con NumPy.
    import numpy as np
    entropia = float(
        -(probabilidades * np.log(probabilidades + epsilon)).sum()
    )

    # Rechazo opcional. Los umbrales deben definirse con validación.
    rechazar = False
    motivos_rechazo = []

    if UMBRAL_CONFIANZA is not None and confianza < UMBRAL_CONFIANZA:
        rechazar = True
        motivos_rechazo.append(
            f"confianza promedio menor que {UMBRAL_CONFIANZA:.2f}"
        )

    if UMBRAL_DESVIO is not None and incertidumbre_prediccion > UMBRAL_DESVIO:
        rechazar = True
        motivos_rechazo.append(
            f"desvío mayor que {UMBRAL_DESVIO:.2f}"
        )

    print("\\n========== RESULTADO MC-DROPOUT ==========")
    print(f"Imagen: {RUTA_IMAGEN}")
    print(f"Pasadas MC-Dropout: {MC_PASADAS}")
    print(f"Persona más probable: {nombre_predicho}")
    print(f"Probabilidad promedio: {confianza * 100:.2f}%")
    print(
        "Desvío estándar de esa probabilidad: "
        f"{incertidumbre_prediccion * 100:.2f} puntos porcentuales"
    )
    print(
        "Frecuencia con la que fue elegida en las pasadas: "
        f"{frecuencia_clase * 100:.2f}%"
    )
    print(f"Entropía predictiva: {entropia:.4f}")

    if rechazar:
        print("\\nDECISIÓN: No conozco / predicción rechazada.")
        print("Motivo(s): " + "; ".join(motivos_rechazo))
    else:
        print(f"DECISIÓN: {nombre_predicho}")
        if UMBRAL_CONFIANZA is None and UMBRAL_DESVIO is None:
            print(
                "Aviso: el rechazo automático está desactivado. "
                "Se muestra la identidad más probable, aunque podría "
                "ser una persona que no pertenece a las clases conocidas."
            )

    # Ordenar las clases por probabilidad promedio.
    indices_ordenados = probabilidades.argsort()[::-1]

    etiquetas = [
        nombres.get(
            identidad_por_indice[int(i)],
            f"Identidad {identidad_por_indice[int(i)]}"
        )
        for i in indices_ordenados
    ]

    valores = probabilidades[indices_ordenados] * 100
    errores = desvios[indices_ordenados] * 100

    # Mostrar imagen y distribución promedio con barras de incertidumbre.
    fig, (ax_img, ax_bar) = plt.subplots(
        1, 2, figsize=(15, 6),
        gridspec_kw={"width_ratios": [1, 1.8]}
    )

    ax_img.imshow(imagen_original)

    if rechazar:
        titulo_prediccion = "No conozco / predicción rechazada"
    else:
        titulo_prediccion = f"Predicción: {nombre_predicho}"

    ax_img.set_title(
        f"{titulo_prediccion}\\n"
        f"Probabilidad promedio: {confianza * 100:.2f}%"
    )
    ax_img.axis("off")

    barras = ax_bar.barh(
        etiquetas[::-1],
        valores[::-1],
        xerr=errores[::-1],
        capsize=3
    )

    # Resaltar la clase más probable.
    for indice, barra in zip(indices_ordenados[::-1], barras):
        if int(indice) == indice_predicho:
            barra.set_color("tab:green")

    ax_bar.set_title(
        f"Probabilidad promedio por identidad "
        f"({MC_PASADAS} pasadas MC-Dropout)"
    )
    ax_bar.set_xlabel("Probabilidad promedio (%)")
    ax_bar.set_ylabel("Identidad")
    ax_bar.set_xlim(0, 100)
    ax_bar.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    probar_imagen()
