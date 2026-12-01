# ============================================================
# CLASIFICACIÓN DE IDENTIDADES DE CELEBA
# USANDO RESNET SIN FINE-TUNING
#
# Modelos:
# - ResNet18
# - ResNet34
# - ResNet50
# - ResNet101
# - ResNet152
# ============================================================

# ============================================================
# 1. BIBLIOTECAS
# ============================================================

import os
import random
from collections import defaultdict
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (
    resnet18,
    resnet34,
    resnet50,
    resnet101,
    resnet152,
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    ResNet101_Weights,
    ResNet152_Weights
)


# ============================================================
# 2. CONFIGURACIÓN GENERAL
# ============================================================

# Cantidad de personas que queremos clasificar: 100

NUM_IDENTIDADES = 100

# Solamente seleccionamos personas que tengan
# al menos esta cantidad de fotografías.

MIN_IMAGENES_POR_PERSONA = 10

# Tamaño de cada batch.
BATCH_SIZE = 32


# Cantidad de épocas para entrenar
# el clasificador.
EPOCHS = 20


# Learning rate del clasificador.
LEARNING_RATE = 0.001


# Semilla para hacer reproducible la selección de personas y fotografías.
SEED = 42


# ============================================================
# 3. RUTAS
# ============================================================

# Carpeta donde están las imágenes a las que
# YA LES APLICAMOS PADDING.
# Las imágenes deberían estar en 224x224.

RUTA_IMAGENES = "./CelebA/img_align_celeba_224"

# Archivo oficial de CelebA que relaciona:
# nombre_imagen -> identidad
RUTA_IDENTIDADES = "./CelebA/identity_CelebA.txt"


# ============================================================
# 4. SEMILLAS
# ============================================================

random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 5. DISPOSITIVO
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("========================================")
print("CONFIGURACIÓN")
print("========================================")

print("Dispositivo:", device)
print("Cantidad de identidades:", NUM_IDENTIDADES)
print("Batch size:", BATCH_SIZE)
print("Épocas:", EPOCHS)


# ============================================================
# 6. PREPROCESAMIENTO
# ============================================================

# IMPORTANTE:
# 1. Convertimos imagen a tensor.
# 2. Normalizamos según ImageNet.
#
# Esto último es necesario porque las ResNet fueron preentrenadas con ImageNet.

transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 7. DATASET PERSONALIZADO PARA CELEBA
# ============================================================

class CelebAPadding(Dataset):

    def __init__(
        self,
        ruta_imagenes,
        ruta_identidades,
        transform=None
    ):

        self.ruta_imagenes = ruta_imagenes
        self.transform = transform

        # Acá vamos a guardar:
        #
        # [
        #   ("000001.jpg", 2880),
        #   ("000002.jpg", 2937),
        #   ...
        # ]

        self.datos = []


        # ----------------------------------------------------
        # LEER ARCHIVO identity_CelebA.txt
        # ----------------------------------------------------

        with open(
            ruta_identidades,
            "r",
            encoding="utf-8"
        ) as archivo:

            for linea in archivo:

                linea = linea.strip()

                # Ignoramos líneas vacías.
                if not linea:
                    continue


                # Ejemplo:
                #
                # 000001.jpg 2880

                nombre_imagen, identidad = linea.split()


                self.datos.append(
                    (
                        nombre_imagen,
                        int(identidad)
                    )
                )


    # --------------------------------------------------------
    # CANTIDAD TOTAL DE IMÁGENES
    # --------------------------------------------------------

    def __len__(self):

        return len(self.datos)


    # --------------------------------------------------------
    # OBTENER UNA IMAGEN
    # --------------------------------------------------------

    def __getitem__(self, indice):

        nombre_imagen, identidad = self.datos[indice]


        # Ruta:
        #
        # img_align_celeba_224/000001.jpg

        ruta = os.path.join(
            self.ruta_imagenes,
            nombre_imagen
        )


        # Abrimos imagen.
        imagen = Image.open(ruta).convert("RGB")


        # ----------------------------------------------------
        # Comprobamos que el padding realmente haya dejado
        # la imagen en 224x224.
        # ----------------------------------------------------

        if imagen.size != (224, 224):

            raise ValueError(
                f"La imagen {nombre_imagen} tiene tamaño "
                f"{imagen.size} y debería ser 224x224."
            )


        # Aplicamos:
        #
        # ToTensor
        # +
        # Normalización ImageNet

        if self.transform is not None:

            imagen = self.transform(imagen)


        return imagen, identidad


# ============================================================
# 8. CREAR DATASET
# ============================================================

dataset = CelebAPadding(

    ruta_imagenes=RUTA_IMAGENES,

    ruta_identidades=RUTA_IDENTIDADES,

    transform=transform
)


print("\n========================================")
print("DATASET")
print("========================================")

print(
    "Cantidad total de imágenes:",
    len(dataset)
)


# ============================================================
# 9. AGRUPAR IMÁGENES POR PERSONA
# ============================================================

# Queremos obtener:
#
# identidad -> imágenes
#
# Ejemplo:
# Persona 28:
# [0, 5, 17, 25, ...]

indices_por_identidad = defaultdict(list)

for indice, (_, identidad) in enumerate(dataset.datos):

    indices_por_identidad[identidad].append(indice)


print(
    "Cantidad total de identidades:",
    len(indices_por_identidad)
)


# ============================================================
# 10. FILTRAR IDENTIDADES
# ============================================================

# No todas las personas de CelebA tienen
# la misma cantidad de imágenes.
#
# Solamente utilizamos aquellas que tengan:
#
# >= MIN_IMAGENES_POR_PERSONA

identidades_validas = [

    identidad

    for identidad, indices
    in indices_por_identidad.items()

    if len(indices) >= MIN_IMAGENES_POR_PERSONA
]


print(
    "Identidades con al menos",
    MIN_IMAGENES_POR_PERSONA,
    "imágenes:",
    len(identidades_validas)
)


# ============================================================
# 11. COMPROBAR QUE EXISTAN SUFICIENTES PERSONAS
# ============================================================

if len(identidades_validas) < NUM_IDENTIDADES:

    raise ValueError(

        f"Se solicitaron {NUM_IDENTIDADES} identidades, "
        f"pero solamente existen "
        f"{len(identidades_validas)} "
        f"con al menos "
        f"{MIN_IMAGENES_POR_PERSONA} imágenes."
    )


# ============================================================
# 12. SELECCIONAR LAS PERSONAS
# ============================================================

# IMPORTANTE:
#
# Esta selección ocurre UNA SOLA VEZ.
#
# Por lo tanto:
#
# ResNet18
# ResNet34
# ResNet50
# ResNet101
# ResNet152
#
# van a recibir EXACTAMENTE las mismas personas.

random.shuffle(identidades_validas)


identidades_seleccionadas = (

    identidades_validas[:NUM_IDENTIDADES]
)


print(
    "Identidades seleccionadas:",
    len(identidades_seleccionadas)
)


# ============================================================
# 13. REMAPEAR IDENTIDADES
# ============================================================

# CelebA puede tener:
#
# Persona 57
# Persona 831
# Persona 4031
#
# Pero nuestro clasificador necesita:
#
# 0
# 1
# 2
# ...
# 99
#
# si NUM_IDENTIDADES = 100.

mapa_identidades = {

    identidad_original: nueva_clase

    for nueva_clase, identidad_original
    in enumerate(identidades_seleccionadas)
}


# ============================================================
# 14. DIVIDIR TRAIN / VALIDACIÓN / TEST
# ============================================================

# La división se realiza POR PERSONA.
#
# De cada identidad:
#
# 70 % -> entrenamiento
# 15 % -> validación
# 15 % -> test
#
# De esta forma TODAS las personas aparecen
# en los tres conjuntos, pero con fotografías diferentes.

train_indices = []

val_indices = []

test_indices = []


for identidad in identidades_seleccionadas:

    indices = (
        indices_por_identidad[identidad].copy()
    )


    # Mezclamos las fotografías
    # de esta persona.

    random.shuffle(indices)


    cantidad = len(indices)


    # 70 %
    fin_train = int(cantidad * 0.70)


    # Hasta 85 %:
    #
    # 70 % train
    # 15 % validation

    fin_val = int(cantidad * 0.85)


    # TRAIN

    train_indices.extend(
        indices[:fin_train]
    )


    # VALIDATION

    val_indices.extend(
        indices[fin_train:fin_val]
    )


    # TEST

    test_indices.extend(
        indices[fin_val:]
    )


print("\n========================================")
print("DIVISIÓN DEL DATASET")
print("========================================")

print(
    "Imágenes de entrenamiento:",
    len(train_indices)
)

print(
    "Imágenes de validación:",
    len(val_indices)
)

print(
    "Imágenes de test:",
    len(test_indices)
)


# ============================================================
# 15. SUBSET PERSONALIZADO
# ============================================================

class CelebASubset(Dataset):

    def __init__(
        self,
        dataset,
        indices,
        mapa_identidades
    ):

        self.dataset = dataset

        self.indices = indices

        self.mapa_identidades = mapa_identidades


    def __len__(self):

        return len(self.indices)


    def __getitem__(self, posicion):

        # Índice original en CelebA.

        indice_real = self.indices[posicion]


        # Imagen + identidad original.

        imagen, identidad = (
            self.dataset[indice_real]
        )


        # ----------------------------------------------------
        # Convertimos identidad original
        # en clase para el clasificador
        #
        # Ejemplo:
        #
        # identidad CelebA = 3852
        #
        #              ↓
        #
        # clase = 27
        # ----------------------------------------------------

        nueva_clase = (
            self.mapa_identidades[identidad]
        )


        return imagen, nueva_clase


# ============================================================
# 16. CREAR TRAIN / VALIDATION / TEST
# ============================================================

train_dataset = CelebASubset(

    dataset,

    train_indices,

    mapa_identidades
)


val_dataset = CelebASubset(

    dataset,

    val_indices,

    mapa_identidades
)


test_dataset = CelebASubset(

    dataset,

    test_indices,

    mapa_identidades
)


# ============================================================
# 17. DATALOADERS DE VALIDACIÓN Y TEST
# ============================================================

# Estos nunca se mezclan.

val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()
)


test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()
)


# ============================================================
# 18. MODELOS QUE VAMOS A PROBAR
# ============================================================

# Guardamos:
#
# nombre ->
# (
#   constructor del modelo,
#   pesos preentrenados
# )

MODELOS = {

    "ResNet18": (
        resnet18,
        ResNet18_Weights.DEFAULT
    ),

    "ResNet34": (
        resnet34,
        ResNet34_Weights.DEFAULT
    ),

    "ResNet50": (
        resnet50,
        ResNet50_Weights.DEFAULT
    ),

    "ResNet101": (
        resnet101,
        ResNet101_Weights.DEFAULT
    ),

    "ResNet152": (
        resnet152,
        ResNet152_Weights.DEFAULT
    )
}


# ============================================================
# 19. FUNCIÓN PARA CREAR UNA RESNET
# ============================================================

def crear_resnet(nombre_modelo):

    # Obtenemos constructor y pesos.

    constructor, weights = MODELOS[nombre_modelo]


    # --------------------------------------------------------
    # Crear ResNet con pesos de ImageNet.
    # --------------------------------------------------------

    modelo = constructor(
        weights=weights
    )


    # --------------------------------------------------------
    # Saber automáticamente cuántas características
    # entrega la red.
    #
    # ResNet18  -> 512
    # ResNet34  -> 512
    # ResNet50  -> 2048
    # ResNet101 -> 2048
    # ResNet152 -> 2048
    # --------------------------------------------------------

    cantidad_caracteristicas = (
        modelo.fc.in_features
    )


    # --------------------------------------------------------
    # CONGELAR TODA LA RESNET
    #
    # NO hay fine-tuning.
    # --------------------------------------------------------

    for parametro in modelo.parameters():

        parametro.requires_grad = False


    # --------------------------------------------------------
    # Eliminar clasificador original de ImageNet.
    #
    # Original:
    #
    # características
    #       ↓
    # Linear
    #       ↓
    # 1000 clases ImageNet
    #
    #
    # Nuevo:
    #
    # características
    # --------------------------------------------------------

    modelo.fc = nn.Identity()


    # Mover al dispositivo.

    modelo = modelo.to(device)


    # Siempre en evaluación porque
    # la ResNet está congelada.

    modelo.eval()


    return modelo, cantidad_caracteristicas


# ============================================================
# 20. FUNCIÓN DE EVALUACIÓN
# ============================================================

def evaluar_modelo(
    resnet,
    clasificador,
    loader,
    criterion
):

    resnet.eval()

    clasificador.eval()


    perdida_total = 0.0

    correctas = 0

    total = 0


    # No necesitamos gradientes.

    with torch.no_grad():

        for imagenes, etiquetas in loader:

            imagenes = imagenes.to(
                device,
                non_blocking=True
            )

            etiquetas = etiquetas.to(
                device,
                non_blocking=True
            )

            # ================================================
            # 1. EXTRAER CARACTERÍSTICAS
            # ================================================

            caracteristicas = resnet(imagenes)

            # ================================================
            # 2. CLASIFICAR
            # ================================================

            salidas = clasificador(
                caracteristicas
            )

            # ================================================
            # 3. LOSS
            # ================================================

            loss = criterion(
                salidas,
                etiquetas
            )

            perdida_total += (
                loss.item()
            )

            # ================================================
            # 4. PREDICCIÓN
            # ================================================

            predicciones = salidas.argmax(
                dim=1
            )

            correctas += (
                predicciones == etiquetas
            ).sum().item()

            total += etiquetas.size(0)

    perdida_promedio = (

        perdida_total / len(loader)
    )

    accuracy = (

        correctas / total
    )

    return perdida_promedio, accuracy


# ============================================================
# 21. ENTRENAR UN MODELO
# ============================================================

def entrenar_modelo(nombre_modelo):

    print("\n")
    print("========================================")
    print(f"MODELO: {nombre_modelo}")
    print("========================================")


    # --------------------------------------------------------
    # Semilla antes de entrenar cada modelo.
    # --------------------------------------------------------

    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)


    # --------------------------------------------------------
    # Crear DataLoader de TRAIN.
    #
    # Usamos un generador con la misma semilla
    # para que todos los modelos reciban
    # el mismo orden aleatorio de entrenamiento.
    # --------------------------------------------------------

    generador = torch.Generator()

    generador.manual_seed(SEED)


    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        generator=generador,

        num_workers=0,

        pin_memory=torch.cuda.is_available()
    )


    # ========================================================
    # CREAR RESNET
    # ========================================================

    resnet, cantidad_caracteristicas = (

        crear_resnet(nombre_modelo)
    )


    print(
        "Características de salida:",
        cantidad_caracteristicas
    )


    # ========================================================
    # CREAR CLASIFICADOR
    # ========================================================

    # ESTA es la única capa que vamos a entrenar.
    #
    # ResNet18 / 34:
    #
    # 512 -> NUM_IDENTIDADES
    #
    #
    # ResNet50 / 101 / 152:
    #
    # 2048 -> NUM_IDENTIDADES

    clasificador = nn.Linear(

        cantidad_caracteristicas,

        NUM_IDENTIDADES
    )

    clasificador = clasificador.to(device)

    print(
        "Clasificador:",
        f"{cantidad_caracteristicas} -> "
        f"{NUM_IDENTIDADES}"
    )

    # ========================================================
    # LOSS
    # ========================================================

    # Problema:
    #
    # clasificación multiclase
    #
    # Una imagen pertenece a UNA persona.

    criterion = nn.CrossEntropyLoss()

    # ========================================================
    # OPTIMIZADOR
    # ========================================================

    # Le pasamos SOLAMENTE clasificador.parameters()
    # ResNet no se actualiza.

    optimizer = torch.optim.Adam(

        clasificador.parameters(),

        lr=LEARNING_RATE
    )

    # ========================================================
    # VARIABLES PARA GUARDAR EL MEJOR MODELO
    # ========================================================
    mejor_val_accuracy = -1

    mejor_estado_clasificador = None

    # ========================================================
    # ENTRENAMIENTO
    # ========================================================

    for epoch in range(EPOCHS):

        resnet.eval()
        # El clasificador sí se entrena.
        clasificador.train()

        perdida_train = 0.0

        correctas_train = 0

        total_train = 0

        for imagenes, etiquetas in train_loader:

            imagenes = imagenes.to(
                device,
                non_blocking=True
            )

            etiquetas = etiquetas.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad()

            with torch.no_grad():

                caracteristicas = resnet(
                    imagenes
                )

            salidas = clasificador(
                caracteristicas
            )

            loss = criterion(
                salidas,
                etiquetas
            )

            loss.backward()

            optimizer.step()

            perdida_train += (
                loss.item()
            )

            predicciones = salidas.argmax(
                dim=1
            )

            correctas_train += (
                predicciones == etiquetas

            ).sum().item()

            total_train += (
                etiquetas.size(0)
            )

        # ====================================================
        # RESULTADOS DE TRAIN
        # ====================================================

        train_loss = (
            perdida_train /
            len(train_loader)
        )


        train_accuracy = (
            correctas_train /
            total_train
        )

        # ====================================================
        # VALIDACIÓN
        # ====================================================

        val_loss, val_accuracy = evaluar_modelo(
            resnet,
            clasificador,
            val_loader,
            criterion
        )

        # ====================================================
        # GUARDAR MEJOR CLASIFICADOR
        # ====================================================
        if val_accuracy > mejor_val_accuracy:

            mejor_val_accuracy = val_accuracy

            # Copiamos los pesos del clasificador.
            mejor_estado_clasificador = {

                nombre: tensor
                .detach()
                .cpu()
                .clone()

                for nombre, tensor
                in clasificador
                .state_dict()
                .items()
            }


        # ====================================================
        # MOSTRAR ÉPOCA
        # ====================================================
        print(

            f"Epoch "
            f"{epoch + 1:02d}/{EPOCHS} | "

            f"Train Loss: "
            f"{train_loss:.4f} | "

            f"Train Acc: "
            f"{train_accuracy * 100:.2f}% | "

            f"Val Loss: "
            f"{val_loss:.4f} | "

            f"Val Acc: "
            f"{val_accuracy * 100:.2f}%"
        )


    # ========================================================
    # RECUPERAR MEJOR CLASIFICADOR
    # ========================================================

    clasificador.load_state_dict(
        mejor_estado_clasificador
    )


    clasificador = clasificador.to(device)


    # ========================================================
    # TEST FINAL
    # ========================================================

    test_loss, test_accuracy = evaluar_modelo(
        resnet,
        clasificador,
        test_loader,
        criterion
    )


    print()
    print("----------------------------------------")

    print(
        f"MEJOR VAL ACC: "
        f"{mejor_val_accuracy * 100:.2f}%"
    )

    print(
        f"TEST LOSS: "
        f"{test_loss:.4f}"
    )

    print(
        f"TEST ACCURACY: "
        f"{test_accuracy * 100:.2f}%"
    )

    print("----------------------------------------")


    # ========================================================
    # LIBERAR MEMORIA (Porque se ejecutan todos los modelos uno atras del otro)
    # ========================================================

    del resnet
    del clasificador

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    # ========================================================
    # DEVOLVER RESULTADOS
    # ========================================================

    return {
        "modelo": nombre_modelo,
        "caracteristicas":
            cantidad_caracteristicas,
        "val_accuracy":
            mejor_val_accuracy,
        "test_accuracy":
            test_accuracy,
        "test_loss":
            test_loss
    }


# ============================================================
# 22. EJECUTAR LOS CINCO MODELOS
# ============================================================

resultados = []


for nombre_modelo in MODELOS.keys():

    resultado = entrenar_modelo(
        nombre_modelo
    )

    resultados.append(
        resultado
    )


# ============================================================
# 23. RESULTADOS FINALES
# ============================================================

print("\n")
print("============================================================")
print("RESULTADOS FINALES")
print("============================================================")

print(
    f"{'Modelo':<12}"
    f"{'Features':<12}"
    f"{'Val Accuracy':<18}"
    f"{'Test Accuracy':<18}"
)

print("-" * 60)


for resultado in resultados:
    print(
        f"{resultado['modelo']:<12}"
        f"{resultado['caracteristicas']:<12}"
        f"{resultado['val_accuracy'] * 100:<18.2f}"
        f"{resultado['test_accuracy'] * 100:<18.2f}"
    )

print("============================================================")
