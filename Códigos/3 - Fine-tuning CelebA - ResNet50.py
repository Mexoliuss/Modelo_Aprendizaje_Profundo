import os
import random
import time
import copy
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

# ============================================================
# 1. CONFIGURACION GENERAL
# ============================================================

NUM_IDENTIDADES = 1000
MIN_IMAGENES_POR_PERSONA = 10

BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

# CAMBIAR ESTA VARIABLE ENTRE EJECUCIONES:
# "none"   -> solo se entrena la MLP
# "layer4" -> MLP + layer4
# "layer3" -> MLP + layer3 + layer4
# "layer2" -> MLP + layer2 + layer3 + layer4
# "layer1" -> MLP + layer1 + layer2 + layer3 + layer4
# "conv1"  -> toda ResNet50 (conv1, bn1 y todos los layer*)
FINETUNE_DESDE = "layer2"

LEARNING_RATE_MLP = 1e-3
LEARNING_RATE_RESNET = 1e-5
P_DROPOUT = 0.3
N_PREDICCIONES = 100

RUTA_IMAGENES = "./CelebA/img_align_celeba_224"
RUTA_IDENTIDADES = "./CelebA/identity_CelebA.txt"

GUARDAR_MODELO = True
RUTA_MODELO_SALIDA = f"./Resultados/Fine tunning CelebA/resnet50_mlp_DROP_{FINETUNE_DESDE}.pth"

# ============================================================
# 2. SEMILLA, TIEMPO Y DISPOSITIVO
# ============================================================

tiempo_inicio = time.perf_counter()

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Dispositivo:", device)
print("Fine-tuning desde:", FINETUNE_DESDE)


# ============================================================
# 3. TRANSFORMACIONES
# ============================================================

# Las imagenes ya deben estar en 224x224.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================================
# 4. LEER IDENTIDADES Y CONTAR IMAGENES EXISTENTES
# ============================================================

# Cada linea de identity_CelebA.txt debe tener:
# nombre_imagen.jpg identidad
#
# Se ignoran entradas cuyo archivo de imagen no exista.

imagenes_por_identidad = defaultdict(list)

with open(RUTA_IDENTIDADES, "r", encoding="utf-8") as archivo:
    for linea in archivo:
        partes = linea.strip().split()
        if len(partes) != 2:
            continue

        nombre_imagen, identidad_texto = partes
        ruta_imagen = os.path.join(RUTA_IMAGENES, nombre_imagen)

        if not os.path.isfile(ruta_imagen):
            continue

        try:
            identidad = int(identidad_texto)
        except ValueError:
            # Permite ignorar una posible linea de encabezado.
            continue

        imagenes_por_identidad[identidad].append(nombre_imagen)

identidades_validas = [
    identidad
    for identidad, nombres in imagenes_por_identidad.items()
    if len(nombres) >= MIN_IMAGENES_POR_PERSONA
]

# Orden descendente por cantidad de imagenes.
# En caso de empate, el ID se usa como desempate reproducible.
identidades_validas.sort(
    key=lambda identidad: (
        -len(imagenes_por_identidad[identidad]),
        identidad
    )
)

if len(identidades_validas) < NUM_IDENTIDADES:
    raise ValueError(
        f"Solo hay {len(identidades_validas)} identidades con al menos "
        f"{MIN_IMAGENES_POR_PERSONA} imagenes; no alcanza para seleccionar "
        f"{NUM_IDENTIDADES}."
    )

identidades_seleccionadas = identidades_validas[:NUM_IDENTIDADES]

# Cantidad de imagenes de la identidad con menos imagenes dentro
# de las 1000 seleccionadas.
CANTIDAD_BALANCEADA = min(
    len(imagenes_por_identidad[identidad])
    for identidad in identidades_seleccionadas
)

print("Identidades validas:", len(identidades_validas))
print("Identidades seleccionadas:", len(identidades_seleccionadas))
print("Imagenes por identidad luego del balanceo:", CANTIDAD_BALANCEADA)

# Se crea una lista balanceada y reproducible de nombres de imagen.
rng = random.Random(SEED)
nombres_balanceados_por_identidad = {}

for identidad in identidades_seleccionadas:
    nombres = imagenes_por_identidad[identidad].copy()
    rng.shuffle(nombres)
    nombres_balanceados_por_identidad[identidad] = nombres[:CANTIDAD_BALANCEADA]

# Etiquetas consecutivas: 0 ... NUM_IDENTIDADES-1.
mapa_identidades = {
    identidad: etiqueta
    for etiqueta, identidad in enumerate(identidades_seleccionadas)
}

# ============================================================
# 5. DIVIDIR POR IDENTIDAD EN TRAIN / VALIDACION / TEST
# ============================================================
# La division se hace dentro de cada identidad para garantizar que
# todas las identidades aparezcan en los tres subconjuntos.
# Para cantidades muy pequeñas, se verifica que cada parte tenga
# al menos una imagen.

datos_train = []
datos_val = []
datos_test = []

for identidad in identidades_seleccionadas:
    nombres = nombres_balanceados_por_identidad[identidad].copy()
    rng.shuffle(nombres)

    n = len(nombres)
    if n < 3:
        raise ValueError(
            "Se necesitan al menos 3 imagenes por identidad para "
            "tener train, validacion y test."
        )

    n_train = max(1, int(n * 0.70))
    n_val = max(1, int(n * 0.15))

    # Garantizar al menos una imagen para test.
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_nombres = nombres[:n_train]
    val_nombres = nombres[n_train:n_train + n_val]
    test_nombres = nombres[n_train + n_val:]

    etiqueta = mapa_identidades[identidad]

    datos_train.extend((nombre, etiqueta) for nombre in train_nombres)
    datos_val.extend((nombre, etiqueta) for nombre in val_nombres)
    datos_test.extend((nombre, etiqueta) for nombre in test_nombres)

print("Imagenes train:", len(datos_train))
print("Imagenes validacion:", len(datos_val))
print("Imagenes test:", len(datos_test))


# ============================================================
# 6. DATASET PYTORCH
# ============================================================

class CelebABalanceado(Dataset):
    def __init__(self, datos, ruta_imagenes, transform=None):
        self.datos = datos
        self.ruta_imagenes = ruta_imagenes
        self.transform = transform

    def __len__(self):
        return len(self.datos)

    def __getitem__(self, indice):
        nombre_imagen, etiqueta = self.datos[indice]
        ruta = os.path.join(self.ruta_imagenes, nombre_imagen)

        with Image.open(ruta) as imagen_archivo:
            imagen = imagen_archivo.convert("RGB")

        if self.transform is not None:
            imagen = self.transform(imagen)

        return imagen, etiqueta


train_dataset = CelebABalanceado(datos_train, RUTA_IMAGENES, transform)
val_dataset = CelebABalanceado(datos_val, RUTA_IMAGENES, transform)
test_dataset = CelebABalanceado(datos_test, RUTA_IMAGENES, transform)

# Un loader de train con shuffle para entrenar y otro sin shuffle
# para medir metricas completas de train de forma consistente.
loader_generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=loader_generator,
    num_workers=0
)
train_eval_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 7. RESNET50 + MLP DE DOS CAPAS
# ============================================================

weights = ResNet50_Weights.DEFAULT
resnet = resnet50(weights=weights)

# Quitamos la capa clasificadora original de ImageNet.
# ResNet50 devuelve ahora un vector de 2048 caracteristicas.
resnet.fc = nn.Identity()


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


clasificador = MLP(NUM_IDENTIDADES, P_DROPOUT)


# ============================================================
# 8. CONFIGURAR QUE PARTE DE RESNET SE ENTRENA
# ============================================================

capas_ordenadas = [
    "conv1",
    "bn1",
    "layer1",
    "layer2",
    "layer3",
    "layer4"
]

opciones_validas = ["none"] + capas_ordenadas
if FINETUNE_DESDE not in opciones_validas:
    raise ValueError(
        f"FINETUNE_DESDE debe ser uno de estos valores: {opciones_validas}"
    )

# Primero congelamos toda ResNet.
for parametro in resnet.parameters():
    parametro.requires_grad = False

# Si no es "none", habilitamos desde el bloque indicado hacia adelante.
if FINETUNE_DESDE != "none":
    indice_inicio = capas_ordenadas.index(FINETUNE_DESDE)
    capas_entrenables = capas_ordenadas[indice_inicio:]

    for nombre, parametro in resnet.named_parameters():
        if any(
            nombre == capa or nombre.startswith(capa + ".")
            for capa in capas_entrenables
        ):
            parametro.requires_grad = True

resnet = resnet.to(device)
clasificador = clasificador.to(device)

print("\nParametros entrenables de ResNet:")
cantidad_parametros_entrenables = 0
for nombre, parametro in resnet.named_parameters():
    if parametro.requires_grad:
        cantidad_parametros_entrenables += parametro.numel()
        print("  ", nombre)

print("Cantidad de parametros entrenables de ResNet:",
      cantidad_parametros_entrenables)
print("Cantidad de parametros entrenables de MLP:",
      sum(p.numel() for p in clasificador.parameters() if p.requires_grad))


# ============================================================
# 9. PERDIDA Y OPTIMIZADOR
# ============================================================

criterion = nn.CrossEntropyLoss()

grupos_parametros = [
    {
        "params": clasificador.parameters(),
        "lr": LEARNING_RATE_MLP
    }
]

parametros_resnet = [
    parametro
    for parametro in resnet.parameters()
    if parametro.requires_grad
]

if parametros_resnet:
    grupos_parametros.insert(0, {
        "params": parametros_resnet,
        "lr": LEARNING_RATE_RESNET
    })

optimizer = torch.optim.Adam(grupos_parametros)

# ============================================================
# 10. FUNCION DE EVALUACION
# ============================================================

def evaluar(loader):
    resnet.eval()
    clasificador.eval()
    
    perdida_sumada = 0.0
    correctas = 0
    total = 0

    with torch.no_grad():
        for imagenes, etiquetas in loader:
            imagenes = imagenes.to(device)
            etiquetas = etiquetas.to(device)

            caracteristicas = resnet(imagenes)
            salidas = clasificador(caracteristicas)

            loss = criterion(salidas, etiquetas)
            tamano_batch = etiquetas.size(0)

            perdida_sumada += loss.item() * tamano_batch
            predicciones = salidas.argmax(dim=1)
            correctas += (predicciones == etiquetas).sum().item()
            total += tamano_batch

    perdida_promedio = perdida_sumada / total if total else float("nan")
    accuracy = correctas / total if total else float("nan")

    return perdida_promedio, accuracy

# ============================================================
# 11. ENTRENAMIENTO Y SEGUIMIENTO DE MEJORES METRICAS
# ============================================================

historial = []

mejor_train_accuracy = -1.0
mejor_train_accuracy_epoch = 0
mejor_train_loss = float("inf")
mejor_train_loss_epoch = 0

mejor_val_accuracy = -1.0
mejor_val_accuracy_epoch = 0
mejor_val_loss = float("inf")
mejor_val_loss_epoch = 0

# El modelo final se selecciona por menor perdida de validacion.
mejor_val_loss_estado = None

for epoch in range(EPOCHS):
    resnet.eval()  # Mantiene BatchNorm en modo evaluacion.
    clasificador.train()

    perdida_entrenamiento_sumada = 0.0
    cantidad_entrenamiento = 0

    for imagenes, etiquetas in train_loader:
        imagenes = imagenes.to(device)
        etiquetas = etiquetas.to(device)

        optimizer.zero_grad(set_to_none=True)

        # Si toda ResNet esta congelada, no hace falta construir
        # el grafo de gradientes para la extraccion de caracteristicas.
        if FINETUNE_DESDE == "none":
            with torch.no_grad():
                caracteristicas = resnet(imagenes)
        else:
            caracteristicas = resnet(imagenes)

        salidas = clasificador(caracteristicas)
        loss = criterion(salidas, etiquetas)
        loss.backward()
        optimizer.step()

        batch_size_real = etiquetas.size(0)
        perdida_entrenamiento_sumada += loss.item() * batch_size_real
        cantidad_entrenamiento += batch_size_real

    # Medimos train y validacion completos al final de cada epoch.
    train_loss, train_accuracy = evaluar(train_eval_loader)
    val_loss, val_accuracy = evaluar(val_loader)

    historial.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    if train_accuracy > mejor_train_accuracy:
        mejor_train_accuracy = train_accuracy
        mejor_train_accuracy_epoch = epoch + 1

    if train_loss < mejor_train_loss:
        mejor_train_loss = train_loss
        mejor_train_loss_epoch = epoch + 1

    if val_accuracy > mejor_val_accuracy:
        mejor_val_accuracy = val_accuracy
        mejor_val_accuracy_epoch = epoch + 1

    if val_loss < mejor_val_loss:
        mejor_val_loss = val_loss
        mejor_val_loss_epoch = epoch + 1
        mejor_val_loss_estado = {
            "resnet": copy.deepcopy(resnet.state_dict()),
            "clasificador": copy.deepcopy(clasificador.state_dict())
        }

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy * 100:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy * 100:.2f}%"
    )


# ============================================================
# 12. RESTAURAR EL MEJOR CHECKPOINT Y EVALUAR TEST
# ============================================================

if mejor_val_loss_estado is None:
    raise RuntimeError("No se guardo ningun checkpoint de validacion.")

resnet.load_state_dict(mejor_val_loss_estado["resnet"])
clasificador.load_state_dict(mejor_val_loss_estado["clasificador"])

test_loss, test_accuracy = evaluar(test_loader)

if GUARDAR_MODELO:
    torch.save({
        "resnet_state_dict": resnet.state_dict(),
        "clasificador_state_dict": clasificador.state_dict(),
        "num_identidades": NUM_IDENTIDADES,
        "identidades_seleccionadas": identidades_seleccionadas,
        "mapa_identidades": mapa_identidades,
        "finetune_desde": FINETUNE_DESDE,
        "mlp_hidden": 512
    }, RUTA_MODELO_SALIDA)
    print("Modelo guardado en:", RUTA_MODELO_SALIDA)

# ============================================================
# 13. RESULTADOS FINALES
# ============================================================

tiempo_total = time.perf_counter() - tiempo_inicio

print("\n" + "=" * 60)
print("RESULTADOS FINALES")
print("=" * 60)

print("\nMejores metricas de TRAIN durante el entrenamiento:")
print(f"  Mejor accuracy: {mejor_train_accuracy * 100:.2f}% "
      f"(epoch {mejor_train_accuracy_epoch})")
print(f"  Menor perdida:  {mejor_train_loss:.4f} "
      f"(epoch {mejor_train_loss_epoch})")

print("\nMejores metricas de VALIDACION:")
print(f"  Mejor accuracy: {mejor_val_accuracy * 100:.2f}% "
      f"(epoch {mejor_val_accuracy_epoch})")
print(f"  Menor perdida:  {mejor_val_loss:.4f} "
      f"(epoch {mejor_val_loss_epoch})")

print("\nTEST usando el checkpoint con menor perdida de validacion:")
print(f"  Accuracy: {test_accuracy * 100:.2f}%")
print(f"  Perdida:  {test_loss:.4f}")

print("\nConfiguracion:")
print("  Fine-tuning desde:", FINETUNE_DESDE)
print("  Identidades:", NUM_IDENTIDADES)
print("  Imagenes por identidad:", CANTIDAD_BALANCEADA)
print("  Epochs:", EPOCHS)
print(f"  Tiempo total: {tiempo_total:.2f} segundos "
      f"({tiempo_total / 60:.2f} minutos)")
