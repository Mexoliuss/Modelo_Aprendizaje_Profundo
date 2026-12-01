import os
import pandas as pd
from PIL import Image

# -------------------------------------------------
# 1. Funciones de transformación
# -------------------------------------------------

def resize_with_padding(img, target_size=(224, 224), color=(0, 0, 0)):
    """Reescala manteniendo aspect ratio y rellena con padding."""
    target_w, target_h = target_size
    orig_w, orig_h = img.size

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    img_resized = img.resize((new_w, new_h), Image.LANCZOS)

    new_img = Image.new("RGB", target_size, color)
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    new_img.paste(img_resized, (paste_x, paste_y))

    return new_img


def transform_bbox_coords(x, y, w, h, orig_size=(178, 218), target_size=(224, 224)):
    """Aplica a un bbox la misma transformación (escala + offset) que a la imagen."""
    orig_w, orig_h = orig_size
    target_w, target_h = target_size

    scale = min(target_w / orig_w, target_h / orig_h)
    pad_x = (target_w - orig_w * scale) / 2
    pad_y = (target_h - orig_h * scale) / 2

    new_x = x * scale + pad_x
    new_y = y * scale + pad_y
    new_w = w * scale
    new_h = h * scale

    return new_x, new_y, new_w, new_h

# -------------------------------------------------
# Transformación de landmarks (mismo patrón que bbox)
# -------------------------------------------------

def transform_landmark_coords(x, y, orig_size=(178, 218), target_size=(224, 224)):
    """Aplica a un punto (x,y) la misma transformación (escala + offset)
    que se le aplicó a la imagen."""
    orig_w, orig_h = orig_size
    target_w, target_h = target_size

    scale = min(target_w / orig_w, target_h / orig_h)
    pad_x = (target_w - orig_w * scale) / 2
    pad_y = (target_h - orig_h * scale) / 2

    new_x = x * scale + pad_x
    new_y = y * scale + pad_y

    return new_x, new_y


def transform_landmarks_dataframe(landmarks_df, orig_size=(178, 218), target_size=(224, 224)):
    """
    Recibe el DataFrame original de list_landmarks_align_celeba.csv
    (columnas: image_id, lefteye_x, lefteye_y, righteye_x, righteye_y,
    nose_x, nose_y, leftmouth_x, leftmouth_y, rightmouth_x, rightmouth_y)
    y devuelve uno nuevo con todas las coordenadas transformadas.
    """
    landmarks_df = landmarks_df.copy()

    puntos = ["lefteye", "righteye", "nose", "leftmouth", "rightmouth"]

    for punto in puntos:
        col_x, col_y = f"{punto}_x", f"{punto}_y"
        nuevas_coords = landmarks_df.apply(
            lambda row: transform_landmark_coords(
                row[col_x], row[col_y], orig_size, target_size
            ),
            axis=1,
            result_type="expand"
        )
        landmarks_df[[col_x, col_y]] = nuevas_coords

    return landmarks_df

# -------------------------------------------------
# 2. Aplicar la transformación a TODO el DataFrame de bbox
# -------------------------------------------------

def transform_bbox_dataframe(bbox_df, orig_size=(178, 218), target_size=(224, 224)):
    """
    Recibe el DataFrame original de list_bbox_celeba.csv
    (columnas: image_id, x_1, y_1, width, height)
    y devuelve uno nuevo con las coordenadas ya transformadas.
    """
    bbox_df = bbox_df.copy()

    # apply fila por fila, usando la función de transformación
    nuevas_coords = bbox_df.apply(
        lambda row: transform_bbox_coords(
            row["x_1"], row["y_1"], row["width"], row["height"],
            orig_size, target_size
        ),
        axis=1,
        result_type="expand"
    )
    nuevas_coords.columns = ["x_1", "y_1", "width", "height"]

    bbox_df[["x_1", "y_1", "width", "height"]] = nuevas_coords
    return bbox_df


# -------------------------------------------------
# 3. Pipeline completo: imágenes + bbox
# -------------------------------------------------

def process_dataset(input_dir, output_dir,
                     bbox_csv_path, bbox_output_path,
                     landmarks_csv_path, landmarks_output_path,
                     target_size=(224, 224), color=(0, 0, 0)):

    os.makedirs(output_dir, exist_ok=True)

    # --- Procesar imágenes ---
    archivos = [f for f in os.listdir(input_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    for i, filename in enumerate(archivos):
        img = Image.open(os.path.join(input_dir, filename)).convert("RGB")
        img_final = resize_with_padding(img, target_size, color)
        img_final.save(os.path.join(output_dir, filename))

        if i % 1000 == 0:
            print(f"Imágenes procesadas: {i}/{len(archivos)}")

    print(f"Listo. {len(archivos)} imágenes guardadas en {output_dir}")

    # --- Procesar bounding boxes ---
    bbox_df = pd.read_csv(bbox_csv_path)
    bbox_df_transformado = transform_bbox_dataframe(bbox_df, target_size=target_size)
    bbox_df_transformado.to_csv(bbox_output_path, index=False)
    print(f"Bounding boxes transformados guardados en {bbox_output_path}")

    # --- Procesar landmarks ---
    landmarks_df = pd.read_csv(landmarks_csv_path)
    landmarks_df_transformado = transform_landmarks_dataframe(landmarks_df, target_size=target_size)
    landmarks_df_transformado.to_csv(landmarks_output_path, index=False)
    print(f"Landmarks transformados guardados en {landmarks_output_path}")

    return bbox_df_transformado, landmarks_df_transformado


# -------------------------------------------------
# 4. Llamada final
# -------------------------------------------------

bbox_nuevo, landmarks_nuevo = process_dataset(
    input_dir="img_align_celeba/img_align_celeba",
    output_dir="img_align_celeba_224",
    bbox_csv_path="list_bbox_celeba.csv",
    bbox_output_path="list_bbox_celeba_224.csv",
    landmarks_csv_path="list_landmarks_align_celeba.csv",
    landmarks_output_path="list_landmarks_align_celeba_224.csv",
    target_size=(224, 224),
    color=(0, 0, 0)
)


# =================================================
# Prueba (spoiler: funcionó)
# =================================================

# import shutil

# # Crear una carpeta de prueba con solo 100 imágenes
# os.makedirs("img_align_celeba_sample", exist_ok=True)
# archivos = sorted(os.listdir("img_align_celeba/img_align_celeba"))[:100]
# for f in archivos:
#     shutil.copy(f"img_align_celeba/img_align_celeba/{f}", f"img_align_celeba_sample/{f}")

# # # Correr el pipeline completo sobre la muestra
# bbox_nuevo, landmarks_nuevo = process_dataset(
#     input_dir="img_align_celeba_sample",
#     output_dir="img_align_celeba_224",
#     bbox_csv_path="list_bbox_celeba.csv",
#     bbox_output_path="list_bbox_celeba_224.csv",
#     landmarks_csv_path="list_landmarks_align_celeba.csv",
#     landmarks_output_path="list_landmarks_align_celeba_224.csv",
#     target_size=(224, 224),
#     color=(0, 0, 0)
# )